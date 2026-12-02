"""Targeted recovery of completed Stage 3 V6; never runs Stage 3 main.
Run in isolation (no concurrent pipeline writers). Existing research and mapping
checkpoints are preserved. All additions remain provisional until Stages 4/5.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, shutil, tempfile, time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
from rdflib import Graph, URIRef, RDF, OWL
import propose_mappings_llm as s3
import generate_candidate_axioms as s4
import split_train_valid as s5
ROOT = Path(__file__).resolve().parent.parent
VERSION = 'targeted_stage3_recovery_v2_research'
G='generated/'; R='reports/'
M=G+'candidate_mappings.json'; P=G+'source_type_mapping_plan.json'; E=G+'mapping_evidence.json'
L=G+'relational_patterns.json'; Q=G+'relational_patterns_proposed.json'; V=G+'relational_semantic_review.json'; A=G+'training_anchor_proposals.json'
REPORT=R+'mapping_proposals_report.json'; OPT=R+'stage3_optimization_report.json'; PERF=R+'stage3_llm_performance_report.json'; REC=R+'stage3_recovery_report.json'
UPDATED=[M,P,E,L,Q,V,A,OPT,PERF,REPORT]
DEPENDENCIES=[G+'enriched_records.json',G+'metadata_enrichment.json',G+'input_manifest.json',G+'ontology_inventory.json',G+'master_data.csv',G+'source_records.json',R+'ingestion_report.json',R+'ontology_inventory_report.json']
require=s4.require

def read(root,p): return s4.read(s4.safe(root,p,p.split('/')[0]))
def digest(data): return hashlib.sha256(data).hexdigest()
def snapshot(root,paths): return {p:s4.safe(root,p,p.split('/')[0]).read_bytes() for p in paths}
def hashes(data): return {p:digest(b) for p,b in data.items()}
def dump(x): return (json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
def eligibility(root,inv,compiled):
    t,a,s,h,manifest,summary,*_=compiled
    established=Graph()
    for p in inv['loaded_files']: established+=s4.graph_read(s4.safe(root,p,p.split('/')[0]))
    classes=set(established.subjects(RDF.type,OWL.Class)); allc=classes|set(t.subjects(RDF.type,OWL.Class))|set(s.subjects(RDF.type,OWL.Class))
    edges=s5.named_edges(established,classes)|s5.named_edges(s+h,allc)
    extra=s5.existential_edges(established,classes)|{tuple(URIRef(r[k]) for k in ('subject','property','filler')) for r in manifest['restriction_candidates']}
    active=s5.active_nodes(edges,extra); connected=s5.connected_to_reference(edges,extra,classes)
    pairs=[{'id':r['proposal_id'],'subject':r['subject'],'parent':r['object'],'subject_ready':URIRef(r['subject']) in active&connected,'parent_ready':URIRef(r['object']) in active&connected} for r in manifest['tbox_candidates']]
    return {'eligible':sum(p['subject_ready'] and p['parent_ready'] for p in pairs),'total':len(pairs),'pairs':pairs}

def baseline(root,namespace):
    compiled=s4.compile_inputs(root,namespace)
    m=read(root,M); report=read(root,REPORT); plan=read(root,P); ev=read(root,E); rel=read(root,L)['proposals']; proposed=read(root,Q); review=read(root,V)
    require(m.get('workflow')==s3.WORKFLOW=='source_type_defaults_v6','Expected completed V6 workflow')
    require(report.get('workflow')==s3.WORKFLOW,'Unexpected Stage 3 report')
    im,inv,rows,originals,classes,props,urls,domains=s3.prepare(root)
    groups=s3.groups_of(rows); new,defaults,maps=s3.expand_plan(plan,groups,classes,classes,ev)
    require(list(new.values())==m['new_classes'] and defaults==m['source_mappings'] and maps==m['instance_mappings'],'Original mapping plan replay differs')
    s3.validate_rel(rel,classes,props,new,s3.index(ev,'id'))
    require(s3.apply_rel_review(proposed,review['review'],s3.relational_items(proposed))==(rel,review['withheld']),'Original review replay differs')
    return m,report,plan,ev,rel,proposed,review,inv,groups,classes,props,new,compiled

def research_unresolved(runner,groups,ev,maps,urls,domains,originals):
    """Collect additional scoped evidence only for records lacking mappings.

    Reuse the Stage 3 research schema, citation validator and exact-request
    checkpoints. Keep original evidence IDs and claims unchanged. No new domains
    may be introduced without a source reference file and a fresh input snapshot.
    """
    unresolved={r['record_id'] for r in maps if not r['targets']}
    evidence=copy.deepcopy(ev)
    if not unresolved: return evidence
    require(domains,'No allowed reference domains for recovery research')
    byid=s3.index(maps,'record_id'); used={e['id'] for e in evidence}
    jobs=[]
    for k,g in groups.items():
        rows=[r for r in g['records'] if r['record_id'] in unresolved]
        for batch in s3.chunks(rows,8):
            jobs.append({k:{**g,'records':batch}})
    print(f'  Targeted evidence research: {len(unresolved)} records; {len(jobs)*len(s3.chunks(domains,5))} bounded requests',flush=True)
    next_id=1
    for i,gs in enumerate(jobs,1):
        ids=set().union(*(s3.group_ids(g) for g in gs.values()))
        for j,ds in enumerate(s3.chunks(domains,5),1):
            ctx={'reference_urls':[u for u in urls if urlsplit(u).hostname.removeprefix('www.') in ds],
                 'groups':[{'group_id':k,'source_group':g['source_group'],'source_type':g['source_type'],
                            'records':[{'record_id':r['record_id'],'name':r['name'],'location':r['location'],'state':r['state'],
                                        'original_source_values':originals[r['record_id']]['source_values'],
                                        'previous_mapping_reason':byid[r['record_id']]['rationale']} for r in g['records']]} for k,g in gs.items()],
                 'previous_evidence':[{**e,'record_ids':sorted(set(e['record_ids'])&ids)} for e in evidence if set(e['record_ids'])&ids]}
            raw=runner.task(f'recover_research_{i:03d}_{j:02d}',
                'Research only the listed unresolved records, using the supplied reference URLs and allowed domains. Identify the actual referent and its kind, intended purpose, or function. Look for named entries matching location, not just a general definition or directory heading. A directory entry explicitly naming and locating a kind can support a provisional mapping when its referent is clear; a formal published definition is not required. Distinguish a physical artifact or site from its operator, members, or organization. For heterogeneous groups, use record IDs, not a blanket group claim. Scope a group claim only if it genuinely applies to EVERY record in that supplied batch. Find concise new evidence useful for an existing ontology class, including a broader kind where justified. Do not assume a source label is accurate; do not invent facts or citations. Aim for at most eight searches per request. Return empty evidence if none is found.',
                ctx,s3.GROUP_RESEARCH,lambda x,b:s3.research_records(x,b,gs,ds),ds)
            # Runner has validated the actual citations and scopes; expand exactly.
            for e in raw['evidence']:
                scoped=set(e['record_ids'])
                for k in e['group_ids']: scoped.update(s3.group_ids(gs[k]))
                item={'url':e['url'],'claim':e['claim'],'record_ids':sorted(scoped)}
                require(scoped and scoped<=ids,'Recovery research scope escaped batch')
                if any(all(old[k]==v for k,v in item.items()) for old in evidence): continue
                while f'E{next_id:05d}' in used: next_id+=1
                eid=f'E{next_id:05d}'; used.add(eid); evidence.append({'id':eid,**item})
    require(evidence[:len(ev)]==ev,'Original evidence changed')
    return evidence


def recover_mapping(runner,plan,groups,classes,new,ev,maps):
    unresolved={r['record_id'] for r in maps if not r['targets']}
    if not unresolved:return copy.deepcopy(plan)
    sub={k:{**v,'records':[r for r in v['records'] if r['record_id'] in unresolved]} for k,v in groups.items() if s3.group_ids(v)&unresolved}
    evidence=[{**e,'record_ids':sorted(set(e['record_ids'])&unresolved)} for e in ev if set(e['record_ids'])&unresolved]
    offered=s3.vocabulary(classes,sub,evidence,per_group=6)
    # Include relevant per-record classes, not only the group-level vocabulary.
    for g in sub.values():
        for row in g['records']:
            scoped=[e for e in evidence if row['record_id'] in e['record_ids']]
            offered.update(s3.vocabulary(classes,{'record':{**g,'records':[row]}},scoped,per_group=3))
    # Existing parent classes of the full proposed taxonomy must be visible.
    offered.update({c['parent']:classes[c['parent']] for c in new.values() if c['parent'] in classes})
    context=s3.mapping_context(sub,evidence,offered)
    context['proposed_classes']=[{k:c[k] for k in ('id','label','definition','parent')} for c in new.values()]
    context['previous_unresolved']=[{'record_id':m['record_id'],'reason':m['rationale']} for m in maps if m['record_id'] in unresolved]
    def validate(x,b):
        require(not x['new_classes'],'Recovery may not create or modify domain classes')
        # Expand using the unchanged full domain vocabulary; restrict established targets to offered ones.
        _,_,resolved=s3.expand_plan({**x,'new_classes':list(new.values())},sub,classes,offered,ev)
        require({r['record_id'] for r in resolved}==unresolved,'Recovery changed record scope')
    result=runner.task('recover_unresolved_groups','Map only the listed unresolved records. A lack of evidence for a narrow class is not a reason to reject a justified broader class. Use the most specific supported existing or already proposed class, including a broader genus when warranted. Prefer a supported existing class when it accurately represents the referent. Evaluate each record independently when a group is heterogeneous; use individual overrides even when a default is unresolved. Ordinary semantic inference from a named and located directory entry is permitted when the evidence supports the referent and kind; do not demand a published formal definition or invent facts. No new classes: new_classes must be empty. One default per listed group, individual overrides only when needed. Use only the shared evidence IDs for defaults and scoped evidence for overrides. If no class is justified, leave targets empty. Concise rationale; do not invent purpose or facts. No web research.',context,s3.PLAN,validate)
    out=copy.deepcopy(plan); defaults=s3.index(out['source_mappings'],'group_id'); overrides=s3.index(out['record_overrides'],'record_id'); new_defaults=s3.index(result['source_mappings'],'group_id'); new_overrides=s3.index(result['record_overrides'],'record_id')
    for k,g in sub.items():
        ids=s3.group_ids(g); d=new_defaults[k]
        if ids==s3.group_ids(groups[k]):
            defaults[k]=d
            for rid in ids: overrides.pop(rid,None)
            overrides.update({rid:x for rid,x in new_overrides.items() if rid in ids})
        else:
            for rid in ids:
                x=new_overrides.get(rid,d); overrides[rid]={'record_id':rid,**{key:x[key] for key in ('targets','rationale','llm_plausibility','evidence_refs')}}
    out['source_mappings']=list(defaults.values()); out['record_overrides']=list(overrides.values())
    _,_,after=s3.expand_plan(out,groups,classes,classes,ev)
    old=s3.index(maps,'record_id'); require(all(r==old[r['record_id']] for r in after if r['record_id'] not in unresolved),'Resolved mapping changed')
    return out


def filter_unscoped_relations(raw,new,evidence):
    """Withhold whole proposals, never change their cited evidence or scope.

    Remove dependent orphan support and record why each item was removed.
    Unknown evidence IDs still fail closed; known but subject-inapplicable IDs
    make the proposal unusable under the existing Stage 3 evidence policy.
    """
    out=copy.deepcopy(raw); dropped=[]
    evidence_ids=set(evidence)
    for section in ('new_classes','restrictions','anchors'):
        for item in out[section]:
            require(set(item['evidence_refs'])<=evidence_ids,
                    'Unknown evidence identifier in recovery proposal: '+str(item['evidence_refs']))
    original_subjects={r['subject'] for r in out['restrictions']}
    for section in ('restrictions','anchors'):
        kept=[]
        for item in out[section]:
            subject=item['subject']; require(subject in new,'Unknown recovery subject: '+subject)
            refs=item['evidence_refs']; outside=sorted(set(refs)-set(new[subject]['evidence_refs']))
            if outside or not refs or len(refs)!=len(set(refs)):
                dropped.append({'kind':section,'proposal':item,'reason':'Invalid subject evidence references',
                                'outside_subject_evidence':outside,'allowed_evidence_refs':new[subject]['evidence_refs']})
            else: kept.append(item)
        out[section]=kept
    # Only remove supporting classes made orphaned by withheld restrictions.
    support=s3.index(out['new_classes'],'id')
    def closure(restrictions):
        used=set()
        for r in restrictions:
            f=r['filler']; seen=set()
            while f in support:
                require(f not in seen,'Recovery supporting class cycle')
                seen.add(f);used.add(f);f=support[f]['parent']
        return used
    previously_used=closure(raw['restrictions']); still_used=closure(out['restrictions'])
    orphaned=previously_used-still_used
    for c in out['new_classes']:
        if c['id'] in orphaned:
            dropped.append({'kind':'new_classes','proposal':c,'reason':'Supporting class no longer needed after withholding invalid restriction'})
    out['new_classes']=[c for c in out['new_classes'] if c['id'] not in orphaned]
    omitted={o['subject'] for o in out['omissions']}
    for subject in sorted(original_subjects-{r['subject'] for r in out['restrictions']}-omitted):
        out['omissions'].append({'subject':subject,'reason':'All recovery restrictions withheld because cited evidence was outside the permitted subject scope or invalid'})
    return out,dropped

def call_recovery_research(system, context, domains=None, schema=None):
    """Recovery-only transport; Stage 3 API helper remains untouched."""
    require(domains and schema==s3.GROUP_RESEARCH, "Mandatory search is recovery research only")
    # Networking only in live mode; HTTPS can load OpenSSL.
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError, URLError
    key=os.environ.get('LLM_API_KEY') or os.environ.get('XAI_API_KEY')
    base=os.environ.get('LLM_BASE_URL') or 'https://api.x.ai/v1'
    model=os.environ.get('LLM_MODEL')
    if not key or not model or base.rstrip('/') != 'https://api.x.ai/v1':
        raise ValueError('Set XAI_API_KEY (or LLM_API_KEY), LLM_MODEL and xAI endpoint https://api.x.ai/v1')
    payload={'model':model,'input':[{'role':'system','content':system},{'role':'user','content':json.dumps(context,ensure_ascii=False,separators=(',',':'))}]}
    payload['text']={'format':{'type':'json_schema','name':'research_evidence' if domains else 'ontology_mappings','schema':schema,'strict':True}}
    if domains:
        payload['tools']=[{'type':'web_search','filters':{'allowed_domains':domains}}]
        # Require at least one tool invocation; web_search is the only offered tool.
        # Existing completed-search, citation and scope checks remain mandatory.
        payload['tool_choice']='required'
        payload['include']=['no_inline_citations']
    transport, effort = s3.api_options(schema)
    if effort is not None: payload['reasoning']={'effort':effort}
    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
    if transport=='sse':
        payload['stream']=True; headers['Accept']='text/event-stream'
    req=Request(base.rstrip('/')+'/responses',data=json.dumps(payload).encode(),headers=headers,method='POST')
    timeout=int(os.getenv('LLM_TIMEOUT_SECONDS','300'))
    attempts=int(os.getenv('LLM_MAX_ATTEMPTS','1'))
    if timeout < 1 or not 1 <= attempts <= 5:
        raise ValueError('Invalid timeout or retry configuration')
    for attempt in range(1, attempts+1):
        try:
            with urlopen(req,timeout=timeout) as response:
                body=s3.read_response_stream(response) if transport=='sse' else json.load(response)
            break
        except HTTPError as e:
            if e.code not in (408,429,500,502,503,504) or attempt==attempts:
                raise RuntimeError(f'xAI HTTP {e.code}: '+e.read().decode(errors='replace')[:1500]) from None
            reason=f'HTTP {e.code}'
        except (TimeoutError, URLError, ConnectionError) as e:
            if attempt==attempts:
                raise RuntimeError(f'API request failed after {attempts} attempts: {e}. Rerun with --resume to reuse validated checkpoints.') from e
            reason=str(e)
        print(f'API attempt {attempt}/{attempts} failed ({reason}); retrying in 10 seconds. A retry may incur additional charges.',flush=True)
        time.sleep(10)
    return body,model



class RecoveryRunner(s3.Runner):
    """Preserve V6 request identity, recover saved completed structural responses."""
    def research_task(self,name,instruction,ctx,schema,check,domains=None):
        require(domains and schema==s3.GROUP_RESEARCH, "Invalid recovery research request")
        request={'workflow':s3.WORKFLOW,'input_signature':self.sig,'model':os.getenv('LLM_MODEL'),'endpoint':os.getenv('LLM_BASE_URL','https://api.x.ai/v1'),'api_options':list(s3.api_options(schema)),'system':s3.RULES+' '+instruction,'context':ctx,'schema':schema,'domains':domains}
        path=self.dir/(name+'.json'); print(f'  {name}: {len(json.dumps(ctx,ensure_ascii=False,separators=(",",":"))):,} serialized context characters',flush=True)
        discarded=[]
        def validate(body):
            discarded.clear()
            raw=s3.parse_response(body,research=(schema==s3.GROUP_RESEARCH)); s3.validate_schema(raw,schema)
            if schema==s3.GROUP_RESEARCH:
                raw, dropped=s3.remove_empty_research_items(raw)
                discarded.extend(dropped)
                if discarded:
                    print(f'    Research evidence: retained {len(raw["evidence"])}; discarded {len(discarded)} empty/unscoped items',flush=True)
                    for d in discarded: print(f'      Evidence item {d["index"]}: {d["reason"]}',flush=True)
                require(raw['evidence'] or not discarded,'Research response contains only blank or unscoped evidence; no usable claims. Inspect saved raw response.')
            # Every retained item must still pass the original citation and exact scope checks.
            check(raw,body); return raw
        if path.exists() and not self.args.refresh:
            saved=s3.read(path)
            if saved['request']==request:
                raw=validate(saved['body']); require(raw==saved['result'],'Checkpoint result differs')
                self.perf.append({'task':name,'status':'reused','usage':saved['body'].get('usage'),'elapsed_seconds_original':saved.get('elapsed_seconds'),'context_characters':len(json.dumps(ctx,ensure_ascii=False,separators=(',',':'))),'discarded_research_items':copy.deepcopy(discarded)}); return raw
        require(not self.args.audit_only,'No matching checkpoint: '+name)
        # A rejected response is written before parsing. On resume, recover an
        # exact-request research response locally if the new parser validates it.
        # Never reuse an unrelated response or bypass any semantic/scope checks.
        if schema==s3.GROUP_RESEARCH and self.args.resume and not self.args.refresh:
            raw_paths=sorted(self.dir.glob(name+'_raw_*.json'),key=lambda p:int(p.stem.rsplit('_',1)[-1]) if p.stem.rsplit('_',1)[-1].isdigit() else -1,reverse=True)
            for raw_path in raw_paths:
                try:
                    saved=s3.read(raw_path)
                    if saved.get('request')!=request: continue
                    body=saved['body']; raw=validate(body)
                except (ValueError,KeyError,TypeError,OSError) as exc:
                    print(f'    Raw response {raw_path.name} not recoverable: {exc}',flush=True)
                    continue
                s3.write(path,{'request':request,'body':body,'result':raw,'elapsed_seconds':None,'recovered_from':raw_path.name,'transport_policy':saved.get('transport_policy',{}),'discarded_research_items':copy.deepcopy(discarded)})
                self.perf.append({'task':name,'status':'reused','usage':body.get('usage'),'elapsed_seconds_original':None,'context_characters':len(json.dumps(ctx,ensure_ascii=False,separators=(',',':'))),'recovered_from':raw_path.name,'discarded_research_items':copy.deepcopy(discarded)})
                print(f'    Recovered validated research response from {raw_path.name}; no new API request',flush=True)
                return raw
        require(request['model'],'Set LLM_MODEL')
        start=time.monotonic(); item={'task':name,'status':'api_failed','context_characters':len(json.dumps(ctx,ensure_ascii=False,separators=(',',':')))}
        try:
            body,_=call_recovery_research(request['system'],ctx,domains=domains,schema=schema)
            item.update(status='rejected',usage=body.get('usage'))
            i=0
            while (self.dir/f'{name}_raw_{i}.json').exists(): i+=1
            # Tool-choice is a transport constraint, not a change to evidence semantics.
            # Older checkpoints remain valid only after the same full replay checks.
            transport_policy={'tool_choice':'required','scope':'stage3_recovery_research'}
            s3.write(self.dir/f'{name}_raw_{i}.json',{'request':request,'body':body,'transport_policy':transport_policy})
            raw=validate(body); item['status']='new'
            s3.write(path,{'request':request,'body':body,'result':raw,'transport_policy':transport_policy,'elapsed_seconds':round(time.monotonic()-start,3),'discarded_research_items':copy.deepcopy(discarded)}); return raw
        except Exception as exc:
            item['error']=str(exc); raise
        finally:
            item['elapsed_seconds']=round(time.monotonic()-start,3); item['discarded_research_items']=copy.deepcopy(discarded); self.perf.append(item)

    def task(self,name,instruction,ctx,schema,check,domains=None):
        if name.startswith("recover_research_") and schema==s3.GROUP_RESEARCH:
            return self.research_task(name,instruction,ctx,schema,check,domains)
        if name!='recover_training_structure':
            return super().task(name,instruction,ctx,schema,check,domains)
        self.discarded_structure=[]
        request={'workflow':s3.WORKFLOW,'input_signature':self.sig,'model':os.getenv('LLM_MODEL'),
                 'endpoint':os.getenv('LLM_BASE_URL','https://api.x.ai/v1'),'api_options':list(s3.api_options(schema)),
                 'system':s3.RULES+' '+instruction,'context':ctx,'schema':schema,'domains':domains}
        path=self.dir/(name+'.json'); recovered=None
        def equivalent(saved):
            # V1 appended additional established anchor vocabulary from a set.
            # Across Python processes its order can differ. Accept only a pure
            # permutation of that list, with every class and all other fields identical.
            if saved==request:return True
            if not isinstance(saved,dict):return False
            a=copy.deepcopy(saved); b=copy.deepcopy(request)
            for obj in (a,b):
                seq=obj.get('context',{}).get('existing_classes')
                if not isinstance(seq,list) or any(not isinstance(c,dict) or not isinstance(c.get('iri'),str) for c in seq):return False
                if len({c['iri'] for c in seq})!=len(seq):return False
                obj['context']['existing_classes']=sorted(seq,key=lambda c:c['iri'])
            return a==b
        if self.args.resume and not self.args.refresh:
            cached=s3.read(path) if path.exists() else {}
            valid_checkpoint=equivalent(cached.get('request'))
            if valid_checkpoint:
                ctx=cached['request']['context'];request=cached['request']
            else:
                paths=sorted(self.dir.glob(name+'_raw_*.json'),key=lambda p:int(p.stem.rsplit('_',1)[-1]) if p.stem.rsplit('_',1)[-1].isdigit() else -1,reverse=True)
                for raw_path in paths:
                    saved=s3.read(raw_path)
                    if not equivalent(saved.get('request')): continue
                    # Replay using the original request, including its class ordering.
                    ctx=saved['request']['context'];request=saved['request']
                    body=saved['body']
                    try:
                        raw=s3.parse_response(body);s3.validate_schema(raw,schema);check(raw,body)
                    except (ValueError,KeyError,TypeError) as exc:
                        raise ValueError(f'Saved response {raw_path} has another validation error: {exc}. No new API request made. Inspect/upload this raw response before retrying.') from exc
                    s3.write(path,{'request':request,'body':body,'result':raw,'elapsed_seconds':None,
                                   'recovered_from':raw_path.name,'discarded_structure_proposals':copy.deepcopy(self.discarded_structure)})
                    recovered=raw_path.name
                    print(f'    Recovered completed structural response from {recovered}; no new API request',flush=True)
                    break
                if not recovered and (paths or path.exists()):
                    raise ValueError(f'Saved structural request differs from current request in {self.dir}. No new API request made. Inspect/upload the raw response and keep original API settings.')
        result=super().task(name,instruction,ctx,schema,check,domains)
        self.perf[-1]['discarded_structure_proposals']=copy.deepcopy(self.discarded_structure)
        if recovered:self.perf[-1]['recovered_from']=recovered
        if self.discarded_structure:
            print(f'    Withheld {len(self.discarded_structure)} invalid/dependent structural proposals before semantic review',flush=True)
            for item in self.discarded_structure:
                p=item['proposal']; print(f'      {item["kind"]}: {p.get("subject",p.get("id"))}: {item["reason"]}; outside scope={item.get("outside_subject_evidence",[])}',flush=True)
        return result

def recover_structure(runner,classes,props,new,ev,rel,proposed,review,missing):
    if not missing:return copy.deepcopy(proposed),copy.deepcopy(review),copy.deepcopy(rel)
    targets={i:new[i] for i in sorted(missing)}
    # Use actual superclass paths to construct valid broader-anchor menus.
    menus={}
    for i,c in targets.items():
        p=c['parent']; terminal=p
        while terminal in new: terminal=new[terminal]['parent']
        opts=set(classes[terminal]['named_ancestors'])|({terminal} if p in new else set())
        opts&=classes.keys(); opts-={p,str(OWL.Thing),str(OWL.Nothing)}
        menus[i]=sorted(opts)
    ctx,rprops,offered,rev=s3.relational_context(classes,props,targets,ev)
    for p in {p for opts in menus.values() for p in opts}: offered[p]=classes[p]
    # All classes need to remain visible for parent context; only uncovered subjects may be proposed.
    ctx['existing_classes']=[{k:c.get(k,[]) for k in ('iri','labels','definitions','direct_superclasses')} for c in offered.values()]
    ctx['anchor_options']=menus
    ctx['proposed_parent_context']=[{k:c[k] for k in ('id','label','definition','parent')} for c in new.values()]
    ctx['retained_support_labels']=[c['label'] for c in rel['new_classes']]
    olditems=s3.relational_items(proposed); oldsupport={c['id'] for c in proposed['new_classes']}
    # Avoid re-submitting identical rejected triples. A genuinely different proposal may be considered.
    ctx['prior_withheld']=[{'kind':x['kind'],'proposal':{k:v for k,v in x['proposal'].items() if k in ('subject','property','filler','parent')},'reason':x['reason']} for x in review['withheld'] if x['kind']!='new_classes' and x['proposal'].get('subject') in missing]
    old_restr={(r['subject'],r['property'],r['filler']) for r in proposed['restrictions']}; old_anchor={(a['subject'],a['parent']) for a in proposed['anchors']}
    def validate(x,b):
        require(all(c['id'].startswith('support:recovery_') and c['id'] not in oldsupport for c in x['new_classes']),'Use unique support:recovery_ IDs')
        require(all(r['subject'] in missing and (r['subject'],r['property'],r['filler']) not in old_restr for r in x['restrictions']),'Recovery restriction outside scope or duplicates prior proposal')
        require(all(a['subject'] in missing and a['parent'] in menus[a['subject']] and (a['subject'],a['parent']) not in old_anchor for a in x['anchors']),'Invalid recovery anchor')
        require(all(o['subject'] in missing for o in x['omissions']),'Recovery omission outside scope')
        filtered,dropped=filter_unscoped_relations(x,new,s3.index(ev,'id'))
        x.clear(); x.update(filtered)
        runner.discarded_structure=dropped
        augmented={**x,'omissions':x['omissions']+[{'subject':i,'reason':'Outside recovery scope'} for i in new if i not in missing]}
        s3.validate_rel(augmented,classes,rprops,new,s3.index(ev,'id'),offered)
        labels={c['label'].strip().casefold() for c in rel['new_classes']}; require(not labels&{c['label'].strip().casefold() for c in x['new_classes']},'New support duplicates retained label')
        # Top or bottom fillers are not valid mOWL GCI2 endpoints.
        require(all(r['filler'] not in {str(OWL.Thing),str(OWL.Nothing)} for r in x['restrictions']),'Invalid top/bottom filler')
    x=runner.task('recover_training_structure','Review only the listed uncovered domain classes. Prefer a meaningful independently justified broader anchor from that subject’s anchor_options, especially where its immediate parent is another proposed class. A broader established ancestor can supply structural evidence without entailing the held-out narrower parent. Never add an anchor just to improve coverage. If the definition and evidence justify a necessary function or other restriction, propose it using an offered established filler or a new support:recovery_ class with an established/supporting parent. Intended function need not be realized; actual programs or occupants alone do not justify necessary axioms. Do not repeat previously withheld triples. Explain any remaining omissions. Each subject without a restriction must have one omission even if it has an anchor. Use only evidence IDs already cited by each subject. No domain class changes, new properties, web search or target subclass edges. Concise reasons.',ctx,s3.REL,validate)
    items=s3.relational_items(x)
    if not items:return copy.deepcopy(proposed),copy.deepcopy(review),copy.deepcopy(rel)
    # Review just new items, independently, with their cited evidence and definitions.
    chosen_subjects={a['subject'] for a in x['anchors']+x['restrictions']}
    # The reviewer needs definitions of chosen terms, not the entire discovery vocabulary.
    selected={a['parent'] for a in x['anchors']}|{a['filler'] for a in x['restrictions']}|{a['parent'] for a in x['new_classes']}
    selected|={new[i]['parent'] for i in chosen_subjects}
    selected_props={a['property'] for a in x['restrictions']}
    review_refs={i for a in x['new_classes']+x['anchors']+x['restrictions'] for i in a['evidence_refs']}|{i for a in chosen_subjects for i in new[a]['evidence_refs']}
    review_ctx={'items':[{'id':i,**it} for i,it in items.items()],'domain_classes':[targets[i] for i in sorted(chosen_subjects)],'parent_definitions':[{'id':i,'label':new[i]['label'],'definition':new[i]['definition'],'parent':new[i]['parent']} for i in sorted(selected&new.keys())], 'anchor_options':{i:menus[i] for i in sorted(chosen_subjects)},'existing_classes':[s3.slim(offered[i]) for i in sorted(selected&offered.keys())],'object_properties':[p for p in ctx['object_properties'] if p['iri'] in selected_props],'evidence':[e for e in ctx['evidence'] if e['id'] in review_refs]}
    d=runner.task('review_recovered_structure','Independently review each new item for necessary semantics, evidence and target leakage. A broader anchor must be justified by the kind, not by training convenience; it may not entail the held-out narrower target. Retain a function only if defining intended purpose supports it, not merely present activity. Return exactly one retain/withhold decision for each item. No new proposals.',review_ctx,s3.REL_REVIEW,lambda y,b:s3.validate_rel_review(y,items))
    merged=copy.deepcopy(proposed); decisions=copy.deepcopy(review['review']['decisions']); newdec=s3.index(d['decisions'],'id')
    for section in ('new_classes','restrictions','anchors'):
        offset=len(merged[section]); merged[section].extend(x[section])
        for j in range(1,len(x[section])+1):
            old=f'{section}:{j:04d}'; decisions.append({**newdec[old],'id':f'{section}:{offset+j:04d}'})
    # Stage 4 reconstructs omissions from proposed restrictions and decisions.
    covered={r['subject'] for r in merged['restrictions']}
    merged['omissions']=[o for o in merged['omissions'] if o['subject'] not in covered]
    for o in x['omissions']:
        if o['subject'] not in covered and o['subject'] not in {v['subject'] for v in merged['omissions']}:merged['omissions'].append(o)
    final,withheld=s3.apply_rel_review(merged,{'decisions':decisions},s3.relational_items(merged))
    s3.validate_rel(final,classes,props,new,s3.index(ev,'id'))
    for k in ('new_classes','restrictions','anchors'):require(all(v in final[k] for v in rel[k]),'Previously retained relation lost')
    return merged,{'review':{'decisions':decisions},'withheld':withheld,'status':'provisional_semantic_review'},final

def overlay_validate(root,source_paths,updates,namespace,inv):
    # No local output is replaced until the unmodified Stage 4 compiler accepts a staged copy.
    with tempfile.TemporaryDirectory(prefix='stage3_recovery_') as tmp:
        stage=Path(tmp)
        for p,b in source_paths.items():
            dest=stage/p; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(updates.get(p,b))
        compiled=s4.compile_inputs(stage,namespace)
        return compiled[5],eligibility(stage,inv,compiled)

def main(root,args):
    start=time.monotonic(); namespace=args.namespace
    if (root/REC).exists():
        old=read(root,REC)
        if old.get('version')==VERSION and old.get('status')=='passed_provisional' and old.get('published_hashes')==hashes(snapshot(root,UPDATED)):
            s4.compile_inputs(root,namespace);print('Recovery already applied; no API calls.');return
    m,report,plan,ev,rel,proposed,review,inv,groups,classes,props,new,compiled=baseline(root,namespace)
    before=eligibility(root,inv,compiled); missing={p['id'] for p in before['pairs'] if not p['subject_ready']}
    # A new parent lacking active training structure is also a recovery subject.
    byiri={p['subject']:p['id'] for p in before['pairs']}
    missing|={byiri[p['parent']] for p in before['pairs'] if not p['parent_ready'] and p['parent'] in byiri}
    unresolved=[r['record_id'] for r in m['instance_mappings'] if not r['targets']]
    print(f'Recovery preflight PASSED: {len(unresolved)} unresolved records; {len(missing)} structurally inactive proposed classes; {before["eligible"]}/{before["total"]} eligible pairs; targeted research for unmapped records, then mapping and structural recovery.',flush=True)
    if args.preflight_only:return
    if not unresolved and not missing:print('No recovery required.');return
    im=read(root,G+'input_manifest.json'); rawpaths=set(inv['loaded_files'])|{f['path'] for f in im['csv_files']+im['reference_files']}
    rawpaths|={G+'stage3_input_snapshots/'+m['input_signature']+'.json'}
    paths=sorted(set(UPDATED+DEPENDENCIES)|rawpaths); initial=snapshot(root,paths); key=digest(dump(hashes(initial)))[:16]
    # Separate recovery checkpoint directory; exact request validation by V6 Runner.
    runner=RecoveryRunner(root,args,m['input_signature']); runner.dir=root/G/'stage3_recovery_checkpoints'/m['input_signature']/key
    require(runner.dir.resolve()==runner.dir,'Unsafe recovery directory'); require(os.getenv('LLM_MODEL')==m['model'],'Set LLM_MODEL to original Stage 3 model')
    _,_,_,originals,_,_,urls,domains=s3.prepare(root)
    original_evidence_count=len(ev)
    ev=research_unresolved(runner,groups,ev,m['instance_mappings'],urls,domains,originals)
    newplan=recover_mapping(runner,plan,groups,classes,new,ev,m['instance_mappings'])
    _,defaults,maps=s3.expand_plan(newplan,groups,classes,classes,ev)
    prop,rev,final=recover_structure(runner,classes,props,new,ev,rel,proposed,review,missing)
    newm={**m,'instance_mappings':maps,'source_mappings':defaults}; covered={r['subject'] for r in final['restrictions']+final['anchors']}
    perf=read(root,PERF)+runner.perf; newcalls=sum(x['status']=='new' for x in runner.perf)
    updated={**report,'mapped_records':sum(bool(x['targets']) for x in maps),'unresolved_records':sum(not x['targets'] for x in maps),'supporting_classes':len(final['new_classes']),'existential_restrictions':len(final['restrictions']),'anchor_proposals':len(final['anchors']),'withheld_relational_proposals':len(rev['withheld']),'uncovered_candidates':sorted(set(new)-covered),'independent_structure_proposals':len(covered),'record_overrides':len(newplan['record_overrides']),'new_api_calls':report['new_api_calls']+newcalls,'new_completed_responses':report['new_completed_responses']+newcalls,'elapsed_seconds':round(report['elapsed_seconds']+time.monotonic()-start,3),'recovery_version':VERSION,'evidence_items':len(ev),'records_without_scoped_evidence':sorted({r['record_id'] for r in maps}-{rid for e in ev for rid in e['record_ids']})}
    opt={**read(root,OPT),**updated,'target_counts':dict(sorted(Counter(t for r in maps for t in r['targets']).items())),'proposed_independent_structure_count':len(covered),'proposed_classes':[{'id':c['id'],'label':c['label'],'definition':c['definition'],'parent':c['parent'],'mapped_records':sum(c['id'] in r['targets'] for r in maps),'has_proposed_independent_structure':c['id'] in covered} for c in new.values()],'unresolved_record_ids':[r['record_id'] for r in maps if not r['targets']],'source_type_distribution':[{'group_id':k,'source_group':g['source_group'],'source_type':g['source_type'],'records':len(g['records']),'targets':dict(Counter(t for r in maps if r['record_id'] in s3.group_ids(g) for t in r['targets']))} for k,g in groups.items()], 'completed_tasks':sum(x['status'] in ('new','reused') for x in perf),'reused_tasks':sum(x['status']=='reused' for x in perf),'reported_total_tokens_all_responses':sum((x.get('usage') or {}).get('total_tokens',0) for x in perf),'reported_new_tokens':sum((x.get('usage') or {}).get('total_tokens',0) for x in perf if x['status']=='new'),'reported_server_side_tools_all_responses':sum((x.get('usage') or {}).get('num_server_side_tools_used',0) for x in perf)}
    # Preserve Stage 3's original report note and scope. Recovery itself has separate accounting.
    updates={k:dump(v) for k,v in {M:newm,P:newplan,E:ev,L:{'version':s3.VERSION,'status':'provisional','proposals':final},Q:prop,V:rev,A:final['anchors'],REPORT:updated,OPT:opt,PERF:perf}.items()}
    summary,after=overlay_validate(root,initial,updates,namespace,inv)
    require(after['eligible']>=before['eligible'],'Structural eligibility regressed');require(updated['unresolved_records']<=len(unresolved),'Mapping coverage regressed')
    require(snapshot(root,paths)==initial,'Inputs changed during recovery; refusing publication')
    backup=root/G/'stage3_recovery_backups'/key; require(backup.resolve()==backup,'Unsafe backup directory'); backup.mkdir(parents=True,exist_ok=True)
    for p in UPDATED:
        dst=backup/p; dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():require(dst.read_bytes()==initial[p],'Existing backup differs')
        else:s4.atomic(dst,initial[p])
    result={'version':VERSION,'status':'passed_provisional','input_signature':m['input_signature'],'before':{'unresolved':unresolved,'structural_eligibility':before},'after':{'unresolved':opt['unresolved_record_ids'],'structural_eligibility':after,'stage4_compiler':summary},'new_api_calls':newcalls,'new_evidence_items':len(ev)-original_evidence_count,'recovery_tasks':runner.perf,'discarded_structure_proposals':getattr(runner,'discarded_structure',[]),'elapsed_seconds':round(time.monotonic()-start,3),'backup':str(backup.relative_to(root)),'published_hashes':hashes(updates),'notes':['Targeted research restricted to source reference domains; original evidence, resolved mappings and retained support preserved. No new domain classes during recovery.','Formal HermiT and Stage 5 audit still required. No forced mappings or anchors.','Stage 3 retained-work counts do not account for unsuccessful previous network requests. Run Stage 4 onward before using old downstream outputs.']}
    try:
        for p in UPDATED:s4.atomic(s4.dest(root,p),updates[p])
        s4.write(s4.dest(root,REC),result)
    except BaseException:
        for p in UPDATED:s4.atomic(s4.dest(root,p),initial[p])
        raise
    print(f'Recovery PASSED (provisional): unresolved {len(unresolved)} -> {updated["unresolved_records"]}; eligible structural pairs {before["eligible"]} -> {after["eligible"]}/{after["total"]}; new API responses {newcalls}; Stage 4 compiler passed. Formal reasoning pending.',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--namespace',default=os.getenv('ONTOLOGY_EXTENSION_NAMESPACE',s4.DEFAULT_BASE));ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--resume',action='store_true');ap.set_defaults(refresh=False,audit_only=False);args=ap.parse_args();main(args.root.resolve(),args)

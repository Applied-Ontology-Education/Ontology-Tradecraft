"""Production Stage 4: compile and audit provisional OWL candidates offline.
Requires production Stages 1–3. No LLM calls; no writes to src or imports.
Preflight publishes provisional artifacts, but only status=passed permits Stage 5.
Training anchors and supporting axioms are separate from target subclass edges.
"""
from __future__ import annotations
import argparse
import base64
import csv
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit
from rdflib import Graph, BNode, URIRef, Literal, Namespace, RDF, RDFS, OWL, SKOS
from rdflib.compare import isomorphic

ROOT = Path(__file__).resolve().parent.parent
VERSION = 'candidate_axiom_manifest_v2'
DEFAULT_BASE = 'https://example.org/ontology-tradecraft/project-6/'

def require(ok, message):
    if not ok: raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def index(rows, key):
    result = {}
    for row in rows:
        v = row[key]
        require(v not in result, f'Duplicate {key}: {v}')
        result[v] = row
    return result

def text(v, context):
    require(isinstance(v, str) and v.strip(), f'Blank or invalid {context}')
    return v

def safe(root, relative, folder):
    p = root / relative
    require(p.resolve().is_relative_to(root/folder) and not p.is_symlink(), f'Unsafe path: {p}')
    return p

def dest(root, relative):
    require(relative.split('/')[0] in ('generated','reports'), 'Invalid output directory')
    p = safe(root, relative, relative.split('/')[0]); p.parent.mkdir(parents=True,exist_ok=True)
    require(p.parent.resolve()==p.parent, f'Redirected output directory: {p.parent}')
    return p

def atomic(path, content):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f: f.write(content)
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)

def write(path, obj):
    atomic(path,(json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))

def graph_read(path):
    return Graph().parse(path,format={'.ttl':'turtle','.owl':'xml','.rdf':'xml','.nt':'nt'}[path.suffix.lower()])

def save(path, graph, fmt='turtle'):
    data=graph.serialize(format=fmt,encoding='utf-8')
    # For small candidate fragments, compare blank-node structures exactly.
    # Full audit graphs are re-parsed and count/ground-triple checked; RDF/XML serialization
    # preserves all asserted axioms but no expensive whole-graph canonicalization is needed.
    check=Graph().parse(data=data,format=fmt)
    require(len(check)==len(graph),f'RDF round-trip count mismatch: {path.name}')
    require({t for t in graph if not any(isinstance(x,BNode) for x in t)}=={t for t in check if not any(isinstance(x,BNode) for x in t)},f'Ground RDF round-trip mismatch: {path.name}')
    if fmt=='turtle': require(isomorphic(graph,check),f'RDF round-trip mismatch: {path.name}')
    atomic(path,data)

def declared(g, kind):
    return {str(s) for s in g.subjects(RDF.type,kind) if isinstance(s,URIRef)}

def named_edges(g, equivalents=False):
    edges=defaultdict(set)
    for s,o in g.subject_objects(RDFS.subClassOf):
        if isinstance(s,URIRef) and isinstance(o,URIRef) and s!=o: edges[str(s)].add(str(o))
    if equivalents:
        for s,o in g.subject_objects(OWL.equivalentClass):
            if isinstance(s,URIRef) and isinstance(o,URIRef) and s!=o:
                edges[str(s)].add(str(o)); edges[str(o)].add(str(s))
    return edges

def ancestors(edges, s):
    visited=set(); stack=list(edges.get(s,()))
    while stack:
        p=stack.pop()
        if p not in visited: visited.add(p); stack.extend(edges.get(p,()))
    return visited

def without_headers(g, ontology_iri):
    out=Graph(); headers=set(g.subjects(RDF.type,OWL.Ontology))
    for prefix, ns in g.namespaces(): out.bind(prefix,ns)
    for t in g:
        if t[0] not in headers and t[1]!=OWL.imports: out.add(t)
    out.add((URIRef(ontology_iri),RDF.type,OWL.Ontology))
    return out

def compile_inputs(root, base):
    gen=root/'generated'; reports=root/'reports'
    im=read(gen/'input_manifest.json'); inv=read(gen/'ontology_inventory.json')
    require(im['version']=='input_manifest_v1' and im['source_read_only'] is True and inv['version']=='ontology_inventory_v2','Unexpected upstream contract')
    require(read(reports/'ingestion_report.json')['status']=='passed' and read(reports/'ontology_inventory_report.json')['status']=='passed','Stages 1 and 2 must pass')
    report3=read(reports/'mapping_proposals_report.json'); m=read(gen/'candidate_mappings.json')
    require(report3['status']=='passed_provisional' and m['status']=='provisional' and m['version']==report3['version']=='production_semantic_v1','Stage 3 must pass provisionally')
    require(m['input_signature']==report3['input_signature'] and re.fullmatch(r'input_[0-9]+',m['input_signature']),'Invalid Stage 3 input signature')
    require(report3['relational_review_completed'] is True,'Missing Stage 3 semantic review')
    require(im['module']['path']==inv['source_path'] and im['module']['ontology_iri']==inv['ontology_iri'] and not inv['unresolved_imports'],'Module/inventory mismatch or unresolved imports')
    srcpath=safe(root,inv['source_path'],'src'); src=graph_read(srcpath)
    require(len(src)==im['module']['rdf_triples'] and (URIRef(inv['ontology_iri']),RDF.type,OWL.Ontology) in src,'Source module differs from manifest')
    refs=inv['reference_files']; require(len(refs)==len(set(refs)) and set(inv['loaded_files'])==set(refs)|{inv['source_path']},'Invalid loaded files')
    universe=Graph(); graphs={inv['source_path']:src}
    for p in refs: graphs[p]=graph_read(safe(root,p,'imports'))
    for g in graphs.values():
        for t in g: universe.add(t)
    actual_imports={str(o) for g in graphs.values() for o in g.objects(None,OWL.imports)}
    resolution=index(inv['import_resolution'],'iri')
    require(actual_imports==set(resolution),'Local import closure differs from inventory')
    require(all(r['file'] in graphs for r in resolution.values()),'Unloaded import resolution target')
    existing=index(inv['classes'],'iri'); props=index(inv['object_properties'],'iri')
    require(set(existing)==declared(universe,OWL.Class) and set(props)==declared(universe,OWL.ObjectProperty),'Inventory declarations differ from local RDF')
    edges=named_edges(universe)
    for iri,c in existing.items():
        require(set(c['named_ancestors'])==ancestors(edges,iri)-{iri},f'Stale class ancestry: {iri}')
    for iri,p in props.items():
        for key,pred in [('domains',RDFS.domain),('ranges',RDFS.range)]:
            require(set(p[key])=={str(o) for o in universe.objects(URIRef(iri),pred) if isinstance(o,URIRef)},f'Stale property {key}: {iri}')
    with safe(root,im['artifacts']['master_data'],'generated').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    raw=read(safe(root,im['artifacts']['source_records'],'generated'))['records']
    originals=index(raw,'record_id'); source=index(rows,'record_id'); fields=im['canonical_fields']
    require(len(source)==im['record_count']==len(originals) and set(source)==set(originals),'Source record coverage mismatch')
    require(all(set(r)==set(fields) for r in rows),'Unexpected CSV fields')
    for rid,r in source.items(): require(all(str(originals[rid][k])==r[k] for k in fields),f'Source sidecar mismatch: {rid}')
    # The production Stage 3 snapshot records exact raw inputs. Refuse stale results.
    snap=read(safe(root,'generated/stage3_input_snapshots/'+m['input_signature']+'.json','generated'))
    paths={im['module']['path'],*inv['loaded_files'],*(f['path'] for f in im['csv_files']),*(f['path'] for f in im['reference_files'])}
    current={'manifest':im,'inventory':inv,'records':rows,'originals':originals,'files':{p:base64.b64encode(safe(root,p,'src' if p.startswith('src/') else 'imports').read_bytes()).decode('ascii') for p in sorted(paths)}}
    require(snap==current,'Stage 3 input snapshot differs; do not use stale LLM proposals')
    # Catch additions/removals of raw inputs, not just modifications to known paths.
    discovered={p.relative_to(root).as_posix() for p in (root/'src').iterdir() if p.is_file() and p.suffix.lower() in ('.csv','.ttl','.txt')}
    require(discovered=={p for p in paths if p.startswith('src/')},'Source directory changed since Stage 3')
    require(m['evidence_file']=='generated/mapping_evidence.json' and m['metadata_file']=='generated/enriched_records.json' and m['relational_patterns_file']=='generated/relational_patterns.json','Unexpected Stage 3 artifact paths')
    evidence=index(read(gen/'mapping_evidence.json'),'id'); domains={urlsplit(u).hostname.removeprefix('www.') for u in im['reference_urls']}
    scope=defaultdict(set)
    for eid,e in evidence.items():
        u=urlsplit(e['url']); h=(u.hostname or '').lower().removeprefix('www.')
        require(u.scheme=='https' and not u.username and any(h==d or h.endswith('.'+d) for d in domains),f'Evidence URL outside allowed domains: {eid}')
        text(e['claim'],f'evidence claim {eid}'); ids=e['record_ids']
        require(ids and len(ids)==len(set(ids)) and set(ids)<=source.keys(),f'Invalid evidence scope: {eid}')
        for rid in ids: scope[rid].add(eid)
    def meta(x, allowed, required=True, scored=True):
        refs=x['evidence_refs']; require(isinstance(refs,list) and len(refs)==len(set(refs)) and set(refs)<=set(allowed) and (refs or not required),f'Invalid evidence refs: {x.get("id",x.get("record_id",x.get("subject")))}')
        out={'rationale':text(x['rationale'],'rationale'),'evidence_refs':refs}
        if scored:
            v=x['llm_plausibility']; require(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1,'Invalid plausibility'); out['llm_plausibility']=v
        return out
    changes=read(gen/'metadata_enrichment.json'); reconstructed={rid:dict(r) for rid,r in source.items()}; seen=set()
    for x in changes:
        rid=x['record_id']; field=x['field']; require(rid in source and re.fullmatch(r'[a-z][a-z0-9_]*',field) and (rid,field) not in seen,'Invalid/duplicate metadata enrichment'); seen.add((rid,field))
        require(field not in {'record_id','source_file','source_row','source_group','targets','rationale','llm_plausibility','evidence_refs','status','mapping_origin','source_values','normalized_values'},f'Reserved enrichment field: {field}')
        require(not reconstructed[rid].get(field) and x['original_value']==reconstructed[rid].get(field,''),'Enrichment overwrites original value')
        require(x['origin']=='llm_evidence_enrichment' and x['status']=='supported_provisional','Invalid enrichment provenance')
        meta(x,scope[rid],scored=False); reconstructed[rid][field]=text(x['value'],'enriched value')
    efile=read(gen/'enriched_records.json'); require(efile['version']==m['version'],'Enriched records version mismatch')
    enriched=index(efile['records'],'record_id'); require(reconstructed==enriched,'Enrichment replay differs from enriched records')
    maps=index(m['instance_mappings'],'record_id'); require(set(maps)==set(source),'Mapping coverage mismatch')
    domain=index(m['new_classes'],'id'); relfile=read(gen/'relational_patterns.json'); rel=relfile['proposals']; proposed=read(gen/'relational_patterns_proposed.json'); review=read(gen/'relational_semantic_review.json')
    require(relfile['status']=='provisional' and relfile['version']==m['version'] and review['status']=='provisional_semantic_review','Invalid relational status')
    require(read(gen/'training_anchor_proposals.json')==rel['anchors'],'Anchor files differ')
    # Reconstruct the independent review, including dependent pruning. No domain-specific exclusions.
    items={f'{k}:{i:04d}':{'kind':k,'proposal':x} for k in ('new_classes','restrictions','anchors') for i,x in enumerate(proposed[k],1)}
    decisions=index(review['review']['decisions'],'id'); require(set(decisions)==set(items),'Incomplete review decisions')
    kept={k:[] for k in ('new_classes','restrictions','anchors')}; withheld=[]
    for key,it in items.items():
        d=decisions[key]; require(d['decision'] in ('retain','withhold'),'Unknown review decision'); text(d['rationale'],'review rationale')
        if d['decision']=='retain': kept[it['kind']].append(it['proposal'])
        else: withheld.append({'id':key,**it,'reason':d['rationale']})
    ps=index(proposed['new_classes'],'id'); ks=index(kept['new_classes'],'id'); used=set(); good=[]
    for r in kept['restrictions']:
        f=r['filler']; chain=set(); valid=True
        while f in ps:
            require(f not in chain,'Supporting class cycle'); chain.add(f)
            if f not in ks: valid=False; break
            f=ks[f]['parent']
        if valid: good.append(r); used.update(chain)
        else: withheld.append({'kind':'restrictions','proposal':r,'reason':'Supporting class dependency withheld'})
    kept['restrictions']=good
    for c in kept['new_classes']:
        if c['id'] not in used: withheld.append({'kind':'new_classes','proposal':c,'reason':'Not required by any retained restriction'})
    kept['new_classes']=[c for c in kept['new_classes'] if c['id'] in used]
    kept['omissions']=list(proposed['omissions'])+[{'subject':s,'reason':'All proposed restrictions withheld by independent semantic review or dependencies'} for s in sorted({r['subject'] for r in proposed['restrictions']}-{r['subject'] for r in good})]
    require(kept==rel and withheld==review['withheld'],'Relational review replay differs')
    support=index(rel['new_classes'],'id'); allnew={**domain,**support}; require(not set(domain)&set(support),'Duplicate domain/support ID')
    require(len(domain)==report3['new_classes'] and len(support)==report3['supporting_classes'] and len(rel['restrictions'])==report3['existential_restrictions'] and len(rel['anchors'])==report3['anchor_proposals'] and len(withheld)==report3['withheld_relational_proposals'] and len(changes)==report3['metadata_enrichments'] and len(evidence)==report3['evidence_items'] and len(maps)==report3['records'],'Stage 3 report counts differ')
    # Preserve the existing project namespace convention; support namespace is separate.
    require(re.fullmatch(r'https?://[^\s?#]+[/#]',base) is not None,'Namespace must be an HTTP(S) base ending in / or #')
    occupied={str(x) for t in universe for x in t if isinstance(x,URIRef)}
    def resolve(cid):
        if cid in domain: return URIRef(base+'class/'+cid.split(':',1)[1])
        if cid in support: return URIRef(base+'support/'+cid.split(':',1)[1])
        require(cid in existing,f'Unknown established class: {cid}'); return URIRef(cid)
    labels={v.strip().casefold() for c in existing.values() for v in c['labels']+c.get('alternative_labels',[])}
    for cid,c in allnew.items():
        prefix='new:' if cid in domain else 'support:'
        require(re.fullmatch(re.escape(prefix)+r'[a-z][a-z0-9_]*',cid),f'Invalid class ID: {cid}')
        label=text(c['label'],cid+' label').strip().casefold(); require(label not in labels,f'Duplicate class label: {label}'); labels.add(label)
        text(c['definition'],cid+' definition'); meta(c,evidence)
        require(isinstance(c['alternative_labels'],list) and all(isinstance(a,str) and a.strip() for a in c['alternative_labels']),'Invalid alternative labels')
        permitted=domain if cid in domain else support
        parent=c['parent']; chain={cid}
        while parent in permitted:
            require(parent not in chain,f'Class hierarchy cycle: {cid}'); chain.add(parent); parent=permitted[parent]['parent']
        require(parent in existing,f'Unknown or cross-dependent parent: {parent}')
        require(str(resolve(cid)) not in occupied,f'IRI collision: {cid}')
    tbox,abox,sg,ag=Graph(),Graph(),Graph(),Graph()
    for g in (tbox,abox,sg,ag): g.bind('project',Namespace(base)); g.bind('skos',SKOS)
    manifest={'version':VERSION,'status':'provisional','namespace':base,'model':m['model'],'input_signature':m['input_signature'],'source_path':inv['source_path'],'reference_files':refs,'tbox_candidates':[],'abox_candidates':[],'supporting_class_candidates':[],'restriction_candidates':[],'anchor_candidates':[],'records':[],'unresolved_records':[],'evidence':list(evidence.values()),'source_mappings':m['source_mappings'],'withheld_relational_proposals':withheld,'metadata_enrichments':changes}
    for collection,g,section,prefix in [(domain,tbox,'tbox_candidates','TBOX_'),(support,sg,'supporting_class_candidates','SUPPORT_')]:
        for cid,c in sorted(collection.items()):
            s,p=resolve(cid),resolve(c['parent']); g.add((s,RDF.type,OWL.Class)); g.add((s,RDFS.label,Literal(c['label'],lang='en'))); g.add((s,SKOS.definition,Literal(c['definition'],lang='en'))); g.add((s,RDFS.subClassOf,p))
            for a in c['alternative_labels']: g.add((s,SKOS.altLabel,Literal(a,lang='en')))
            manifest[section].append({'candidate_id':prefix+cid.split(':',1)[1],'proposal_id':cid,'subject':str(s),'predicate':str(RDFS.subClassOf),'object':str(p),'label':c['label'],'definition':c['definition'],'alternative_labels':c['alternative_labels'],**meta(c,evidence)})
    intended=universe+tbox+sg; intended_edges=named_edges(intended); property_flags=[]; restrictions=set(); covered=set()
    for i,r in enumerate(rel['restrictions'],1):
        s,p,f=r['subject'],r['property'],r['filler']; require(s in domain and p in props and f in existing.keys()|support.keys(),'Invalid restriction or target-dependent filler')
        require((s,p,f) not in restrictions,'Duplicate restriction'); restrictions.add((s,p,f)); covered.add(s)
        md=meta(r,domain[s]['evidence_refs']); si,pi,fi=resolve(s),URIRef(p),resolve(f)
        # Named domain/range mismatch is a review flag, not a closed-world contradiction.
        for key,entity in [('domains',si),('ranges',fi)]:
            lineage=ancestors(intended_edges,str(entity))|{str(entity)}
            for expected in props[p][key]:
                if expected not in lineage and expected!=str(OWL.Thing): property_flags.append({'subject':s,'property':p,'filler':f,'kind':key,'expected':expected,'reason':'Not established by asserted named ancestry; formal reasoning required'})
        b=BNode(f'restriction_{i:04d}'); sg.add((si,RDFS.subClassOf,b)); sg.add((b,RDF.type,OWL.Restriction)); sg.add((b,OWL.onProperty,pi)); sg.add((b,OWL.someValuesFrom,fi))
        manifest['restriction_candidates'].append({'candidate_id':f'RESTRICTION_{i:04d}','subject':str(si),'property':p,'filler':str(fi),'proposal_subject':s,'proposal_filler':f,**md})
    omissions=index(rel['omissions'],'subject'); require(set(omissions)|covered==set(domain) and not set(omissions)&covered,'Relational coverage mismatch')
    anchors=index(rel['anchors'],'subject')
    for s,a in anchors.items():
        p=a['parent']; require(s in domain and p in existing and p!=domain[s]['parent'],'Invalid anchor')
        terminal=domain[s]['parent']
        while terminal in domain: terminal=domain[terminal]['parent']
        allowed=ancestors(edges,terminal)|({terminal} if domain[s]['parent'] in domain else set())
        require(p in allowed,f'Anchor not a broader established superclass: {s}'); si=resolve(s); ag.add((si,RDF.type,OWL.Class)); ag.add((si,RDFS.subClassOf,URIRef(p)))
        manifest['anchor_candidates'].append({'candidate_id':'ANCHOR_'+s.split(':',1)[1],'subject':str(si),'object':p,'proposal_id':s,**meta(a,domain[s]['evidence_refs'],scored=False)})
    for rid,r in sorted(maps.items()):
        require(re.fullmatch(r'rec_[0-9]+',rid),f'Invalid record ID: {rid}')
        mapping_fields={'targets','rationale','llm_plausibility','evidence_refs','status','mapping_origin'}
        require({k:v for k,v in r.items() if k not in mapping_fields}==enriched[rid],f'Mapping metadata differs from enriched record: {rid}')
        ts=r['targets']; require(isinstance(ts,list) and len(ts)==len(set(ts)) and set(ts)<=existing.keys()|domain.keys(),'Invalid mapping targets')
        require(r['status']==('proposed' if ts else 'unresolved'),f'Mapping status mismatch: {rid}'); md=meta(r,scope[rid],required=bool(ts)); text(r['mapping_origin'],'mapping origin')
        si=URIRef(base+'individual/'+rid); require(str(si) not in occupied,'Individual IRI collision')
        manifest['records'].append({**enriched[rid],'original_source_values':originals[rid]['source_values'],'individual_iri':str(si),'targets':ts,'status':r['status'],'mapping_origin':r['mapping_origin'],**md})
        if not ts: manifest['unresolved_records'].append(rid); continue
        label=text(r['name'],f'mapped record name: {rid}')
        abox.add((si,RDF.type,OWL.NamedIndividual)); abox.add((si,RDFS.label,Literal(label)))
        for i,c in enumerate(sorted(ts),1):
            oi=resolve(c); abox.add((si,RDF.type,oi)); manifest['abox_candidates'].append({'candidate_id':f'ABOX_{rid}_{i:02d}','subject':str(si),'predicate':str(RDF.type),'object':str(oi),'record_id':rid,'proposal_target':c,'mapping_origin':r['mapping_origin'],**md})
    require(len(maps)-len(manifest['unresolved_records'])==report3['mapped_records'] and len(manifest['unresolved_records'])==report3['unresolved_records'],'Mapping totals differ from report')
    actual={(str(s),str(o)) for s,o in abox.subject_objects(RDF.type) if o!=OWL.NamedIndividual}; require(actual=={(x['subject'],x['object']) for x in manifest['abox_candidates']},'ABox mismatch')
    target_pairs={(x['subject'],x['object']) for x in manifest['tbox_candidates']}
    declarations=Graph()
    for cid in domain: declarations.add((resolve(cid),RDF.type,OWL.Class))
    # Full local asserted context + support + anchors + declarations, never target edges or ABox.
    training_context=without_headers(universe,base+'audit/training_context')+sg+ag+declarations
    training_edges=named_edges(training_context,True)
    require(not {(s,p) for s,p in target_pairs if p in ancestors(training_edges,s)},'Target axiom leakage via named ancestry or equivalence')
    require(not declared(abox,OWL.NamedIndividual)&declared(training_context,OWL.NamedIndividual),'Candidate individual leakage')
    full_context=without_headers(universe,base+'audit/proposed_context')+tbox+sg
    # Anchors are training-only: never insert them into the proposed publication graph.
    coverage=[{'proposal_id':cid,'iri':str(resolve(cid)),'has_anchor':cid in anchors,'has_restriction':cid in covered,'has_independent_structural_evidence':cid in anchors or cid in covered} for cid in sorted(domain)]
    manifest.update(training_coverage=coverage,relational_omissions=list(omissions.values()),property_review_flags=property_flags)
    summary={'version':VERSION,'status':'preflight_passed','source_triples':len(src),'established_context_triples':len(universe),'new_classes':len(domain),'supporting_classes':len(support),'named_subclass_candidates':len(domain),'supporting_named_subclass_axioms':len(support),'existential_restrictions':len(restrictions),'total_proposed_logical_tbox_axioms':len(domain)+len(support)+len(restrictions),'training_anchors':len(anchors),'source_records':len(maps),'named_individuals':len(declared(abox,OWL.NamedIndividual)),'direct_class_assertion_candidates':len(actual),'unresolved_records':len(manifest['unresolved_records']),'multi_type_records':sum(len(r['targets'])>1 for r in maps.values()),'tbox_triples':len(tbox),'supporting_tbox_triples':len(sg),'anchor_triples':len(ag),'abox_triples':len(abox),'metadata_enrichments_verified':len(changes),'evidence_items':len(evidence),'withheld_relational_proposals':len(withheld),'target_counts':dict(sorted(Counter(x['proposal_target'] for x in manifest['abox_candidates']).items())),'training_coverage':coverage,'uncovered_candidates':[x['proposal_id'] for x in coverage if not x['has_independent_structural_evidence']],'property_review_flags':property_flags,'formal_audit_pending':True,'new_api_calls':0,'notes':['All candidates remain provisional. Semantic review is not a proof of real-world correctness.','No artificial anchors are synthesized. Candidates lacking independent structural evidence must not receive random-vector scores.','The exact Stage 5/6 training graph requires a separate leakage audit before training.','Evidence reference scope checked; no online source re-fetch or independent semantic verification.']}
    return tbox,abox,sg,ag,manifest,summary,training_context,full_context,target_pairs

def robot_command(args):
    jar=args.robot_jar or os.environ.get('ROBOT_JAR')
    if jar:
        p=Path(jar).expanduser().resolve(); require(p.is_file(),f'ROBOT jar not found: {p}'); return ['java','-jar',str(p)]
    exe=shutil.which('robot'); require(exe,'ROBOT not on PATH; use --robot-jar or ROBOT_JAR'); return [exe]

def reason(root,args,command,name,checked,targets,expect_targets):
    inp=dest(root,f'generated/stage4_{name}.owl'); out=dest(root,f'generated/stage4_{name}_reasoned.owl'); log=dest(root,f'reports/stage4_{name}_hermit.log')
    out.unlink(missing_ok=True)
    cmd=command+['reason','--reasoner','hermit','--input',str(inp),'--output',str(out),'--axiom-generators','SubClass EquivalentClass','--include-indirect','true','--remove-redundant-subclass-axioms','false','--equivalent-classes-allowed','all']
    print(f'  Running HermiT: {name}',flush=True)
    with log.open('w',encoding='utf-8') as handle:
        if os.name=='nt' and Path(command[0]).suffix.lower() in ('.bat','.cmd'):
            run=subprocess.run(subprocess.list2cmdline(cmd),shell=True,stdout=handle,stderr=subprocess.STDOUT,timeout=args.timeout)
        else: run=subprocess.run(cmd,stdout=handle,stderr=subprocess.STDOUT,timeout=args.timeout)
    require(run.returncode==0 and out.is_file(),f'HermiT failed (exit {run.returncode}); inspect {log}')
    g=graph_read(out); require(checked<=declared(g,OWL.Class),'Reasoner output missing checked class declarations'); edges=named_edges(g,True)
    unsat=sorted(s for s in checked if s==str(OWL.Nothing) or str(OWL.Nothing) in ancestors(edges,s)); require(not unsat,f'Unsatisfiable classes: {unsat}')
    entailed={(s,p) for s,p in targets if p in ancestors(edges,s)}
    require(entailed== (targets if expect_targets else set()),f'Unexpected target entailment result: {sorted(entailed)}')
    return {'status':'passed','reasoner':'HermiT','checked_classes':len(checked),'unsatisfiable_checked_classes':0,'target_axioms_entailed':len(entailed),'reasoned_triples':len(g),'log':log.relative_to(root).as_posix()}

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--robot-jar',type=Path); ap.add_argument('--timeout',type=int,default=900); ap.add_argument('--namespace',default=os.environ.get('ONTOLOGY_EXTENSION_NAMESPACE',DEFAULT_BASE)); args=ap.parse_args(); root=args.root.resolve()
    report=dest(root,'reports/candidate_axioms_report.json'); result={'status':'running','version':VERSION}; write(report,result)
    try:
        require(args.timeout>0,'Invalid timeout')
        t,a,s,h,manifest,result,training,full,targets=compile_inputs(root,args.namespace)
        for name,g in [('candidate_tbox.ttl',t),('candidate_abox.ttl',a),('supporting_tbox.ttl',s),('training_anchors.ttl',h)]: save(dest(root,'generated/'+name),g)
        write(dest(root,'generated/candidate_axiom_manifest.json'),manifest)
        save(dest(root,'generated/stage4_training_context.owl'),training,'xml'); save(dest(root,'generated/stage4_proposed_context.owl'),full,'xml')
        result['formal_checks']={}; write(report,result)
        print('Stage 4 preflight PASSED (formal audit pending)',flush=True)
        for k in ('new_classes','supporting_classes','existential_restrictions','training_anchors','total_proposed_logical_tbox_axioms','named_individuals','direct_class_assertion_candidates','unresolved_records','multi_type_records','uncovered_candidates','new_api_calls'): print(f'  {k}: {result[k]}',flush=True)
        if args.preflight_only: return
        cmd=robot_command(args); checked={x['subject'] for x in manifest['tbox_candidates']+manifest['supporting_class_candidates']}|{p for _,p in targets}
        result['formal_checks']['training_context']=reason(root,args,cmd,'training_context',checked,targets,False); write(report,result)
        result['formal_checks']['proposed_context']=reason(root,args,cmd,'proposed_context',checked,targets,True)
        result.update(status='passed',formal_audit_pending=False); write(report,result)
        print('Stage 4 PASSED: provisional candidates compiled and both HermiT audits passed',flush=True)
    except Exception as e:
        write(report,{**result,'status':'failed','formal_audit_pending':True,'error':str(e)}); raise

if __name__=='__main__': main()

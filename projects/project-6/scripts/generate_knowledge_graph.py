"""Production Stage 9: construct a provisional ABox and a targeted review plan.
No API calls or mOWL training. Stage 10 resolves ambiguous/blocked mappings;
Stage 11 alone publishes output/kgout.ttl. Preflight is read-only. Requires
production Stages 4–8 and their audited artifacts/checkpoints.
"""
from __future__ import annotations
import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path
from rdflib import Graph, URIRef, Literal, RDF, RDFS, OWL
from rdflib.compare import isomorphic
import merge_and_reason as s8
import generate_candidate_axioms as s4
import filter_candidates_hybrid as s7

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'knowledge_graph_v2'
require = s4.require
REPORT = 'reports/knowledge_graph_report.json'
MAPPINGS = 'reports/knowledge_graph_mappings.json'
ABOX = 'generated/provisional_abox.ttl'
INPUT = 'generated/kg_reasoning_input.owl'
REASONED = 'generated/kg_reasoned.owl'
LOG = 'reports/kg_hermit.log'


def verify_stage8(root, reconstructed):
    merged, full, pairs, new, expected = reconstructed
    actual = s7.read(root, 'reports/merge_reason_report.json')
    require(actual['version'] == s8.VERSION and actual['status'] == 'passed'
            and actual['hermit_status'] == 'passed'
            and actual['formal_reasoning_pending'] is False
            and actual['publication_written'] is True
            and actual['new_unsatisfiable_classes'] == 0,
            'Stage 8 must pass before Stage 9')
    for k, v in expected.items():
        if k not in ('status', 'formal_reasoning_pending', 'publication_written'):
            s7.match(actual[k], v, 'Stage 8 report mismatch: '+k)
    require(actual['output'] == 'output/neomodule.ttl'
            and actual['reasoning_input'] == 'generated/neomodule_reasoning_input.owl'
            and actual['reasoned_output'] == 'generated/neomodule_reasoned.owl',
            'Unexpected Stage 8 artifact paths')
    neo = s4.graph_read(s8.publication(root))
    require(isomorphic(neo, merged), 'Published ontology differs from exact Stage 8 merge')
    prior = s4.graph_read(s4.safe(root, actual['reasoning_input'], 'generated'))
    require(isomorphic(prior, full), 'Stage 8 reasoning input differs from reconstructed context')
    reasoned = s4.graph_read(s4.safe(root, actual['reasoned_output'], 'generated'))
    formal = s8.verify_reasoned(reasoned, full, pairs, new)
    for k, v in formal.items():
        require(actual['formal_checks']['merged_context'][k] == v,
                'Stage 8 formal report mismatch: '+k)
    require(actual['reasoned_triples'] == len(reasoned), 'Stage 8 reasoned triple count mismatch')
    return neo, full, pairs, new, actual


def assemble(root, verified):
    """Use verified Stage 8 context; replay the individual availability decisions.
    No alternative type is asserted simply because its class is available.
    """
    neo, full8, pairs, new, r8 = verified
    m = s7.read(root, 'generated/candidate_axiom_manifest.json')
    h = s7.read(root, 'reports/hybrid_scores.json')
    r7 = s7.read(root, 'reports/hybrid_filter_report.json')
    plan = s7.read(root, 'reports/abox_class_availability.json')
    require(m['version'] == s4.VERSION and m['status'] == 'provisional'
            and all(x['input_signature'] == r8['input_signature'] for x in (m,h,r7,plan))
            and m['namespace'] == r8['namespace'] == r7['namespace']
            and plan['status'] == 'availability_only_pending_semantic_review', 'Upstream provenance mismatch')
    records = s4.index(m['records'], 'record_id')
    candidates = s4.index(m['abox_candidates'], 'candidate_id')
    plans = s4.index(plan['records'], 'record_id')
    evidence = s4.index(m['evidence'], 'id')
    require(evidence == s4.index(s7.read(root,'generated/mapping_evidence.json'),'id'), 'Evidence registry mismatch')
    require(records.keys() == plans.keys() and len(records) == r7['record_count'], 'Record coverage mismatch')
    require(len(candidates) == r7['abox_candidate_count'], 'Candidate count mismatch')
    available_ids = set(h['abox_available_ids']); blocked_ids = set(h['abox_blocked_ids'])
    require(not available_ids & blocked_ids and available_ids | blocked_ids == candidates.keys()
            and sorted(available_ids) == plan['available_candidate_ids']
            and sorted(blocked_ids) == plan['blocked_candidate_ids'], 'Candidate partition mismatch')
    # Only established and accepted *domain* classes may be direct source-record types.
    # Supporting classes remain in the ontology but are not automatically mapping targets.
    known = set(map(str,s8.classes(full8)))
    support = {q['subject'] for q in m['supporting_class_candidates']}
    allowed = known - support - {str(OWL.Nothing),str(OWL.Thing)}
    target_map = s4.index(m['tbox_candidates'], 'subject')
    withheld = set(r8['withheld_class_iris'])
    require(not withheld & known, 'Withheld classes present in augmented context')
    occupied = {str(x) for t in full8 for x in t if isinstance(x,URIRef)}
    grouped = defaultdict(list)
    for q in candidates.values():
        require(q['record_id'] in records,'Unknown candidate record'); grouped[q['record_id']].append(q)
    original_graph = Graph(); abox = Graph(); rows=[]; seen=set(); asserted=[]; deferred=[]
    for rid, r in sorted(records.items()):
        p=plans[rid]; iri=r['individual_iri']; u=URIRef(iri)
        require(iri == m['namespace']+'individual/'+rid and iri not in occupied and iri not in seen,'Individual IRI collision: '+rid)
        seen.add(iri)
        require(all(p[k]==r[k] for k in ('individual_iri','name','source_type')), 'Review plan record mismatch: '+rid)
        label=s4.text(r['name'],'record label '+rid)
        declarations=[(u,RDF.type,OWL.NamedIndividual),(u,RDFS.label,Literal(label))]
        for t in declarations: abox.add(t)
        if r['targets']:
            for t in declarations: original_graph.add(t)
        original=s4.index(p['original_candidates'],'candidate_id'); expected=s4.index(grouped[rid],'candidate_id')
        require(original.keys()==expected.keys() and len(expected)==len(r['targets']) and {q['proposal_target'] for q in expected.values()}==set(r['targets']), 'Candidate coverage mismatch: '+rid)
        options=[]; direct=[]
        for cid,q in sorted(expected.items()):
            a=original[cid]; require({k:v for k,v in a.items() if k not in ('availability','fallback_review_options')}==q,'Candidate provenance changed: '+cid)
            require(q['subject']==iri and q['predicate']==str(RDF.type) and q['record_id']==rid,'Invalid individual assertion: '+cid)
            for k in ('mapping_origin','rationale','llm_plausibility','evidence_refs'):
                require(q[k]==r[k],'Record mapping provenance mismatch: '+cid+' '+k)
            refs=q['evidence_refs']; require(refs and len(refs)==len(set(refs)) and all(e in evidence and rid in evidence[e]['record_ids'] for e in refs),'Evidence scope mismatch: '+cid)
            target=q['object']; original_graph.add((u,RDF.type,URIRef(target)))
            # Stage 7 reports availability, not an acceptance decision.
            if cid in available_ids:
                require(target in allowed and a['availability']=='class_available' and not a['fallback_review_options'],'Unavailable direct mapping: '+cid)
                direct.append(q)
            else:
                require(target not in known and a['availability']=='blocked_class_not_selected','Incorrect blocked class: '+cid)
                path=[target]; cur=target
                while cur in target_map and cur not in allowed:
                    cur=target_map[cur]['object']; require(cur not in path,'Provisional ancestry cycle'); path.append(cur)
                expected_fallback=[{'class_iri':cur,'provisional_ancestry_path':path,'status':'review_only_not_asserted'}] if cur in allowed else []
                require(a['fallback_review_options']==expected_fallback,'Fallback path mismatch: '+cid)
            options.append(a)
        n=len(direct)
        status='no_proposed_mapping' if not options else 'fallback_review_required' if n==0 else 'partially_blocked_review_required' if n<len(options) else 'multiple_available_review_required' if n>1 else 'available_pending_semantic_validation'
        require(p['status']==status and p['available_count']==n,'Review status mismatch: '+rid)
        chosen=direct[0] if status=='available_pending_semantic_validation' else None
        if chosen:
            abox.add((u,RDF.type,URIRef(chosen['object']))); asserted.append(chosen['candidate_id'])
        else: deferred.append(rid)
        rows.append({'record_id':rid,'individual_iri':iri,'name':label,'source_type':r['source_type'],
                     'source_record':r,'availability_status':status,'original_candidates':options,
                     'provisional_candidate_id':chosen['candidate_id'] if chosen else None,
                     'provisional_type':chosen['object'] if chosen else None,
                     'review_required':chosen is None,
                     'status':'provisional_single_available_mapping' if chosen else 'deferred_to_stage10'})
    require(isomorphic(original_graph,s4.graph_read(s4.safe(root,'generated/candidate_abox.ttl','generated'))),'Stage 4 ABox differs from manifest')
    require(len(abox)==2*len(records)+len(asserted),'Unexpected provisional graph triples')
    require(set(map(str,abox.subjects(RDF.type,OWL.NamedIndividual)))==seen,'Provisional individual coverage mismatch')
    require(not withheld & {str(x) for t in abox for x in t if isinstance(x,URIRef)},'Withheld class leaked into ABox')
    counts=dict(sorted(Counter(q['availability_status'] for q in rows).items()))
    require(counts==plan['record_status_counts']==r7['record_status_counts'],'Record availability totals mismatch')
    require(len(available_ids)==r7['abox_class_available'] and len(blocked_ids)==r7['abox_class_blocked'],'Availability counts mismatch')
    require(not set(abox)&set(full8),'Provisional ABox overlaps existing context')
    # Use exactly the Stage 8 logical context; change only the synthetic ontology header.
    full=s4.without_headers(full8,m['namespace']+'audit/stage9')+abox
    require(not list(full.objects(None,OWL.imports)) and s8.classes(full)==s8.classes(full8),'Invalid combined reasoning context')
    contract={'version':VERSION,'status':'provisional_pending_stage10','input_signature':m['input_signature'],
              'namespace':m['namespace'],'records':rows,'evidence':m['evidence'],'metadata_enrichments':m['metadata_enrichments'],
              'provisional_candidate_ids':sorted(asserted),'review_record_ids':deferred,
              'available_candidate_ids':sorted(available_ids),'blocked_candidate_ids':sorted(blocked_ids),
              'note':'No fallback or competing classification asserted. One available candidate and no blocked alternatives is required for a provisional type. Stage 10 must resolve deferred records using scoped evidence; Stage 11 alone publishes final ABox.'}
    report={'version':VERSION,'status':'preflight_passed','input_signature':m['input_signature'],'namespace':m['namespace'],
            'source_records':len(records),'named_individuals':len(records),'original_candidate_assertions':len(candidates),
            'available_candidate_assertions':len(available_ids),'blocked_candidate_assertions':len(blocked_ids),
            'provisional_direct_class_assertions':len(asserted),'records_without_provisional_type':len(deferred),
            'review_records':len(deferred),'review_record_ids':deferred,'record_status_counts':counts,
            'deferred_available_candidate_assertions':len(available_ids)-len(asserted),'fallback_assertions_added':0,
            'abox_triples':len(abox),'reasoning_context_triples':len(full),'augmented_ontology_triples':len(neo),
            'evidence_items':len(evidence),'metadata_enrichments_preserved':len(m['metadata_enrichments']),
            'target_counts':dict(sorted(Counter(q['provisional_type'] for q in rows if q['provisional_type']).items())),
            'stage8_verified':True,'formal_reasoning_pending':True,'provisional_written':False,'final_publication_written':False,
            'accepted_assertions':0,'new_api_calls':0,'model_training_runs':0,
            'notes':['All source records retain identity and label, including unresolved records. Untyped here means no direct domain class asserted, not that OWL entails absence of a type.','Competing and blocked mappings are deferred, not rejected as false.','Provisional types reuse Stage 3 scoped evidence; neither logical consistency nor availability proves real-world accuracy.','Metadata and evidence are preserved in the mapping report, not turned into unmodeled RDF properties.','Stage 10 must resolve review records; Stage 11 validates and publishes output/kgout.ttl. No inferred types materialized.']}
    return abox,full,pairs,new,contract,report


def build(root):
    return assemble(root,verify_stage8(root,s8.build(root)))


def snapshot(root):
    data=s8.merge_snapshot(root)
    for name in ('reports/merge_reason_report.json','generated/neomodule_reasoning_input.owl','generated/neomodule_reasoned.owl','generated/candidate_abox.ttl','generated/mapping_evidence.json','output/neomodule.ttl'):
        p=s4.safe(root,name,name.split('/')[0]); data[name]=p.read_bytes()
    return data


def verify_reasoned(reasoned, full, pairs, new, abox):
    result=s8.verify_reasoned(reasoned,full,pairs,new)
    require(all(t in reasoned for t in abox if t[1]==RDF.type),'Reasoned output missing asserted ABox type or individual declaration')
    result['asserted_abox_type_triples_verified']=sum(1 for t in abox if t[1]==RDF.type)
    return result


def run(root,args):
    started=time.perf_counter(); result={}
    if not args.preflight_only:
        report=s4.dest(root,REPORT); s4.write(report,{'version':VERSION,'status':'running','formal_reasoning_pending':True,'provisional_written':False,'final_publication_written':False})
    try:
        require(args.timeout>0,'Timeout must be positive')
        before=snapshot(root); abox,full,pairs,new,contract,result=build(root)
        require(before==snapshot(root),'Stage 9 inputs changed during validation')
        print('Stage 9 preflight PASSED (provisional ABox; formal audit pending)',flush=True)
        for k in ('source_records','named_individuals','available_candidate_assertions','blocked_candidate_assertions','provisional_direct_class_assertions','review_records','deferred_available_candidate_assertions','abox_triples','reasoning_context_triples','new_api_calls'):
            print(f'  {k}: {result[k]}',flush=True)
        if args.preflight_only: return result
        inp=s4.dest(root,INPUT); out=s4.dest(root,REASONED); log=s4.dest(root,LOG)
        s4.save(inp,full,'xml'); require(isomorphic(full,s4.graph_read(inp)),'Reasoning input serialization mismatch'); audited=inp.read_bytes()
        out.unlink(missing_ok=True)
        command=s4.robot_command(args)
        print('  Running HermiT on provisional ABox and augmented ontology',flush=True)
        code=s8.invoke(command,['reason','--reasoner','hermit','--input',str(inp),'--output',str(out),'--axiom-generators','SubClass EquivalentClass','--include-indirect','true','--remove-redundant-subclass-axioms','false','--equivalent-classes-allowed','all'],log,args.timeout)
        require(code==0 and out.is_file(),f'HermiT failed (exit {code}); see {log}')
        formal=verify_reasoned(s4.graph_read(out),full,pairs,new,abox); formal['log']=LOG
        require(before==snapshot(root) and audited==inp.read_bytes(),'Stage 9 inputs changed during reasoning')
        # Preserve previous provisional artifacts if publication fails. A failed report
        # always invalidates them for downstream use. Never touch final kgout.ttl.
        a=s4.dest(root,ABOX); b=s4.dest(root,MAPPINGS); previous={p:p.read_bytes() if p.exists() else None for p in (a,b)}
        try:
            s4.save(a,abox); s4.write(b,contract)
            result.update(status='passed_pending_stage10',hermit_status='passed',formal_reasoning_pending=False,provisional_written=True,formal_checks={'provisional_context':formal},reasoned_triples=formal['reasoned_triples'],provisional_output=ABOX,mapping_report=MAPPINGS,reasoning_input=INPUT,reasoned_output=REASONED,elapsed_seconds=time.perf_counter()-started)
            s4.write(report,result)
        except Exception:
            for p,old in previous.items():
                if old is None: p.unlink(missing_ok=True)
                else: s4.atomic(p,old)
            raise
        print('Stage 9 PASSED (HermiT; provisional ABox ready for Stage 10)',flush=True)
        return result
    except Exception as exc:
        if not args.preflight_only:
            s4.write(report,{**result,'version':VERSION,'status':'failed','formal_reasoning_pending':True,'provisional_written':False,'final_publication_written':False,'error':str(exc)})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--preflight-only',action='store_true'); p.add_argument('--robot-jar',type=Path); p.add_argument('--timeout',type=int,default=900); args=p.parse_args()
    run(args.root.resolve(),args)

if __name__=='__main__': main()

"""Production Stage 8: validate Stage 7 decisions, merge asserted TBox, and
publish only after HermiT succeeds. Source and imports are read-only.
Preflight does not write artifacts. Failed execution preserves prior publication
but invalidates the current report; downstream stages must require status=passed.
"""
from __future__ import annotations
import argparse, os, subprocess, time
from pathlib import Path
from rdflib import Graph, URIRef, BNode, RDF, RDFS, OWL
from rdflib.compare import isomorphic
import generate_candidate_axioms as s4
import filter_candidates_hybrid as s7

ROOT=Path(__file__).resolve().parents[1]
VERSION='ontology_merge_v2'
require=s4.require

def read(p): return s4.read(p)
def load(p,fmt='turtle'): return Graph().parse(p,format=fmt)
def classes(g): return {u for u in g.subjects(RDF.type,OWL.Class) if isinstance(u,URIRef)}
def named(g): return {(s,o) for s,o in g.subject_objects(RDFS.subClassOf) if isinstance(s,URIRef) and isinstance(o,URIRef)}
def ancestry(g,equivalence=False):
    edges=s4.named_edges(g,equivalence)
    return lambda u:{URIRef(x) for x in s4.ancestors(edges,str(u))}

def publication(root):
    p=root/'output/neomodule.ttl'
    require(p.resolve()==p and not p.is_symlink(),'Unsafe publication path')
    return p

def verify_stage7(root,reconstructed):
    """Compare every Stage 7 output with the in-memory deterministic replay."""
    graphs,docs,report=reconstructed
    saved=s7.read(root,'reports/hybrid_filter_report.json')
    s7.match(saved,report,'Stage 7 report differs from replay')
    require(saved['version']==s7.VERSION and saved['status']=='passed_pending_stage8_reasoning' and saved['formal_merge_reasoning_pending'] is True,'Stage 7 must pass')
    for name,g in graphs.items():
        require(isomorphic(g,s4.graph_read(s4.safe(root,'generated/'+name,'generated'))),'Stage 7 fragment changed: '+name)
    for name,doc in docs.items():
        s7.match(s7.read(root,'reports/'+name),doc,'Stage 7 report changed: '+name)
    return graphs,docs,report

def assemble(root,selection):
    """Construct exact asserted publication and separate offline reasoning input.
    selection must come from verify_stage7 in the production entry point.
    """
    graphs,docs,r7=selection; h=docs['hybrid_scores.json']
    m=s7.read(root,'generated/candidate_axiom_manifest.json'); inv=s7.read(root,'generated/ontology_inventory.json'); im=s7.read(root,'generated/input_manifest.json')
    require(m['version']==s4.VERSION and m['status']=='provisional' and m['input_signature']==r7['input_signature'] and m['namespace']==r7['namespace'],'Stage 4/7 provenance mismatch')
    require(inv['version']=='ontology_inventory_v2' and im['version']=='input_manifest_v1' and not inv['unresolved_imports'],'Invalid inventory or unresolved imports')
    require(im['module']['path']==inv['source_path']==m['source_path'] and im['module']['ontology_iri']==inv['ontology_iri'] and inv['reference_files']==m['reference_files'],'Source/reference provenance mismatch')
    src=s4.graph_read(s4.safe(root,inv['source_path'],'src')); refs=Graph(); refpaths=inv['reference_files']
    require(len(refpaths)==len(set(refpaths)) and set(inv['loaded_files'])==set(refpaths)|{inv['source_path']},'Inventory loaded file mismatch')
    for rel in refpaths: refs+=s4.graph_read(s4.safe(root,rel,'imports'))
    established=src+refs
    require(len(src)==im['module']['rdf_triples'] and (URIRef(inv['ontology_iri']),RDF.type,OWL.Ontology) in src,'Source ontology mismatch')
    require(set(inv['unresolved_imports'])==set() and {str(x) for x in established.objects(None,OWL.imports)}=={x['iri'] for x in inv['import_resolution']},'Import closure mismatch')
    require(all(q['file'] in inv['loaded_files'] for q in inv['import_resolution']),'Unresolved local import target')
    require(s4.declared(established,OWL.Class)=={q['iri'] for q in inv['classes']},'Established class inventory mismatch')
    targets=s4.index(m['tbox_candidates'],'candidate_id'); supports=s4.index(m['supporting_class_candidates'],'candidate_id'); restrictions=s4.index(m['restriction_candidates'],'candidate_id')
    ids=set(h['accepted_target_ids']); sid=set(h['eligible_supporting_axiom_ids'])
    require(ids<=targets.keys() and sid<=supports.keys()|restrictions.keys() and not supports.keys()&restrictions.keys(),'Unknown selected axiom ID')
    tr=[targets[x] for x in sorted(ids)]; sc=[supports[x] for x in sorted(sid&supports.keys())]; sr=[restrictions[x] for x in sorted(sid&restrictions.keys())]
    a=graphs['accepted_el.ttl']; s=graphs['eligible_supporting_tbox.ttl']
    require(isomorphic(a,s7.class_graph(tr)) and isomorphic(s,s7.support_graph(sc,sr)),'Selected fragments differ from manifest')
    require([len(tr),len(sc),len(sr),len(tr)+len(sc)+len(sr)]==[r7['hybrid_eligible_subclass_axioms'],r7['eligible_supporting_classes'],r7['eligible_supporting_restrictions'],r7['total_eligible_logical_tbox_axioms']],'Selected axiom counts mismatch')
    new=classes(a)|classes(s); selected={URIRef(q['subject']) for q in tr+sc}; old=classes(established)
    require(new==selected and not classes(a)&classes(s) and not new&old,'Class declaration mismatch')
    occupied={x for t in established for x in t if isinstance(x,URIRef)}
    require(not new&occupied,'Selected IRI already used in source/reference')
    available=old|new; roles=set(established.subjects(RDF.type,OWL.ObjectProperty))
    pairs={(URIRef(q['subject']),URIRef(q['object'])) for q in tr+sc}
    require(all(x in new and y in available for x,y in pairs),'Missing named superclass dependency')
    require(all(URIRef(q['subject']) in classes(a) and URIRef(q['property']) in roles and URIRef(q['filler']) in available for q in sr),'Missing supporting restriction dependency')
    additions=a+s
    require(not set(a)&set(s) and not set(additions)&set(established),'Unexpected selected triple overlap')
    require(not list(additions.objects(None,OWL.imports)) and not list(additions.subjects(RDF.type,OWL.Ontology)) and not list(additions.subjects(RDF.type,OWL.NamedIndividual)),'Non-TBox addition')
    # No training-only anchor or rejected proposal may leak into publication.
    anchor_pairs={(URIRef(q['subject']),URIRef(q['object'])) for q in m['anchor_candidates']}
    require(not named(additions)&anchor_pairs,'Training anchor leaked into selected graph')
    rejected={URIRef(q['subject']) for k,q in targets.items() if k not in ids}|{URIRef(q['subject']) for k,q in supports.items() if k not in sid}
    require(not rejected&{x for t in additions for x in t},'Withheld class leaked into selected graph')
    merged=Graph()
    for prefix,ns in src.namespaces(): merged.bind(prefix,ns)
    for g in (src,additions):
        for t in g: merged.add(t)
    require(set(merged)-set(src)==set(additions) and set(src)<=set(merged),'Source preservation or exact addition check failed')
    headers=set(src.subjects(RDF.type,OWL.Ontology))
    require(headers==set(merged.subjects(RDF.type,OWL.Ontology)) and {t for t in src if t[0] in headers}=={t for t in merged if t[0] in headers},'Ontology identity/header changed')
    require(set(src.triples((None,OWL.imports,None)))==set(merged.triples((None,OWL.imports,None))),'Source imports changed')
    require(classes(merged)==classes(src)|new,'Unexpected source class changes')
    require(set(src.subjects(RDF.type,OWL.NamedIndividual))==set(merged.subjects(RDF.type,OWL.NamedIndividual)),'Unexpected ABox declarations')
    full=s4.without_headers(established,m['namespace']+'audit/stage8')+additions
    require(not list(full.objects(None,OWL.imports)) and classes(full)==available,'Reasoning context incomplete')
    require(not rejected&{x for t in full for x in t},'Withheld classes in reasoning input')
    anc=ancestry(full)
    for x,y in pairs: require(y in anc(x),'Asserted superclass missing from merged context')
    # Every new class needs an established ancestor (rather than a cycle or orphan).
    for x in new: require(bool(anc(x)&old) and x not in anc(x),'New class lacks established ancestry or is cyclic: '+str(x))
    report={'version':VERSION,'status':'preflight_passed','input_signature':m['input_signature'],'namespace':m['namespace'],'source_path':inv['source_path'],'reference_files':refpaths,'ontology_iri':inv['ontology_iri'],'source_triples':len(src),'established_context_triples':len(established),'accepted_target_triples':len(a),'supporting_triples':len(s),'merged_triples':len(merged),'reasoning_context_triples':len(full),'source_named_classes':len(classes(src)),'merged_named_classes':len(classes(merged)),'new_domain_classes':len(tr),'new_supporting_classes':len(sc),'new_classes':len(new),'new_named_subclass_axioms':len(pairs),'new_existential_restrictions':len(sr),'new_logical_axioms':len(pairs)+len(sr),'accepted_target_ids':sorted(ids),'eligible_supporting_axiom_ids':sorted(sid),'withheld_class_iris':sorted(map(str,rejected)),'original_triples_preserved':True,'imports_preserved':True,'ontology_identity_preserved':True,'training_anchors_added':0,'abox_assertions_added':0,'new_api_calls':0,'model_training_runs':0,'stage7_replay_verified':True,'formal_reasoning_pending':True,'publication_written':False,'notes':['Only asserted source and selected Stage 7 fragments are published; reasoner output is for audit only.','Supporting axioms are separately reviewed, not hybrid-scored.','EL profile is diagnostic; the full OWL source is preserved.','Formal consistency and satisfiability are not proof of semantic correctness.']}
    return merged,full,pairs,new,report

def build(root):
    return assemble(root,verify_stage7(root,s7.build(root)))

def invoke(command,tail,log,timeout):
    argv=command+tail
    with log.open('w',encoding='utf-8') as f:
        if os.name=='nt' and Path(command[0]).suffix.lower() in ('.bat','.cmd'):
            return subprocess.run(subprocess.list2cmdline(argv),shell=True,stdout=f,stderr=subprocess.STDOUT,timeout=timeout,check=False).returncode
        return subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,timeout=timeout,check=False).returncode

def verify_reasoned(reasoned,full,pairs,new):
    checked=classes(full)-{OWL.Nothing}; require(checked<=classes(reasoned),'HermiT output missing checked class declarations')
    anc=ancestry(reasoned,True)
    require(OWL.Nothing not in anc(OWL.Thing),'Inconsistent reasoned ontology (owl:Thing subsumed by owl:Nothing)')
    unsat=sorted(map(str,(x for x in checked if OWL.Nothing in anc(x))))
    require(not unsat,'Unsatisfiable checked classes: '+str(unsat))
    require(all(y in anc(x) for x,y in pairs),'Reasoned output missing selected named superclass relationship')
    return {'status':'passed','reasoner':'HermiT','checked_classes':len(checked),'unsatisfiable_checked_classes':0,'new_unsatisfiable_classes':0,'selected_named_subclass_axioms_entailed':len(pairs),'reasoned_triples':len(reasoned)}

def merge_snapshot(root):
    """Exact bytes of the files directly consumed by the merge, not model files."""
    inv=s7.read(root,'generated/ontology_inventory.json')
    names=['generated/input_manifest.json','generated/ontology_inventory.json','generated/candidate_axiom_manifest.json','reports/hybrid_filter_report.json']
    names += ['generated/'+x for x in s7.GRAPH_FILES]+['reports/'+x for x in s7.REPORT_FILES]
    names += [inv['source_path']]+inv['reference_files']
    return {name:s4.safe(root,name,name.split('/')[0]).read_bytes() for name in names}

def run(root,args):
    started=time.perf_counter(); result={}; out=publication(root)
    report=root/'reports/merge_reason_report.json'; prior=out.is_file()
    if not args.preflight_only:
        report=s4.dest(root,'reports/merge_reason_report.json'); s4.write(report,{'version':VERSION,'status':'running','formal_reasoning_pending':True,'publication_written':False})
    try:
        require(args.timeout>0,'Timeout must be positive')
        snapshot=merge_snapshot(root)
        merged,full,pairs,new,result=build(root)
        require(snapshot==merge_snapshot(root),'Merge inputs changed during preflight')
        print('Stage 8 preflight PASSED (formal reasoning pending)',flush=True)
        for k in ('source_triples','accepted_target_triples','supporting_triples','merged_triples','reasoning_context_triples','new_classes','new_named_subclass_axioms','new_existential_restrictions','new_logical_axioms'): print(f'  {k}: {result[k]}',flush=True)
        if args.preflight_only: return result
        command=s4.robot_command(args)
        inp=s4.dest(root,'generated/neomodule_reasoning_input.owl'); reasoned_path=s4.dest(root,'generated/neomodule_reasoned.owl'); log=s4.dest(root,'reports/neomodule_hermit.log')
        s4.save(inp,full,'xml'); require(isomorphic(full,s4.graph_read(inp)),'Reasoning input serialization mismatch'); audited_bytes=inp.read_bytes()
        reasoned_path.unlink(missing_ok=True)
        print('  Running HermiT on the complete local ontology context',flush=True)
        code=invoke(command,['reason','--reasoner','hermit','--input',str(inp),'--output',str(reasoned_path),'--axiom-generators','SubClass EquivalentClass','--include-indirect','true','--remove-redundant-subclass-axioms','false','--equivalent-classes-allowed','all'],log,args.timeout)
        require(code==0 and reasoned_path.is_file(),f'HermiT failed (exit {code}); see {log}')
        formal=verify_reasoned(s4.graph_read(reasoned_path),full,pairs,new); formal['log']=log.relative_to(root).as_posix()
        result.update(hermit_status='passed',new_unsatisfiable_classes=0,reasoned_triples=formal['reasoned_triples'],formal_checks={'merged_context':formal})
        # Profile diagnostics must not delete inherited OWL constructs or block
        # a successful DL reasoner merely because the ontology is outside OWL EL.
        profile=s4.dest(root,'reports/neomodule_el_profile.txt'); profile_log=s4.dest(root,'reports/neomodule_el_profile.log'); profile.unlink(missing_ok=True)
        try:
            code=invoke(command,['validate-profile','--profile','EL','--input',str(inp),'--output',str(profile)],profile_log,args.timeout)
            result.update(el_profile_exit_code=code,el_profile_status='reported_pass' if code==0 and profile.is_file() else 'nonzero_inspect_profile_report' if profile.is_file() else 'diagnostic_unavailable',el_profile_report=profile.relative_to(root).as_posix() if profile.is_file() else None)
        except (OSError,subprocess.TimeoutExpired) as exc:
            result.update(el_profile_exit_code=None,el_profile_status='diagnostic_unavailable',el_profile_report=None,el_profile_error=str(exc))
        # Recheck inputs immediately before publication; do not publish if modified.
        require(snapshot==merge_snapshot(root),'Merge inputs changed during reasoning')
        require(audited_bytes==inp.read_bytes(),'Reasoning input changed during audit')
        out=publication(root); out.parent.mkdir(parents=True,exist_ok=True); previous=out.read_bytes() if out.is_file() else None
        s4.save(out,merged)
        result.update(status='passed',formal_reasoning_pending=False,publication_written=True,output=out.relative_to(root).as_posix(),reasoning_input=inp.relative_to(root).as_posix(),reasoned_output=reasoned_path.relative_to(root).as_posix(),elapsed_seconds=time.perf_counter()-started)
        try: s4.write(report,result)
        except Exception:
            if previous is None: out.unlink(missing_ok=True)
            else: s4.atomic(out,previous)
            raise
        print('Stage 8 PASSED (HermiT; asserted ontology published)',flush=True)
        print(f'  Output: {result["output"]}\n  EL profile: {result["el_profile_status"]}',flush=True)
        return result
    except Exception as exc:
        if not args.preflight_only:
            s4.write(report,{**result,'version':VERSION,'status':'failed','formal_reasoning_pending':True,'publication_written':False,'prior_publication_existed':prior,'error':str(exc),'note':'Any existing publication is not authorized for downstream use by this failed run.'})
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--preflight-only',action='store_true'); p.add_argument('--robot-jar',type=Path); p.add_argument('--timeout',type=int,default=900); args=p.parse_args()
    run(args.root.resolve(),args)

if __name__=='__main__': main()

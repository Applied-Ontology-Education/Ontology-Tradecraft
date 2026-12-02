"""Production Stage 5: independent reference benchmark and candidate training graph.
Requires the production Stage 4 script in the same scripts directory.
No API calls; all outputs under generated/ and reports/."""
from __future__ import annotations
import argparse, random, os, subprocess
from collections import Counter, defaultdict
from pathlib import Path
from rdflib import Graph, URIRef, BNode, RDF, RDFS, OWL
from rdflib.compare import isomorphic
import generate_candidate_axioms as s4
ROOT = Path(__file__).resolve().parents[1]
VERSION = 'training_dataset_v2'
DECL = {OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty,
        OWL.AnnotationProperty, RDF.Property, OWL.NamedIndividual, RDFS.Datatype}

def require(condition, message):
    if not condition:
        raise ValueError(message)


def closure(edges):
    adj = defaultdict(set)
    for a,b in edges:
        adj[a].add(b)
    result = set()
    for a in adj:
        seen, todo = set(), list(adj[a])
        while todo:
            b = todo.pop()
            if b not in seen:
                seen.add(b)
                todo.extend(adj.get(b, ()))
        result.update((a,b) for b in seen)
    return result

def named_edges(g, classes):
    return {(a,b) for a,b in g.subject_objects(RDFS.subClassOf)
            if a in classes and b in classes and a != b}

def existential_edges(g, classes):
    """Only asserted C subclassOf exists R.D, all named, no bottom/top."""
    roles=set(g.subjects(RDF.type,OWL.ObjectProperty))
    result=set()
    for a,b in g.subject_objects(RDFS.subClassOf):
        if a not in classes or not isinstance(b,BNode): continue
        if (b,RDF.type,OWL.Restriction) not in g: continue
        if set(g.predicates(b)) != {RDF.type,OWL.onProperty,OWL.someValuesFrom}: continue
        rs=list(g.objects(b,OWL.onProperty)); ds=list(g.objects(b,OWL.someValuesFrom))
        if len(rs)==len(ds)==1 and rs[0] in roles and ds[0] in classes and not {a,ds[0]} & {OWL.Thing,OWL.Nothing}:
            result.add((a,rs[0],ds[0]))
    return result

def connectivity(classes, edges, valid):
    adj=defaultdict(set)
    for a,b in edges: adj[a].add(b); adj[b].add(a)
    components={}; sizes=[]
    for a in sorted(classes):
        if a in components: continue
        todo=[a]; count=0
        while todo:
            b=todo.pop()
            if b in components: continue
            components[b]=len(sizes); count+=1; todo.extend(adj[b])
        sizes.append(count)
    return dict(components=len(sizes),largest_component=max(sizes,default=0),validation_cross_component=sum(components[a]!=components[b] for a,b in valid))


def partition(edges, seed):
    require(len(edges)>=5,'Insufficient established named subclass axioms for 80/20 benchmark')
    order=sorted(edges); random.Random(seed).shuffle(order)
    train=set(edges); valid=set(); degree=Counter(x for e in train for x in e)
    target=round(len(edges)*0.2)
    # Retain the experimental split policy and ordering, including fallback.
    for preserve in (True,False):
        for a,b in order:
            if len(valid)>=target: break
            if (a,b) not in train or (preserve and (degree[a]<=1 or degree[b]<=1)): continue
            train.remove((a,b))
            if (a,b) in closure(train): train.add((a,b)); continue
            valid.add((a,b)); degree[a]-=1; degree[b]-=1
    require(len(valid)==target and train|valid==edges and not train&valid and not valid&closure(train),'Unable to construct leakage-controlled 80/20 partition')
    return train,valid

def fragment(base, name, declarations, edges, restrictions):
    g=Graph(); g.bind('owl',OWL); g.bind('rdfs',RDFS)
    g.add((URIRef(base+'training/'+name),RDF.type,OWL.Ontology))
    for t in sorted(declarations): g.add(t)
    for a,b in sorted(edges): g.add((a,RDFS.subClassOf,b))
    for i,(a,r,d) in enumerate(sorted(restrictions)):
        b=BNode(f'gci2_{i}'); g.add((a,RDFS.subClassOf,b)); g.add((b,RDF.type,OWL.Restriction)); g.add((b,OWL.onProperty,r)); g.add((b,OWL.someValuesFrom,d))
    return g

def active_nodes(edges,restrictions):
    return {x for e in edges for x in e}|{x for a,r,d in restrictions for x in (a,d)}

def connected_to_reference(edges, restrictions, established):
    adj=defaultdict(set)
    for a,b in edges|{(a,d) for a,r,d in restrictions}: adj[a].add(b); adj[b].add(a)
    seen=set(established)&set(adj); todo=list(seen)
    while todo:
        for b in adj[todo.pop()]-seen: seen.add(b); todo.append(b)
    return seen

def prepare(root,seed):
    gen=root/'generated'; report4=s4.read(root/'reports/candidate_axioms_report.json'); manifest=s4.read(gen/'candidate_axiom_manifest.json')
    require(report4['version']==manifest['version']==s4.VERSION and report4['status']=='passed' and report4['formal_audit_pending'] is False and manifest['status']=='provisional','Stage 4 formal audit must pass before Stage 5')
    for key,n in [('training_context',0),('proposed_context',len(manifest['tbox_candidates']))]:
        check=report4['formal_checks'][key]; require(check['status']=='passed' and check['reasoner']=='HermiT' and check['unsatisfiable_checked_classes']==0 and check['target_axioms_entailed']==n,'Invalid Stage 4 formal audit: '+key)
    # Recompile in memory only, checking raw input snapshots and all Stage 3 dependencies.
    t,a,s,h,expected,summary,training,full,targets=s4.compile_inputs(root,manifest['namespace'])
    require(expected==manifest,'Candidate manifest differs from reconstructed Stage 4 inputs')
    for k,v in summary.items():
        if k not in {'status','formal_audit_pending'}: require(report4.get(k)==v,'Stage 4 report mismatch: '+k)
    for name,g in [('candidate_tbox.ttl',t),('candidate_abox.ttl',a),('supporting_tbox.ttl',s),('training_anchors.ttl',h)]:
        require(isomorphic(g,s4.graph_read(s4.safe(root,'generated/'+name,'generated'))),'Stage 4 RDF mismatch: '+name)
    inv=s4.read(gen/'ontology_inventory.json'); src=s4.graph_read(s4.safe(root,inv['source_path'],'src')); ref=Graph()
    for p in inv['reference_files']: ref+=s4.graph_read(s4.safe(root,p,'imports'))
    base=src+ref
    decl={(x,RDF.type,y) for x,y in base.subject_objects(RDF.type) if isinstance(x,URIRef) and y in DECL}
    classes={x for x,p,y in decl if y==OWL.Class}; edges=named_edges(base,classes); extra=existential_edges(base,classes)
    require(len(classes)==len(inv['classes']),'Reference class declaration count mismatch')
    train,valid=partition(edges,seed)
    # Full established reference is used for candidate scoring, not held-out evaluation.
    new_decl={(x,RDF.type,OWL.Class) for g in (t,s) for x in g.subjects(RDF.type,OWL.Class)}
    new_classes={x for x,p,y in new_decl}; require(not new_classes&classes,'Proposed class already established')
    cclasses=classes|new_classes
    allowed=s+h
    support_edges=named_edges(allowed,cclasses)
    roles={x for x,p,y in decl if y==OWL.ObjectProperty}
    support_extra={(URIRef(r['subject']),URIRef(r['property']),URIRef(r['filler'])) for r in manifest['restriction_candidates']}
    require(all(x in cclasses and d in cclasses and r in roles and not {x,d}&{OWL.Thing,OWL.Nothing} for x,r,d in support_extra),'Unsupported candidate GCI2')
    target_pairs={(URIRef(x),URIRef(y)) for x,y in targets}
    candidate_edges=edges|support_edges; candidate_extra=extra|support_extra
    require(not target_pairs&closure(candidate_edges),'Target subclass leakage in exact candidate graph')
    require(not target_pairs&candidate_edges,'Direct target leakage')
    active=active_nodes(train,set()); richactive=active_nodes(train,extra); candactive=active_nodes(candidate_edges,candidate_extra)
    connected=connected_to_reference(candidate_edges,candidate_extra,classes)
    coverage=[]
    for row in manifest['tbox_candidates']:
        x,y=URIRef(row['subject']),URIRef(row['object'])
        sx=x in candactive and x in connected; sy=y in candactive and y in connected
        coverage.append({'candidate_id':row['candidate_id'],'proposal_id':row['proposal_id'],'subject':str(x),'object':str(y),'subject_active':x in candactive,'object_active':y in candactive,'subject_connected_to_reference':x in connected,'object_connected_to_reference':y in connected,'status':'eligible_structural_pair' if sx and sy else 'insufficient_independent_training_evidence'})
    graphs={'train.ttl':fragment(manifest['namespace'],'reference_train',decl,train,extra),'valid.ttl':fragment(manifest['namespace'],'reference_valid',decl,valid,set()),'mowl_candidate_train.ttl':fragment(manifest['namespace'],'candidate_train',decl|new_decl,candidate_edges,candidate_extra)}
    for g in graphs.values():
        require(not set(g.subjects(RDF.type,OWL.NamedIndividual))&set(a.subjects(RDF.type,OWL.NamedIndividual)),'Candidate individual leakage')
        require(not set(g.triples((None,OWL.imports,None))),'Unexpected imports')
    require(existential_edges(graphs['mowl_candidate_train.ttl'],cclasses)==candidate_extra,'Candidate restriction compilation mismatch')
    require(named_edges(graphs['mowl_candidate_train.ttl'],cclasses)==candidate_edges,'Candidate subclass compilation mismatch')
    report={'version':VERSION,'status':'preflight_passed','formal_audit_pending':True,'input_signature':manifest['input_signature'],'namespace':manifest['namespace'],'source_path':inv['source_path'],'reference_files':inv['reference_files'],'scope':'reference','representation':'gci0_gci2','seed':seed,
        'source_named_subclass_axioms':len(named_edges(src,set(src.subjects(RDF.type,OWL.Class)))),'reference_named_subclass_axioms':len(named_edges(ref,set(ref.subjects(RDF.type,OWL.Class)))),'benchmark_named_subclass_axioms':len(edges),'training_axioms':len(train),'validation_axioms':len(valid),'training_fraction':len(train)/len(edges),'validation_fraction':len(valid)/len(edges),'class_declarations_each':len(classes),'property_declarations_each':sum(o in {OWL.ObjectProperty,OWL.DatatypeProperty,OWL.AnnotationProperty,RDF.Property} for x,p,o in decl),'training_triples':len(graphs['train.ttl']),'validation_triples':len(graphs['valid.ttl']),'gci2_training_axioms':len(extra),'gci2_training_pairs':[list(map(str,e)) for e in sorted(extra)],'direct_overlap':len(train&valid),'validation_reachable_from_training':len(valid&closure(train)),'training_active_classes':len(active),'validation_pairs_with_both_endpoints_active':sum(x in active and y in active for x,y in valid),'validation_pairs_with_declaration_only_endpoint':sum(x not in active or y not in active for x,y in valid),'rich_training_active_classes':len(richactive),'rich_validation_pairs_with_both_endpoints_active':sum(x in richactive and y in richactive for x,y in valid),'named_connectivity':connectivity(classes,train,valid),'rich_connectivity':connectivity(classes,train|{(a,d) for a,r,d in extra},valid),'validation_pairs':[{'sub':str(x),'super':str(y),'both_endpoints_active':x in active and y in active,'both_endpoints_rich_active':x in richactive and y in richactive} for x,y in sorted(valid)],
        'candidate_training':{'reference_mode':'full_established_reference','class_declarations':len(cclasses),'named_subclass_axioms':len(candidate_edges),'gci2_axioms':len(candidate_extra),'logical_axioms':len(candidate_edges)+len(candidate_extra),'triples':len(graphs['mowl_candidate_train.ttl']),'supporting_named_subclass_axioms':len(manifest['supporting_class_candidates']),'independent_anchors':len(manifest['anchor_candidates']),'supporting_gci2_axioms':len(support_extra),'target_direct_overlap':len(target_pairs&candidate_edges),'target_reachable':len(target_pairs&closure(candidate_edges)),'eligible_pairs':sum(r['status']=='eligible_structural_pair' for r in coverage),'ineligible_pairs':sum(r['status']!='eligible_structural_pair' for r in coverage)},'candidate_eligibility':coverage,'abox_scoring_status':'unsupported_by_class_subsumption_model','new_api_calls':0,'artifacts':{k:'generated/'+k for k in graphs},'notes':['Reference split contains only established named subclass axioms and training-only simple named existential RHS restrictions. No equivalences, role axioms, domain/range, or ABox assertions are included. Declarations alone are not training evidence.','Full-reference candidate model restores reference validation edges; its scores are not independent benchmark results. Any transferred calibration requires explicit reporting.','Structural eligibility requires both endpoints to participate in training and be connected to established vocabulary; it does not establish embedding quality.','Stage 4 reconstructed in memory; no upstream files rewritten. HermiT audits exact training fragments, not the full original ontology.']}
    return graphs,report,valid,target_pairs,classes,cclasses

def audit(root,args,cmd,name,checked,targets):
    inp=s4.dest(root,'generated/'+name+'.owl'); out=s4.dest(root,'generated/'+name+'_reasoned.owl'); log=s4.dest(root,'reports/'+name+'_hermit.log'); out.unlink(missing_ok=True)
    argv=cmd+['reason','--reasoner','hermit','--input',str(inp),'--output',str(out),'--axiom-generators','SubClass EquivalentClass','--include-indirect','true','--remove-redundant-subclass-axioms','false','--equivalent-classes-allowed','all']
    print('  HermiT audit: '+name,flush=True)
    with log.open('w',encoding='utf-8') as f:
        if os.name=='nt' and Path(cmd[0]).suffix.lower() in ('.bat','.cmd'): run=subprocess.run(subprocess.list2cmdline(argv),shell=True,stdout=f,stderr=subprocess.STDOUT,timeout=args.timeout)
        else: run=subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,timeout=args.timeout)
    require(run.returncode==0 and out.is_file(),f'HermiT failed: {log}')
    g=s4.graph_read(out); checked={str(x) for x in checked}; require(checked<=s4.declared(g,OWL.Class),'Reasoner output missing class declarations')
    adj=s4.named_edges(g,True); unsat=[x for x in checked if x==str(OWL.Nothing) or str(OWL.Nothing) in s4.ancestors(adj,x)]
    leaked=[(str(x),str(y)) for x,y in targets if str(y) in s4.ancestors(adj,str(x))]
    require(not unsat and not leaked,f'Formal audit failed: unsatisfiable={unsat}; leaked={leaked}')
    return {'status':'passed','reasoner':'HermiT','checked_classes':len(checked),'unsatisfiable_checked_classes':0,'forbidden_axioms_entailed':0,'reasoned_triples':len(g),'log':log.relative_to(root).as_posix()}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--seed',type=int,default=42); p.add_argument('--preflight-only',action='store_true'); p.add_argument('--robot-jar',type=Path); p.add_argument('--timeout',type=int,default=900); args=p.parse_args(); root=args.root.resolve()
    path=s4.dest(root,'reports/train_valid_report.json'); report={'version':VERSION,'status':'running','formal_audit_pending':True}; s4.write(path,report)
    try:
        require(args.timeout>0,'Invalid timeout')
        graphs,report,valid,targets,classes,cclasses=prepare(root,args.seed)
        for name,g in graphs.items():
            s4.save(s4.dest(root,'generated/'+name),g)
            # Stage 6 must consume the same RDF graph in OWLAPI-friendly RDF/XML.
            owl=name.replace('.ttl','.owl'); dest=s4.dest(root,'generated/'+owl); s4.save(dest,g,'xml'); require(isomorphic(g,s4.graph_read(dest)),'OWL serialization graph mismatch: '+owl)
            report['artifacts'][owl]='generated/'+owl
        report['formal_checks']={}; s4.write(path,report)
        print('Stage 5 preflight PASSED (formal audit pending)',flush=True)
        for k in ('benchmark_named_subclass_axioms','training_axioms','validation_axioms','gci2_training_axioms','training_triples','validation_triples','candidate_training','new_api_calls'): print(f'  {k}: {report[k]}',flush=True)
        if args.preflight_only: return
        cmd=s4.robot_command(args)
        for name,checked,forbidden in [('train',classes,valid),('mowl_candidate_train',cclasses,targets)]:
            report['formal_checks'][name]=audit(root,args,cmd,name,checked,forbidden); s4.write(path,report)
        report.update(status='passed',formal_audit_pending=False); s4.write(path,report)
        print('Stage 5 PASSED: exact training graphs audited; no API calls',flush=True)
    except Exception as e:
        s4.write(path,{**report,'status':'failed','formal_audit_pending':True,'error':str(e)}); raise

if __name__=='__main__': main()

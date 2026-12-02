"""Production Stage 7: replay calibrated scores and filter provisional OWL candidates.
No network, JVM, training, source edits, or individual acceptance. Requires
production Stages 4–6 and their generated artifacts/checkpoints. Stage 8 must
reason over the selected TBox; Stage 9/10 must resolve affected ABox mappings.
"""
from __future__ import annotations
import argparse, csv, math
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from rdflib import Graph, BNode, URIRef, Literal, RDF, RDFS, OWL, SKOS
from rdflib.compare import isomorphic
import generate_candidate_axioms as s4
import train_mowl as s6

ROOT=Path(__file__).resolve().parents[1]
VERSION='hybrid_filter_v2'
POLICY='reference_calibrated_three_parameter_v2'
require=s4.require
KEYS=('x','y','z','threshold')
GRAPH_FILES=('accepted_el.ttl','rejected_el.ttl','original_hybrid_accepted_el.ttl','eligible_supporting_tbox.ttl','withheld_supporting_tbox.ttl')
REPORT_FILES=('hybrid_scores.json','hybrid_comparison.json','abox_class_availability.json')

def same(a,b):
    if type(a) in (float,int) and type(b) in (float,int):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
    if isinstance(a,dict) and isinstance(b,dict): return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return type(a)==type(b) and a==b

def match(a,b,msg): require(same(a,b),msg)

def read(root,rel): return s6.read(root,rel)

def sweep_check(path,cal):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    expected={(i/10,j/10,(10-i-j)/10,k/20) for i in range(11) for j in range(11-i) for k in range(8,18)}
    fields=set(KEYS)|{'auc','sensitivity','specificity','balanced_accuracy','tp','fp','tn','fn'}
    require(len(rows)==cal['configurations']==len(expected) and {tuple(r[k] for k in KEYS) for r in rows}==expected,'Calibration sweep incomplete/duplicated')
    n=cal['sample_groups_per_split']; require(type(n)==int and n>=5,'Invalid calibration size')
    for r in rows:
        require(set(r)==fields and all(math.isfinite(v) for v in r.values()),'Invalid sweep fields')
        require(all(0<=r[k]<=1 for k in ('auc','sensitivity','specificity','balanced_accuracy')),'Invalid sweep metric')
        require(all(r[k]>=0 and r[k].is_integer() for k in ('tp','fp','tn','fn')) and r['tp']+r['fn']==r['tn']+r['fp']==n,'Invalid sweep confusion matrix')
        match([r['sensitivity'],r['specificity'],r['balanced_accuracy']],[r['tp']/n,r['tn']/n,(r['tp']+r['tn'])/(2*n)],'Sweep metric/count mismatch')
    eligible=[r for r in rows if min(r['x'],r['y'],r['z'])>=.1 and r['specificity']>=.8]
    require(eligible,'No eligible calibration configuration')
    best=max(eligible,key=lambda r:(r['balanced_accuracy'],r['auc'],r['specificity'],r['z'],-r['y'],r['threshold']))
    match(best,cal['selected'],'Selected parameters differ from sweep')
    return rows,{k:best[k] for k in KEYS}

def verify_reports(root,m,r5):
    r=read(root,'reports/stage6_report.json'); ref=read(root,'reports/mowl_metrics.json'); c=read(root,'reports/mowl_candidate_metrics.json'); cal=read(root,'reports/hybrid_calibration_report.json')
    require(all(x['version']==s6.VERSION for x in (r,ref,c,cal)),'Stage 6 version mismatch')
    require(r['status']=='passed_pending_stage7' and ref['status']=='passed' and c['status']=='scored_provisional' and cal['status']=='calibrated_reference_only' and r['stage5_audits_verified'] is True,'Completed Stage 6 required')
    require(all(x['input_signature']==m['input_signature'] for x in (r,c,cal)) and r['namespace']==m['namespace'] and cal['model']==m['model'],'Stage 6 provenance mismatch')
    require(r['model']==ref['model']=='ELEmbeddings' and ref['representation']=='gci0_gci2' and c['reference_mode']=='full_established_reference' and c['independent_validation_count']==0,'Unexpected model contract')
    match(r['reference_model'],ref['training'],'Reference model metadata mismatch'); match(r['candidate_model'],c['training'],'Candidate model metadata mismatch')
    match([ref['training_axioms'],ref['gci2_training_axioms'],ref['validation_axioms'],c['restored_reference_axioms']],[r5['training_axioms'],r5['gci2_training_axioms'],r5['validation_axioms'],r5['validation_axioms']],'Stage 5/6 counts mismatch')
    require(c['abox_status']=='not_scored' and c['abox_candidate_count']==len(m['abox_candidates']) and r['abox_scoring_status']=='unsupported_by_class_subsumption_model','Unexpected ABox scoring')
    sweep,params=sweep_check(s4.safe(root,'reports/hybrid_calibration_sweep.csv','reports'),cal)
    for q in (r,c): match(q['selected_parameters'],params,'Selected parameter mismatch')
    scale=cal['scale']; require(type(scale) in (int,float) and math.isfinite(scale) and scale>0,'Invalid scale')
    match([r['geometry_scale'],c['geometry_scale']],[scale,scale],'Geometry scale mismatch')
    match(r['baseline_parameters'],s6.BASELINE,'Frozen baseline mismatch'); match(r['original_parameters'],s6.ORIGINAL,'Original baseline mismatch')
    match(cal['comparison']['selected']['weights_threshold'],[params[k] for k in KEYS],'Evaluation parameter mismatch')
    match(cal['comparison']['selected']['calibration'],{k:v for k,v in cal['selected'].items() if k not in KEYS},'Calibration metrics mismatch')
    ev=cal['comparison']['selected']['evaluation']; match(r['evaluation_metrics'],ev,'Evaluation report mismatch')
    warning=ev['balanced_accuracy']<=.5 or ev['specificity']<.8
    require(r['evaluation_quality_warning'] is warning,'Evaluation quality flag mismatch')
    require(not warning,'Stage 6 evaluation quality warning: stop rather than publish weakly calibrated candidates')
    elig=s4.index(r5['candidate_eligibility'],'candidate_id'); targets=s4.index(m['tbox_candidates'],'candidate_id'); scores=s4.index(c['candidate_scores'],'candidate_id')
    require(elig.keys()==targets.keys()==scores.keys(),'Candidate ID mismatch')
    for cid,q in targets.items():
        e,s=elig[cid],scores[cid]; require((q['subject'],q['object'])==(e['subject'],e['object'])==(s['sub'],s['super']) and q['label']==s['label'] and s['status']==e['status'],'Candidate pair/eligibility mismatch: '+cid)
        l=q['llm_plausibility']; match(s['stage3_llm_plausibility'],l,'LLM plausibility mismatch: '+cid)
        if e['status']=='eligible_structural_pair':
            M,d=s['cosine'],s['containment_gap']; require(type(M) in (float,int) and -1<=M<=1 and type(d) in (float,int) and math.isfinite(d),'Invalid candidate score: '+cid)
            G=s6.geometry(d,scale); H=params['x']*M+params['y']*l+params['z']*G
            match([s['G'],s['H'],s['original_H'],s['frozen_experimental_H']],[G,H,.7*M+.3*l,.1*M+.4*l+.5*G],'Candidate score mismatch: '+cid)
        else:
            require(e['status']=='insufficient_independent_training_evidence' and all(s[k] is None for k in ('cosine','containment_gap','G','H','original_H','frozen_experimental_H')),'Unsupported candidate has score: '+cid)
    n=sum(e['status']=='eligible_structural_pair' for e in elig.values()); match([r['eligible_pairs'],r['ineligible_pairs']],[n,len(elig)-n],'Stage 6 eligibility counts mismatch')
    return r,ref,c,cal,sweep,params,scale

def replay(root,m,r5,paths,st,comparisons,inv,verified):
    r,ref,c,cal,sweep,params,scale=verified
    args=SimpleNamespace(epochs=r['epochs'],embed_dim=r['embed_dim'],seed=r['seed'])
    require(r['learning_rate']==.001 and r['batch_size']==256 and r['device']=='cpu','Unexpected training settings')
    def model(name,stem,meta):
        rel=f'generated/stage6_checkpoints/{name}_model.json'; weights=f'generated/{name}.pt'
        require(meta['status'] in ('trained','reused') and meta['checkpoint']==rel and meta['weights']==weights and s4.safe(root,weights,'generated').is_file(),'Missing model checkpoint/weights: '+name)
        saved=read(root,rel); match(saved['spec'],s6.training_spec(paths[stem],st[stem],args),'Model checkpoint spec mismatch: '+name)
        match(saved['training_seconds'],meta['training_seconds'],'Model training duration mismatch: '+name)
        v,rad=s6.validate_vectors(saved['embeddings'],set(saved['spec']['active_classes']),args.embed_dim)
        return s6.scorer(v,rad)
    rs=model('mowl_reference','train',r['reference_model']); cs=None
    if r['eligible_pairs']: cs=model('mowl_candidates','mowl_candidate_train',r['candidate_model'])
    else: require(r['candidate_model']=={'status':'skipped_no_eligible_pairs'},'Unexpected candidate model')
    a,b=s6.pairs(st['train']),s6.pairs(st['valid']); active=set(map(str,st['train']['active']))
    train=[rs(x,y) for x,y in sorted(a)]; valid=[rs(x,y) for x,y in sorted(b) if x in active and y in active]; neg=[rs(x,z) for x,y,z in comparisons]
    for k,rows in [('training',train),('validation',valid),('corrupted',neg)]:
        match(ref[k+'_scores'],rows,'Reference score replay mismatch: '+k); match(ref['diagnostics'][k],s6.diag(rows),'Reference diagnostics mismatch: '+k)
    tau,grid=s6.cosine_grid(valid); match(ref['threshold_grid'],grid,'Cosine grid mismatch'); match(ref['selected_threshold'],tau,'Cosine threshold mismatch')
    match(ref['mean_cos'],s6.diag(valid)['mean_cos'],'Mean cosine mismatch'); match(ref['corrupted_auc'],s6.auc([x['cosine'] for x in valid],[x['cosine'] for x in neg]),'Reference AUC mismatch')
    prepared=read(root,'generated/stage6_calibration_prepared.json'); require(prepared['batches'],'No calibration batches')
    batchsize=len(prepared['batches'][0]['items']); require(1<=batchsize<=24,'Invalid rating batch size')
    rows,batches,s,calgroups,evgroups=s6.prepare_ratings(inv,rs,comparisons,r5['seed'],cal['sample_groups_per_split'],batchsize)
    match(s,scale,'Scale replay mismatch'); match(prepared,{'model':m['model'],'system':s6.SYSTEM,'schema':s6.SCHEMA,'batches':batches,'scale':s,'calibration_subclasses':calgroups,'evaluation_subclasses':evgroups},'Calibration request replay mismatch')
    match(read(root,'generated/stage6_calibration_benchmark.json'),rows,'Calibration benchmark replay mismatch')
    require(len(batches)==r['planned_calibration_requests']==r['completed_calibration_batches']==len(cal['batch_usage']),'Calibration batch count mismatch')
    match([len(calgroups),len(evgroups)],[cal['calibration_groups'],cal['evaluation_groups']],'Calibration group count mismatch')
    ratings={}
    for i,batch in enumerate(batches,1):
        saved=read(root,f'generated/stage6_checkpoints/calibration_{i:02d}.json')
        match(saved['request'],{'model':m['model'],'system':s6.SYSTEM,'schema':s6.SCHEMA,'context':batch},'Calibration checkpoint request mismatch')
        values=s6.validate_ratings(saved['response'],batch); require(not ratings.keys()&values.keys(),'Duplicate rating ID'); ratings.update(values)
        u=cal['batch_usage'][i-1]; require(u['batch']==i and u['status'] in ('reused','completed'),'Invalid batch metadata'); match(u['usage'],saved['usage'],'Calibration usage mismatch'); match(u['elapsed_seconds'],saved['elapsed_seconds'],'Calibration elapsed mismatch')
    for q in rows: q['L']=ratings[q['id']]
    match(read(root,'generated/stage6_calibration_ratings.json'),rows,'Calibration ratings replay mismatch')
    again,best,comparison=s6.evaluate(rows); match(sweep,again,'Calibration sweep replay mismatch'); match(best,cal['selected'],'Calibration selection replay mismatch'); match(comparison,cal['comparison'],'Evaluation replay mismatch')
    match(c['candidate_scores'],s6.candidate_rows(m,r5['candidate_eligibility'],cs,s,params),'Candidate checkpoint score replay mismatch')
    if cs:
        match(c['diagnostics'],{'established_training':s6.diag([cs(x,y) for x,y in sorted(a|b)]),'restored_training':s6.diag([cs(x,y) for x,y in sorted(b)])},'Candidate training diagnostics mismatch')
    return len(rows)

def class_graph(rows):
    g=Graph(); g.bind('skos',SKOS)
    for q in rows:
        s,o=URIRef(q['subject']),URIRef(q['object'])
        for t in [(s,RDF.type,OWL.Class),(s,RDFS.subClassOf,o),(s,RDFS.label,Literal(q['label'],lang='en')),(s,SKOS.definition,Literal(q['definition'],lang='en'))]: g.add(t)
        for a in q['alternative_labels']: g.add((s,SKOS.altLabel,Literal(a,lang='en')))
    return g

def support_graph(classes,restrictions):
    g=class_graph(classes)
    for q in restrictions:
        b=BNode(); g.add((URIRef(q['subject']),RDFS.subClassOf,b)); g.add((b,RDF.type,OWL.Restriction)); g.add((b,OWL.onProperty,URIRef(q['property']))); g.add((b,OWL.someValuesFrom,URIRef(q['filler'])))
    return g

def closure_accept(targets,passing,established):
    placed=set(established); accepted=set()
    while True:
        add={i for i in passing-accepted if targets[i]['object'] in placed}
        if not add: return accepted
        accepted|=add; placed.update(targets[i]['subject'] for i in add)

def select(m,established,c,params,scale):
    targets=s4.index(m['tbox_candidates'],'candidate_id'); byiri=s4.index(m['tbox_candidates'],'subject'); scores=s4.index(c['candidate_scores'],'candidate_id')
    rows=[]; passing=set(); oldpassing=set()
    for cid,q in sorted(targets.items()):
        s=scores[cid]; eligible=s['status']=='eligible_structural_pair'; h=None; old=None; G=None
        if eligible:
            G=s6.geometry(s['containment_gap'],scale); h=params['x']*s['cosine']+params['y']*q['llm_plausibility']+params['z']*G; old=.7*s['cosine']+.3*q['llm_plausibility']
            if h>=params['threshold']: passing.add(cid)
            if old>=s6.ORIGINAL['threshold']: oldpassing.add(cid)
        rows.append({**q,'structural_status':s['status'],'M':s['cosine'],'L':q['llm_plausibility'],'containment_gap':s['containment_gap'],'G':G,'H':h,'score_pass':cid in passing,'original_H':old,'original_score_pass':cid in oldpassing})
    accepted=closure_accept(targets,passing,established); original=closure_accept(targets,oldpassing,established)
    placed=established|{targets[i]['subject'] for i in accepted}
    for row in rows:
        i=row['candidate_id']; row['dependency_pass']=i in accepted; row['original_dependency_pass']=i in original
        row['decision']='hybrid_eligible_pending_reasoning' if i in accepted else ('insufficient_independent_training_evidence' if row['H'] is None else 'blocked_superclass_dependency' if i in passing else 'below_threshold')
    sup=s4.index(m['supporting_class_candidates'],'subject'); restrictions=m['restriction_candidates']; good=[]; needed=set(); support_decisions=[]
    for q in restrictions:
        f=q['filler']; chain=set()
        while f in sup:
            require(f not in chain,'Supporting superclass cycle'); chain.add(f); f=sup[f]['object']
        if q['subject'] in placed and f in established:
            good.append(q); needed|=chain; decision='eligible_pending_reasoning'
        else: decision='withheld_subject_or_filler_dependency'
        support_decisions.append({**q,'decision':decision})
    classes=[q for q in sup.values() if q['subject'] in needed]
    support_decisions += [{**q,'decision':'eligible_pending_reasoning' if q['subject'] in needed else 'withheld_unused_support'} for q in sup.values()]
    good_ids={q['candidate_id'] for q in classes+good}
    # ABox availability is NOT semantic acceptance. Ancestor suggestions are only review options.
    available=[]; blocked=[]; record_rows=[]; grouped=defaultdict(list)
    for q in m['abox_candidates']: grouped[q['record_id']].append(q)
    for record in m['records']:
        rid=record['record_id']; options=[]
        for q in grouped[rid]:
            if q['object'] in placed:
                available.append(q['candidate_id']); options.append({**q,'availability':'class_available','fallback_review_options':[]}); continue
            blocked.append(q['candidate_id']); path=[q['object']]; p=q['object']; seen=set()
            while p in byiri and p not in placed:
                require(p not in seen,'Candidate hierarchy cycle'); seen.add(p); p=byiri[p]['object']; path.append(p)
            fall=[{'class_iri':p,'provisional_ancestry_path':path,'status':'review_only_not_asserted'}] if p in placed else []
            options.append({**q,'availability':'blocked_class_not_selected','fallback_review_options':fall})
        n=sum(o['availability']=='class_available' for o in options)
        status='no_proposed_mapping' if not options else 'fallback_review_required' if n==0 else 'partially_blocked_review_required' if n<len(options) else 'multiple_available_review_required' if n>1 else 'available_pending_semantic_validation'
        record_rows.append({'record_id':rid,'individual_iri':record['individual_iri'],'name':record['name'],'source_type':record['source_type'],'status':status,'available_count':n,'original_candidates':options})
    graphs={'accepted_el.ttl':class_graph([targets[i] for i in sorted(accepted)]),'rejected_el.ttl':class_graph([q for i,q in targets.items() if i not in accepted]),'original_hybrid_accepted_el.ttl':class_graph([targets[i] for i in sorted(original)]),'eligible_supporting_tbox.ttl':support_graph(classes,good),'withheld_supporting_tbox.ttl':support_graph([q for q in sup.values() if q['candidate_id'] not in good_ids],[q for q in restrictions if q['candidate_id'] not in good_ids])}
    return graphs,rows,accepted,original,support_decisions,good_ids,classes,good,available,blocked,record_rows

def build(root):
    r5,m,inv,graphs5,paths,st,comparisons=s6.prepare(root)
    verified=verify_reports(root,m,r5); r,ref,c,cal,sweep,params,scale=verified
    benchmark_count=replay(root,m,r5,paths,st,comparisons,inv,verified)
    established={str(x) for x in st['train']['classes']}
    graphs,rows,accepted,original,support_decisions,good_ids,classes,good,available,blocked,record_rows=select(m,established,c,params,scale)
    require(isomorphic(graphs['accepted_el.ttl']+graphs['rejected_el.ttl'],s4.graph_read(root/'generated/candidate_tbox.ttl')),'Domain fragment partition mismatch')
    require(isomorphic(graphs['eligible_supporting_tbox.ttl']+graphs['withheld_supporting_tbox.ttl'],s4.graph_read(root/'generated/supporting_tbox.ttl')),'Support fragment partition mismatch')
    statuses=Counter(q['status'] for q in record_rows); decisions=Counter(q['decision'] for q in rows)
    report={'version':VERSION,'status':'passed_pending_stage8_reasoning','policy':POLICY,'input_signature':m['input_signature'],'namespace':m['namespace'],'candidate_model':'full_established_reference','weights':{k:params[k] for k in ('x','y','z')},'threshold':params['threshold'],'scale':scale,'original_weights':[.7,.3,0],'original_threshold':.6,'candidate_count':len(rows),'numerical_passes':sum(q['score_pass'] for q in rows),'hybrid_eligible_subclass_axioms':len(accepted),'rejected_or_blocked':len(rows)-len(accepted),'decision_counts':dict(sorted(decisions.items())),'original_numerical_passes':sum(q['original_score_pass'] for q in rows),'original_dependency_passes':len(original),'eligible_supporting_classes':len(classes),'eligible_supporting_restrictions':len(good),'eligible_supporting_logical_axioms':len(good_ids),'withheld_supporting_logical_axioms':len(support_decisions)-len(good_ids),'total_eligible_logical_tbox_axioms':len(accepted)+len(good_ids),'supporting_policy':'separate Stage 3 semantic review and Stage 4 formal audit; dependent support only; not hybrid-scored','abox_candidate_count':len(available)+len(blocked),'abox_class_available':len(available),'abox_class_blocked':len(blocked),'abox_accepted':0,'record_count':len(record_rows),'record_status_counts':dict(sorted(statuses.items())),'records_without_available_class':sum(q['available_count']==0 for q in record_rows),'records_with_blocked_candidates':sum(any(o['availability']=='blocked_class_not_selected' for o in q['original_candidates']) for q in record_rows),'new_api_calls':0,'model_training_runs':0,'calibration_configurations_verified':len(sweep),'benchmark_relationships_replayed':benchmark_count,'formal_merge_reasoning_pending':True,'reference_evaluation':r['evaluation_metrics'],'fragment_triples':{k:len(v) for k,v in graphs.items()},'notes':['Scores and calibration replayed from saved centers/radii and LLM checkpoints; no retraining or external verification.','Calibration transfer to full-reference model and evidence-rich candidate ratings remains experimental.','No individual classification accepted; fallback options are derived from provisional hierarchy and require explicit evidence review.','No training anchors or reasoned graphs published.','Stage 8 must reason over exact selected fragments.']}
    details={'version':VERSION,'policy':POLICY,'input_signature':m['input_signature'],'weights':report['weights'],'threshold':params['threshold'],'scale':scale,'scores':rows,'accepted_target_ids':sorted(accepted),'original_accepted_target_ids':sorted(original),'eligible_supporting_axiom_ids':sorted(good_ids),'supporting_decisions':support_decisions,'abox_available_ids':sorted(available),'abox_blocked_ids':sorted(blocked)}
    comp={'version':VERSION,'policy':POLICY,'input_signature':m['input_signature'],'selected_model':'full_established_reference','selected_parameters':params,'original_parameters':s6.ORIGINAL,'reference_comparison':cal['comparison'],'selected_numerical_passes':report['numerical_passes'],'selected_dependency_passes':len(accepted),'original_numerical_passes':report['original_numerical_passes'],'original_dependency_passes':len(original)}
    abox={'version':VERSION,'input_signature':m['input_signature'],'status':'availability_only_pending_semantic_review','records':record_rows,'available_candidate_ids':sorted(available),'blocked_candidate_ids':sorted(blocked),'record_status_counts':report['record_status_counts'],'note':'No RDF assertions or fallback classifications accepted at this stage.'}
    return graphs,{'hybrid_scores.json':details,'hybrid_comparison.json':comp,'abox_class_availability.json':abox},report

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--preflight-only',action='store_true'); args=p.parse_args(); root=args.root.resolve()
    output='reports/hybrid_filter_report.json'
    if not args.preflight_only: s6.save(root,output,{'version':VERSION,'status':'running','policy':POLICY})
    try:
        graphs,docs,report=build(root)
        if not args.preflight_only:
            for k,g in graphs.items(): s4.save(s4.dest(root,'generated/'+k),g)
            for k,v in docs.items(): s6.save(root,'reports/'+k,v)
            s6.save(root,output,report)
        print('Stage 7 '+('preflight PASSED (no files written)' if args.preflight_only else 'PASSED (hybrid eligibility; Stage 8 reasoning pending)'),flush=True)
        for row in docs['hybrid_scores.json']['scores']:
            print(f"  {row['label']}: H={row['H'] if row['H'] is not None else 'unscored'}; {row['decision']}")
        for k in ('hybrid_eligible_subclass_axioms','eligible_supporting_logical_axioms','total_eligible_logical_tbox_axioms','abox_class_available','abox_class_blocked','records_without_available_class','abox_accepted','new_api_calls','model_training_runs'): print(f'  {k}: {report[k]}')
    except Exception as exc:
        if not args.preflight_only: s6.save(root,output,{'version':VERSION,'status':'failed','policy':POLICY,'error':str(exc),'note':'Any prior fragments are not authorized for downstream use.'})
        raise

if __name__=='__main__': main()

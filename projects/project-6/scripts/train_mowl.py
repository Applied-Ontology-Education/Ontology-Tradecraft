"""Production Stage 6: audited reference/candidate ELEmbeddings and hybrid calibration.
Requires production Stages 3, 4 and 5 scripts. No ontology changes or candidate acceptance.
All outputs/checkpoints are under generated/ and reports/."""
from __future__ import annotations
import argparse, csv, inspect, json, math, os, random, statistics, time, sys
from collections import defaultdict
from pathlib import Path
from importlib import metadata
from rdflib import RDF, OWL
from rdflib.compare import isomorphic
import split_train_valid as s5
import generate_candidate_axioms as s4

ROOT=Path(__file__).resolve().parents[1]
VERSION='mowl_hybrid_v2'
require=s4.require
SYSTEM=('Rate the semantic plausibility of each proposed universal subclass axiom A SubClassOf B using only the supplied labels and definitions, respecting BFO/CCO categories. Every instance of A must be an instance of B. Similarity, overlap or typical association is insufficient. Score 0 to 1: 0 incompatible, 0.25 weak, 0.5 uncertain, 0.75 strong, 1 clearly justified. Missing information warrants uncertainty. Do not use tools. Return each ID once with its score; do not infer labels from item order.')
SCHEMA={'type':'object','properties':{'ratings':{'type':'array','items':{'type':'object','properties':{'id':{'type':'string'},'score':{'type':'number'}},'required':['id','score'],'additionalProperties':False}}},'required':['ratings'],'additionalProperties':False}
BASELINE={'x':.1,'y':.4,'z':.5,'threshold':.45}
ORIGINAL={'x':.7,'y':.3,'z':0.,'threshold':.6}

def save(root,rel,obj):
    # Fail on NaN or Infinity rather than emitting nonstandard JSON.
    p=s4.dest(root,rel); s4.atomic(p,(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')); return p

def read(root,rel): return s4.read(s4.safe(root,rel,rel.split('/')[0]))

def structure(g):
    classes=set(g.subjects(RDF.type,OWL.Class)); named=s5.named_edges(g,classes); rel=s5.existential_edges(g,classes)
    return {'classes':classes,'named':named,'rel':rel,'active':s5.active_nodes(named,rel)}

def pairs(st): return {(str(a),str(b)) for a,b in st['named']}

def prepare(root):
    r=read(root,'reports/train_valid_report.json')
    require(r['version']==s5.VERSION and r['status']=='passed' and r['formal_audit_pending'] is False,'Stage 5 formal audit must pass')
    expected,summary,valid,targets,classes,cclasses=s5.prepare(root,r['seed'])
    for k,v in summary.items():
        if k not in {'status','formal_audit_pending','artifacts'}: require(r.get(k)==v,'Stage 5 report mismatch: '+k)
    for name,count in [('train',len(classes)),('mowl_candidate_train',len(cclasses))]:
        q=r['formal_checks'][name]
        require(q['status']=='passed' and q['reasoner']=='HermiT' and q['checked_classes']==count and q['unsatisfiable_checked_classes']==0 and q['forbidden_axioms_entailed']==0,'Invalid Stage 5 formal audit: '+name)
    graphs={}; paths={}
    for name,g in expected.items():
        stem=name[:-4]; ttl='generated/'+name; owl='generated/'+stem+'.owl'
        require(r['artifacts'].get(name)==ttl and r['artifacts'].get(stem+'.owl')==owl,'Unexpected training artifact path')
        for rel in (ttl,owl): require(isomorphic(g,s4.graph_read(s4.safe(root,rel,'generated'))),'Audited training graph changed: '+rel)
        graphs[stem]=g; paths[stem]=s4.safe(root,owl,'generated')
    st={k:structure(g) for k,g in graphs.items()}
    manifest=read(root,'generated/candidate_axiom_manifest.json'); inv=read(root,'generated/ontology_inventory.json')
    require(manifest['input_signature']==r['input_signature'],'Input signature mismatch')
    a,b=pairs(st['train']),pairs(st['valid']); active={str(x) for x in st['train']['active']}
    eligible=sorted((x,y) for x,y in b if x in active and y in active)
    require(eligible,'No active held-out pairs for reference evaluation')
    # A comparison superclass is not asserted/reachable in the full named reference hierarchy.
    # This is not a proof of falsity under OWL open-world semantics.
    known=s5.closure(a|b); pool=sorted(active); rng=random.Random(r['seed']); comparisons=[]
    bysub=defaultdict(set)
    for x,y in known: bysub[x].add(y)
    for x,y in eligible:
        choices=[z for z in pool if z!=x and z not in bysub[x] and z!=str(OWL.Thing) and z!=str(OWL.Nothing)]
        if choices: comparisons.append((x,y,rng.choice(choices)))
    require(comparisons,'No eligible reference comparison pairs')
    return r,manifest,inv,graphs,paths,st,comparisons

def partition_groups(comparisons,seed,sample_size):
    bysub=defaultdict(list)
    for p in comparisons: bysub[p[0]].append(p)
    keys=sorted(bysub); random.Random(seed).shuffle(keys)
    cal=keys[:len(keys)//2]; ev=keys[len(keys)//2:]
    # Preserve original 24-per-split design; for smaller benchmarks report actual sample size.
    n=min(sample_size,len(cal),len(ev))
    require(n>=5,'Fewer than five independent subclass groups per calibration/evaluation split; cannot calibrate reliably')
    rng=random.Random(67); result={}
    for name,ks in [('calibration',cal),('evaluation',ev)]:
        result[name]=[sorted(bysub[k])[0] for k in rng.sample(sorted(ks),n)]
    return cal,ev,result

def package_versions():
    versions={'python':sys.version.split()[0]}
    for name in ('mowl-borg','mowl','torch','numpy','rdflib','JPype1'):
        try: versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError: pass
    return versions

def training_spec(path,st,args):
    # Exact bytes of the audited OWL representation, not only a count or a mutable filename.
    # No hash dependency is required; UTF-8 RDF/XML is included in the checkpoint.
    return {'version':VERSION,'ontology_xml':path.read_text(encoding='utf-8-sig'),'active_classes':sorted(map(str,st['active'])),
            'epochs':args.epochs,'embed_dim':args.embed_dim,'seed':args.seed,'learning_rate':.001,'batch_size':256,'device':'cpu','torch_threads':1,'package_versions':package_versions()}

def validate_vectors(rows,active,dim):
    import numpy as np
    require(set(rows)==active,'Embedding checkpoint active class mismatch')
    vectors={}; radii={}
    for k,v in rows.items():
        x=np.asarray(v['center'],dtype=float); radius=v['radius']
        require(x.shape==(dim,) and np.isfinite(x).all() and np.linalg.norm(x)>0,'Invalid center: '+k)
        require(type(radius) in (float,int) and math.isfinite(radius) and radius>=0,'Invalid radius: '+k)
        vectors[k]=x; radii[k]=float(radius)
    return vectors,radii

_JVM_STARTED=False

def train_or_reuse(root,name,path,st,args):
    spec=training_spec(path,st,args); active=set(spec['active_classes']); rel=f'generated/stage6_checkpoints/{name}_model.json'; ck=s4.dest(root,rel)
    weights=s4.dest(root,f'generated/{name}.pt')
    if ck.exists() and weights.is_file():
        saved=s4.read(ck)
        if saved['spec']==spec:
            vectors,radii=validate_vectors(saved['embeddings'],active,args.embed_dim)
            print(f'{name}: reused trained centers/radii',flush=True)
            return vectors,radii,{'status':'reused','training_seconds':saved['training_seconds'],'checkpoint':rel,'weights':weights.relative_to(root).as_posix()}
    require(not args.audit_only,'Missing or mismatched model checkpoint: '+name)
    import numpy as np
    import torch
    import mowl
    global _JVM_STARTED
    if not _JVM_STARTED:
        mowl.init_jvm('2g'); _JVM_STARTED=True
    from mowl.datasets import PathDataset
    from mowl.models import ELEmbeddings
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(1)
    # Train on a byte-identical working copy, not on a reasoned or validation graph.
    work=s4.dest(root,f'generated/{name}_input.owl'); s4.atomic(work,path.read_bytes())
    normalized=s4.dest(root,f'generated/{name}_input_mowl_el_normalized.owl'); normalized.unlink(missing_ok=True)
    ck.unlink(missing_ok=True); weights.unlink(missing_ok=True)
    kw=dict(embed_dim=args.embed_dim,learning_rate=.001,batch_size=256,device='cpu',model_filepath=str(weights))
    legacy='epochs' in inspect.signature(ELEmbeddings.__init__).parameters
    if legacy: kw['epochs']=args.epochs
    t=time.perf_counter(); model=ELEmbeddings(PathDataset(str(work)),**kw)
    print(f'{name}: training {args.epochs} epochs, dimension {args.embed_dim}',flush=True)
    if legacy: model.train()
    else: model.train(epochs=args.epochs)
    # Use the actual trained module's class index for native ball radii.
    centers={str(k).strip('<>'):np.asarray(v,dtype=float).reshape(-1) for k,v in model.class_embeddings.items()}
    radii={str(k).strip('<>'):float(model.module.class_rad.weight[i].detach().abs().cpu().reshape(-1)[0]) for k,i in model.class_index_dict.items()}
    require(active<=centers.keys() and active<=radii.keys(),'Missing trained centers or native ball radii')
    rows={k:{'center':centers[k].tolist(),'radius':radii[k]} for k in sorted(active)}
    vectors,radii=validate_vectors(rows,active,args.embed_dim)
    torch.save(model.module.state_dict(),str(weights)); seconds=time.perf_counter()-t
    save(root,rel,{'spec':spec,'embeddings':rows,'training_seconds':seconds})
    return vectors,radii,{'status':'trained','training_seconds':seconds,'checkpoint':rel,'weights':weights.relative_to(root).as_posix()}

def scorer(vectors,radii):
    import numpy as np
    def score(s,o):
        u,v=vectors[s],vectors[o]; cos=float(np.clip(np.dot(u,v)/(np.linalg.norm(u)*np.linalg.norm(v)),-1,1)); gap=float(np.linalg.norm(u-v)+radii[s]-radii[o])
        require(math.isfinite(cos) and math.isfinite(gap),'Nonfinite score')
        return {'sub':s,'super':o,'cosine':cos,'containment_gap':gap}
    return score

def diag(rows):
    return {'count':len(rows),'mean_cos':statistics.mean(r['cosine'] for r in rows) if rows else None,'mean_containment_gap':statistics.mean(r['containment_gap'] for r in rows) if rows else None,'contained_fraction':sum(r['containment_gap']<=0 for r in rows)/len(rows) if rows else None}

def auc(pos,neg):
    return sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg)) if pos and neg else None

def geometry(gap,scale): return math.exp(-max(0,gap)/scale)

def cosine_grid(rows):
    out=[]
    for k in range(60,81):
        t=k/100; kept=[r['cosine'] for r in rows if r['cosine']>=t]
        out.append({'tau':t,'retained':len(kept),'coverage':len(kept)/len(rows) if rows else 0.,'mean_cos':statistics.mean(kept) if kept else None})
    return next((r['tau'] for r in out if r['mean_cos'] is not None and r['mean_cos']>=.70),None),out

def prepare_ratings(inv,score,comparisons,seed,size,batch_size):
    cal,ev,selected=partition_groups(comparisons,seed,size)
    # Estimate scale on all calibration positive pairs, not evaluation or proposed target data.
    calset=set(cal); gaps=[score(x,y)['containment_gap'] for x,y,z in comparisons if x in calset]
    positive=[g for g in gaps if g>0]
    require(positive,'No positive calibration containment gaps; cannot estimate previous geometry scale')
    scale=statistics.median(positive); require(math.isfinite(scale) and scale>0,'Invalid calibration scale')
    catalog=s4.index(inv['classes'],'iri')
    def term(iri):
        c=catalog[iri]; return {'label':c['labels'][0] if c['labels'] else iri,'definition':' '.join(c['definitions']) or '(not supplied)'}
    rows=[]
    for split,triples in selected.items():
        for x,y,z in triples:
            for label,o in [(1,y),(0,z)]:
                s=score(x,o); rows.append({'split':split,'label':label,'sub':x,'super':o,'M':s['cosine'],'gap':s['containment_gap'],'G':geometry(s['containment_gap'],scale)})
    # Fixed shuffle; labels, split, and numerical scores never sent to the API.
    random.Random(67).shuffle(rows)
    for i,row in enumerate(rows): row['id']=f'Q{i+1:03d}'
    batches=[]
    for split in ('calibration','evaluation'):
        subset=[r for r in rows if r['split']==split]
        for i in range(0,len(subset),batch_size):
            batches.append({'items':[{'id':r['id'],'subclass':term(r['sub']),'superclass':term(r['super'])} for r in subset[i:i+batch_size]]})
    return rows,batches,scale,cal,ev

def validate_ratings(raw,batch):
    require(isinstance(raw,dict) and set(raw)=={'ratings'} and isinstance(raw['ratings'],list),'Malformed calibration rating response')
    scores={}
    for r in raw['ratings']:
        require(isinstance(r,dict) and set(r)=={'id','score'} and isinstance(r['id'],str) and r['id'] not in scores and type(r['score']) in (int,float) and math.isfinite(r['score']) and 0<=r['score']<=1,'Invalid/duplicate rating')
        scores[r['id']]=float(r['score'])
    require(set(scores)=={r['id'] for r in batch['items']},'Calibration response IDs mismatch')
    return scores

def rating_batches(root,batches,model,args,on_progress=None):
    scores={}; usage=[]; calls=0
    for i,context in enumerate(batches,1):
        request={'model':model,'system':SYSTEM,'schema':SCHEMA,'context':context}
        name=f'generated/stage6_checkpoints/calibration_{i:02d}'; path=s4.dest(root,name+'.json')
        saved=s4.read(path) if path.exists() else None
        if saved and saved.get('request')==request:
            values=validate_ratings(saved['response'],context); status='reused'
        else:
            require(not args.audit_only,'Missing matching calibration checkpoint: '+name)
            require(os.environ.get('LLM_MODEL')==model,'Set LLM_MODEL to the Stage 3 model before calibration')
            require(os.getenv('LLM_MAX_ATTEMPTS','1')=='1','Set LLM_MAX_ATTEMPTS=1 to avoid automatic paid retries')
            from propose_mappings_llm import call,parse_response
            print(f'Calibration batch {i}/{len(batches)}: {len(context["items"])} pairs',flush=True)
            t=time.perf_counter(); body,actual=call(SYSTEM,context,schema=SCHEMA); calls+=1
            if on_progress: on_progress(calls,usage)
            save(root,name+'_raw.json',{'request':request,'body':body}); require(actual==model,'Calibration model mismatch')
            raw=parse_response(body); values=validate_ratings(raw,context)
            saved={'request':request,'response':raw,'usage':body.get('usage',{}),'elapsed_seconds':time.perf_counter()-t}
            save(root,name+'.json',saved); status='completed'
        require(not set(scores)&set(values),'Rating ID overlap'); scores.update(values)
        usage.append({'batch':i,'status':status,'usage':saved['usage'],'elapsed_seconds':saved['elapsed_seconds']})
        if on_progress: on_progress(calls,usage)
        print(f'Calibration batch {i}: {status}',flush=True)
    return scores,usage,calls

def metrics(rows,x,y,z,t):
    pos=[]; neg=[]
    for r in rows: (pos if r['label'] else neg).append(x*r['M']+y*r['L']+z*r['G'])
    require(pos and neg,'Missing benchmark labels')
    tp=sum(h>=t for h in pos); tn=sum(h<t for h in neg); sens=tp/len(pos); spec=tn/len(neg)
    return {'auc':auc(pos,neg),'sensitivity':sens,'specificity':spec,'balanced_accuracy':(sens+spec)/2,'tp':tp,'fp':len(neg)-tn,'tn':tn,'fn':len(pos)-tp}

def evaluate(rows):
    cal=[r for r in rows if r['split']=='calibration']; ev=[r for r in rows if r['split']=='evaluation']; sweep=[]
    for i in range(11):
        for j in range(11-i):
            x,y,z=i/10,j/10,(10-i-j)/10
            for k in range(8,18):
                t=k/20; sweep.append({'x':x,'y':y,'z':z,'threshold':t,**metrics(cal,x,y,z,t)})
    eligible=[r for r in sweep if min(r['x'],r['y'],r['z'])>=.1 and r['specificity']>=.8]
    best=max(eligible,key=lambda r:(r['balanced_accuracy'],r['auc'],r['specificity'],r['z'],-r['y'],r['threshold'])) if eligible else None
    configs={'original':(.7,.3,0,.6),'frozen_experimental':(.1,.4,.5,.45),'exploratory_10_60_30':(.1,.6,.3,.6),'llm_only':(0,1,0,.6),'geometry_only':(0,0,1,.6),'cosine_only':(1,0,0,.6)}
    if best: configs['selected']=tuple(best[k] for k in ('x','y','z','threshold'))
    return sweep,best,{name:{'weights_threshold':v,'calibration':metrics(cal,*v),'evaluation':metrics(ev,*v)} for name,v in configs.items()}

def candidate_rows(manifest,eligibility,score,scale=None,params=None):
    out=[]; indexed=s4.index(eligibility,'candidate_id')
    require(set(indexed)=={r['candidate_id'] for r in manifest['tbox_candidates']},'Eligibility mismatch')
    for q in manifest['tbox_candidates']:
        e=indexed[q['candidate_id']]; x,y=q['subject'],q['object']; require((x,y)==(e['subject'],e['object']),'Target pair mismatch')
        l=q['llm_plausibility']; require(type(l) in (int,float) and math.isfinite(l) and 0<=l<=1,'Invalid Stage 3 plausibility')
        r={'candidate_id':q['candidate_id'],'label':q['label'],'sub':x,'super':y,'status':e['status'],'stage3_llm_plausibility':l,'cosine':None,'containment_gap':None,'G':None,'H':None,'original_H':None,'frozen_experimental_H':None}
        if e['status']=='eligible_structural_pair':
            require(score is not None,'Eligible pair without model'); r.update(score(x,y)); r['original_H']=.7*r['cosine']+.3*l
            if scale is not None:
                r['G']=geometry(r['containment_gap'],scale); r['frozen_experimental_H']=.1*r['cosine']+.4*l+.5*r['G']
                if params: r['H']=params['x']*r['cosine']+params['y']*l+params['z']*r['G']
        else: require(e['status']=='insufficient_independent_training_evidence','Unknown eligibility status')
        out.append(r)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--epochs',type=int,default=1000); p.add_argument('--embed-dim',type=int,default=50); p.add_argument('--seed',type=int,default=42); p.add_argument('--calibration-sample-size',type=int,default=24); p.add_argument('--rating-batch-size',type=int,default=24)
    mode=p.add_mutually_exclusive_group(); mode.add_argument('--preflight-only',action='store_true'); mode.add_argument('--train-only',action='store_true'); mode.add_argument('--audit-only',action='store_true'); p.add_argument('--resume',action='store_true',help='Exact matching checkpoints are reused by default')
    args=p.parse_args(); root=args.root.resolve(); require(args.epochs>0 and args.embed_dim>0 and 5<=args.calibration_sample_size<=24 and 1<=args.rating_batch_size<=24,'Invalid training/calibration configuration')
    r,m,inv,graphs,paths,st,comparisons=prepare(root)
    cal,ev,sample=partition_groups(comparisons,r['seed'],args.calibration_sample_size)
    neligible=r['candidate_training']['eligible_pairs']; batch_count=sum(math.ceil(2*len(x)/args.rating_batch_size) for x in sample.values())
    print(f'Stage 6 preflight PASSED: {len(st["train"]["named"])} reference GCI0, {len(st["train"]["rel"])} GCI2; {len(st["valid"]["named"])} held-out; {len(st["mowl_candidate_train"]["named"])} candidate GCI0, {len(st["mowl_candidate_train"]["rel"])} GCI2; {neligible} eligible and {len(m["tbox_candidates"])-neligible} ineligible target pairs; {batch_count} planned calibration requests',flush=True)
    if args.preflight_only: return
    out='reports/stage6_report.json'; started=time.perf_counter(); report={'version':VERSION,'status':'running','input_signature':m['input_signature'],'namespace':m['namespace'],'model':'ELEmbeddings','seed':args.seed,'epochs':args.epochs,'embed_dim':args.embed_dim,'learning_rate':.001,'batch_size':256,'device':'cpu','new_api_calls':0,'stage5_audits_verified':True,'abox_scoring_status':'unsupported_by_class_subsumption_model'}
    save(root,out,report)
    try:
        v,rad,refmeta=train_or_reuse(root,'mowl_reference',paths['train'],st['train'],args); refscore=scorer(v,rad)
        trainrows=[refscore(x,y) for x,y in sorted(pairs(st['train']))]; active=set(v); positives=[refscore(x,y) for x,y in sorted(pairs(st['valid'])) if x in active and y in active]; neg=[refscore(x,z) for x,y,z in comparisons]
        tau,grid=cosine_grid(positives)
        ref={'version':VERSION,'status':'passed','representation':'gci0_gci2','model':'ELEmbeddings','training':refmeta,'training_axioms':len(trainrows),'gci2_training_axioms':len(st['train']['rel']),'validation_axioms':len(st['valid']['named']),'scored_validation_pairs':len(positives),'unscorable_validation_pairs':len(st['valid']['named'])-len(positives),'mean_cos':diag(positives)['mean_cos'],'selected_threshold':tau,'cosine_threshold_status':'met' if tau is not None else 'not_met_diagnostic_only','threshold_grid':grid,'diagnostics':{'training':diag(trainrows),'validation':diag(positives),'corrupted':diag(neg)},'training_scores':trainrows,'validation_scores':positives,'corrupted_scores':neg,'corrupted_auc':auc([x['cosine'] for x in positives],[x['cosine'] for x in neg]),'note':'Held-out reference model. Comparison corruptions exclude named-reachable reference edges but are not verified false.'}
        save(root,'reports/mowl_metrics.json',ref); report['reference_model']=refmeta
        print(f'Reference held-out mean cosine: {ref["mean_cos"]:.6f}; cosine-only threshold: {tau}',flush=True)
        cscore=None; cmeta={'status':'skipped_no_eligible_pairs'}
        if neligible:
            cv,cr,cmeta=train_or_reuse(root,'mowl_candidates',paths['mowl_candidate_train'],st['mowl_candidate_train'],args); cscore=scorer(cv,cr)
        report['candidate_model']=cmeta
        rows,batches,scale,cal,ev=prepare_ratings(inv,refscore,comparisons,r['seed'],args.calibration_sample_size,args.rating_batch_size)
        save(root,'generated/stage6_calibration_prepared.json',{'model':m['model'],'system':SYSTEM,'schema':SCHEMA,'batches':batches,'scale':scale,'calibration_subclasses':cal,'evaluation_subclasses':ev})
        save(root,'generated/stage6_calibration_benchmark.json',rows)
        candidate={'version':VERSION,'status':'structural_scores_only','input_signature':m['input_signature'],'training':cmeta,'reference_mode':'full_established_reference','independent_validation_count':0,'restored_reference_axioms':len(st['valid']['named']),'candidate_scores':candidate_rows(m,r['candidate_eligibility'],cscore,scale),'abox_candidate_count':len(m['abox_candidates']),'abox_status':'not_scored','diagnostics':{'established_training':diag([cscore(x,y) for x,y in sorted(pairs(st['train'])|pairs(st['valid']))]) if cscore else None,'restored_training':diag([cscore(x,y) for x,y in sorted(pairs(st['valid']))]) if cscore else None},'note':'Restored reference pairs are training diagnostics, not independent validation. Ineligible pairs have null scores.'}
        save(root,'reports/mowl_candidate_metrics.json',candidate)
        report.update(eligible_pairs=neligible,ineligible_pairs=len(m['tbox_candidates'])-neligible,planned_calibration_requests=len(batches),geometry_scale=scale)
        if args.train_only:
            report.update(status='trained_pending_calibration',elapsed_seconds=time.perf_counter()-started); save(root,out,report); print('Stage 6 training complete; calibration pending',flush=True); return
        def progress(calls,usage):
            report.update(new_api_calls=calls,completed_calibration_batches=len(usage)); save(root,out,report)
        ratings,usage,calls=rating_batches(root,batches,m['model'],args,progress); report['new_api_calls']=calls
        for q in rows: q['L']=ratings[q['id']]
        sweep,best,comparison=evaluate(rows); save(root,'generated/stage6_calibration_ratings.json',rows)
        import io
        buf=io.StringIO(); w=csv.DictWriter(buf,fieldnames=list(sweep[0])); w.writeheader(); w.writerows(sweep); s4.atomic(s4.dest(root,'reports/hybrid_calibration_sweep.csv'),buf.getvalue().encode('utf-8'))
        calibration={'version':VERSION,'status':'calibrated_reference_only' if best else 'no_eligible_configuration','input_signature':m['input_signature'],'scale':scale,'scale_rule':'median positive gap on calibration positive reference pairs only','model':m['model'],'new_api_calls':calls,'batch_usage':usage,'reported_total_tokens':sum(q['usage'].get('total_tokens',0) for q in usage),'configurations':len(sweep),'calibration_groups':len(cal),'evaluation_groups':len(ev),'sample_groups_per_split':len(sample['calibration']),'selection_rule':'All weights >=0.1; calibration specificity >=0.8; maximize balanced accuracy, then AUC, specificity, geometry weight, lower LLM weight, threshold','selected':best,'comparison':comparison,'notes':['Corrupted pairs are unverified comparison examples, not verified false axioms.','Weights selected only on calibration groups; evaluation groups are disjoint by subclass.','This is a retrospective benchmark; evaluation groups are not a pristine external test set.','Reference LLM scores use labels and definitions only; Stage 3 candidate scores have a different evidence-rich rubric. Transfer is not validated.','Full-reference candidate embeddings restore held-out reference relationships; their scale/threshold transfer is exploratory.','No final acceptance; no ABox embedding scores.']}
        save(root,'reports/hybrid_calibration_report.json',calibration)
        require(best is not None,'No eligible hybrid calibration configuration; inspect calibration report')
        candidate.update(status='scored_provisional',candidate_scores=candidate_rows(m,r['candidate_eligibility'],cscore,scale,best),selected_parameters={k:best[k] for k in ('x','y','z','threshold')},geometry_scale=scale)
        save(root,'reports/mowl_candidate_metrics.json',candidate)
        report.update(evaluation_quality_warning=(comparison['selected']['evaluation']['balanced_accuracy']<=.5 or comparison['selected']['evaluation']['specificity']<.8))
        report.update(status='passed_pending_stage7',selected_parameters=candidate['selected_parameters'],evaluation_metrics=comparison['selected']['evaluation'],baseline_parameters=BASELINE,original_parameters=ORIGINAL,calibration_report='reports/hybrid_calibration_report.json',reference_report='reports/mowl_metrics.json',candidate_report='reports/mowl_candidate_metrics.json',elapsed_seconds=time.perf_counter()-started,notes=['Stage 7 must enforce parent/dependency closure and acceptance policy.','No unsupported candidate or ABox receives a hybrid score.','Calibration uses Stage 3 candidate plausibility without rescoring; differences in rubric and model geometry limit transfer.','Reported API calls count newly returned provider responses in this execution; failed requests without a response may incur charges.'])
        save(root,out,report)
        print('Selected hybrid parameters:',report['selected_parameters'],flush=True)
        print('Stage 6 PASSED (provisional scores; no axioms accepted)',flush=True)
    except Exception as exc:
        report.update(status='failed',error=str(exc),elapsed_seconds=time.perf_counter()-started); save(root,out,report); raise

if __name__=='__main__': main()

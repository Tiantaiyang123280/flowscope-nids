"""OOF-only additive and multiplicative weak-class decision correction."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil
import joblib,numpy as np,pandas as pd,psutil
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='weak_affine_focus';STUDY='unsw-weak-affine-v1';PLAN=RESEARCH/(NAME+'_plan.json');ROLES=['validation','group_validation','order_validation'];WEAK=[1,2,3,5]
SLOPES=[.5,.75,1.,1.5,2.];OFFSETS=[-.1,-.05,-.02,-.01,0.,.01,.02,.05,.1]
def now():return datetime.now(timezone.utc).isoformat()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)
def transformed(p,slope,offset):
    score=np.maximum(p*slope+offset,1e-15);return score/score.sum(1,keepdims=True)

def fit_decision(y,p,stress):
    slope=np.ones(10);offset=np.zeros(10);current=float((y==0).mean());history=[]
    def objective(a,b):
        hard=(p*a+b).argmax(1);cm=np.bincount(y*10+hard,minlength=100).reshape(10,10).astype(float);values=[]
        for prior in ([.2,.4,.6,.8] if stress else [current]):
            w=np.full(10,(1-prior)/(1-current));w[0]=prior/current;matrix=cm*w[:,None];den=matrix.sum(0)+matrix.sum(1);values.append(float(np.divide(2*matrix.diagonal(),den,out=np.zeros(10),where=den>0).mean()))
        return float(np.mean(values))-.0001*float(np.square(a-1).sum()+np.square(b).sum())
    best=objective(slope,offset);initial=best
    for iteration in range(3):
        changed=False
        for c in WEAK:
            for vector,grid in [(slope,SLOPES),(offset,OFFSETS)]:
                old=vector[c];choice=old
                for v in grid:
                    vector[c]=v;score=objective(slope,offset)
                    if score>best+1e-7:best=score;choice=v
                vector[c]=choice;changed|=choice!=old
        history.append(dict(pass_number=iteration+1,slope=slope.tolist(),offset=offset.tolist(),objective=best))
        if not changed:break
    return slope,offset,dict(initial_objective=initial,final_objective=best,history=history)

@dataclass
class WeakAffineBundle:
    base:object
    slope:np.ndarray
    offset:np.ndarray
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def predict_proba(self,frame):return transformed(self.base.predict_proba(frame[self.raw_features]),self.slope,self.offset)

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for r,d in plan['source_sha256'].items():assert sha256(ROOT/r)==d
        return plan
    assert read_json(RESEARCH/'weak_feature_focus_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/weak_affine_runner.py',ROOT/'scripts/run_weak_affine_guard.py',ROOT/'scripts/verify_weak_affine_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py'];refs={r:f'weak_hierarchy_refine-v1-{r}-geometric-w0.65-42' for r in ROLES};inputs={}
    for role,identity in refs.items():
        path=ARTIFACTS/'runs'/identity/'run.json';row=read_json(path)
        for f in [path,Path(row['model_path']),Path(row['prediction_path']),ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role/'oof.npz']:inputs[str(f)]=sha256(f)
    inputs[str(RESEARCH/'weak_signature_error_diagnosis.json')]=sha256(RESEARCH/'weak_signature_error_diagnosis.json')
    plan=dict(study=STUDY,roles=ROLES,reference_ids=refs,seed=42,variants=['ordinary','stress','mixed065'],development_recipes=9,new_decision_fits=6,new_tree_fits=0,
        weak_indices=WEAK,slope_grid=SLOPES,offset_grid=OFFSETS,passes=3,penalty=.0001,minimum_improvement=1e-7,
        hypothesis='RandomAnalysis/Backdoorerrorslargelyoccurinidentical42featuretraininggroupswithconflictinglabels. Multiplicativebiasonlycannotexpressclass-specificposteriorthresholds. TestadditivescoresaswellasmultipliersusingtrainingOOF,withoutpretendingidenticalflowscanbeindividuallyseparated.',
        fitting='Startfromcurrentweak-refinementprobabilities:applyfixed.65referencebiastoauditedrawhierarchytrainingOOF. Optimizeonlyindices1/2/3/5;othersslope1offset0. Threecoordinatepasses:forc,scanallslopes,thenalloffsets;strict>best+1e-7;L2.0001. OrdinaryMacroandfixedNormalpriors.2/.4/.6/.8. mixed065combinescoefficients.35ordinary+.65stress.',
        scores='Decisionsargmax(slope*p+offset). Publishednormalizedpositivescores=maximum(score,1e-15)/rowsum;uncalibrated,notempiricalposteriorprobabilities. Nonweakscorepositivityensuresfloorpreservesargmax.',
        promotion='Originalgateunchanged:orderMacro>=reference+.003;random/group>=reference-.005;weak4meanF1>=reference+.003onrandomANDorder.Then separate3seedconfirmation;nobudgetresetorautomatictestscoring.',
        budget='6fixedOOFdecisionfits,9developmentmetricrecords;0newtrees/boostingtrials;4threads,22GiB,20minutes.',prior_verified_development_recipes=693,prior_official_metric_records=58,exposure='Postround3and84newcompact/featuredevelopmentrecipes;allpriorfailedgatespreserved.',
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    snap=RESEARCH/'code_snapshots/weak-affine-v1-20261108'
    for r,d in plan['source_sha256'].items():
        dest=snap/r;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/r,dest)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[]
    for f,d in plan['input_sha256'].items():assert sha256(f)==d
    for role in ROLES:
        train,val,schema=load_development(role);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');base=joblib.load(ref['model_path']);folder=ARTIFACTS/'benchmarks'/STUDY/role;folder.mkdir(parents=True,exist_ok=True)
        with np.load(ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role/'oof.npz') as bank:np.testing.assert_array_equal(bank['source_id'],train.id);y=bank['truth'];np.testing.assert_array_equal(y,train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}));p=bank['probabilities']*np.exp(base.bias);p/=p.sum(1,keepdims=True)
        choices={};seconds=0.
        for variant,stress in [('ordinary',False),('stress',True)]:
            path=folder/(variant+'_fit.json');assert not path.exists(),'No silent retry.';write_json(path,dict(status='running',started_at=now(),plan_sha256=sha256(PLAN)));progress('fitting_affine_decisions',outer=role,variant=variant,completed_recipes=len(records));start=time.perf_counter();a,b,detail=fit_decision(y,p,stress);elapsed=time.perf_counter()-start;seconds+=elapsed;choices[variant]=(a,b);write_json(path,dict(status='complete',slope=a.tolist(),offset=b.tolist(),detail=detail,seconds=elapsed,plan_sha256=sha256(PLAN)))
        choices['mixed065']=tuple(.35*u+.65*v for u,v in zip(choices['ordinary'],choices['stress']))
        truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        for variant,(a,b) in choices.items():
            identity=f'weak_affine-v1-{role}-{variant}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();model=WeakAffineBundle(base,a,b,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),pointwise_input_contract=True,calibrated_probabilities=False,output_semantics='normalizedpositiveaffinedecisionscores'));prob=model.predict_proba(val[schema['features']]);weights=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,weights,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=prob.argmax(1),confidence=prob.max(1)))
            for i,c in enumerate(CLASSES):frame['p_'+c]=prob[:,i]
            frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='weak_affine_decision',status='complete',evaluation=role,seed=42,variant=variant,train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=55,metrics=evaluate(truth,prob,CLASSES),train_seconds=seconds,slope=a.tolist(),offset=b.tolist(),output_semantics='normalizedpositiveaffinedecisionscores',calibrated_probabilities=False,model_path=str(weights),model_sha256=sha256(weights),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    ranking=[];weak=lambda r:float(np.mean([r['metrics']['per_class'][i]['f1'] for i in WEAK]))
    for variant in plan['variants']:
        tracks=[];conditions=[]
        for role in ROLES:
            row=next(r for r in records if r['evaluation']==role and r['variant']==variant);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');delta=row['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(row)-weak(ref);conditions.append(delta>=(.003 if role=='order_validation' else -.005))
            if role!='group_validation':conditions.append(wd>=.003)
            tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_delta_f1=wd))
        ranking.append(dict(variant=variant,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=9,new_decision_fits=6,new_tree_fits=0,run_ids=[r['id'] for r in records],ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False));progress('complete',completed_recipes=len(records))

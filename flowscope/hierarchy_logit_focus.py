"""Pointwise train-only logistic calibration of audited hierarchy OOF scores."""
from pathlib import Path
from datetime import datetime,timezone
from dataclasses import dataclass,field
import os,shutil,time
import joblib,numpy as np,pandas as pd,psutil
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .paths import ROOT,ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .data import load_development,CLASSES
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='hierarchy_logit_focus';STUDY='unsw-hierarchy-logit-focus-v1'
PLAN=RESEARCH/(NAME+'_plan.json');FOLDER=ARTIFACTS/'benchmarks'/STUDY
ROLES=['validation','group_validation','order_validation']

def now():return datetime.now(timezone.utc).isoformat()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)

@dataclass
class HierarchyLogitBundle:
    base:object
    scaler:object
    classifier:object
    meta_weight:float
    raw_features:list
    classes:list=field(default_factory=lambda:list(CLASSES))
    engineered:bool=True
    metadata:dict=field(default_factory=dict)
    def predict_proba(self,frame):
        p=self.base.predict_proba(frame[self.raw_features])
        if not len(frame):return p
        q=self.classifier.predict_proba(self.scaler.transform(np.log(np.clip(p,1e-8,1))))
        return (1-self.meta_weight)*p+self.meta_weight*q

def gate(records,plan):
    ranking=[]
    weak=lambda r:float(np.mean([c['f1'] for c in r['metrics']['per_class'] if c['class'] in ['Analysis','Backdoor','DoS','Fuzzers']]))
    for c in plan['C']:
        for weight in plan['meta_weights']:
            checks=[];tracks=[]
            for role in ROLES:
                row=next(r for r in records if r['evaluation']==role and r['C']==c and r['meta_weight']==weight)
                ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json')
                delta=row['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(row)-weak(ref)
                tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_delta_f1=wd))
                checks.append(delta>=(.003 if role=='order_validation' else -.005))
                if role!='group_validation':checks.append(wd>=.003)
            ranking.append(dict(C=c,meta_weight=weight,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(checks))))
    return ranking

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for path,digest in plan['source_sha256'].items():assert sha256(ROOT/path)==digest
        return plan
    assert read_json(RESEARCH/'hierarchy_oof_focus_validation.json')['passed']
    assert read_json(RESEARCH/'weak_hierarchy_final_official_validation.json')['passed']
    files=[Path(__file__),ROOT/'scripts/run_hierarchy_logit_guard.py',ROOT/'scripts/verify_hierarchy_logit_focus.py',ROOT/'scripts/research_tree_guard.py',ROOT/'flowscope/data.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/metrics.py',ROOT/'flowscope/tabm_embedding_focus.py']
    inputs={}
    refs={role:f'weak_hierarchy_refine-v1-{role}-geometric-w0.65-42' for role in ROLES}
    bases={role:f'robust_hierarchy-v1-{role}-hierarchy-42' for role in ROLES}
    for role in ROLES:
        oof=ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role/'oof.npz';inputs[str(oof)]=sha256(oof)
        for identity in [refs[role],bases[role]]:
            p=ARTIFACTS/'runs'/identity/'run.json';row=read_json(p);inputs[str(p)]=sha256(p);inputs[row['model_path']]=sha256(row['model_path'])
    plan=dict(study=STUDY,roles=ROLES,seed=42,C=[.1,1.],meta_weights=[.25,.5,1.],development_recipes=18,new_meta_fits=6,new_tree_fit_attempts=0,
        reference_ids=refs,base_ids=bases,source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in files},input_sha256=inputs,
        training='LogisticRegression lbfgs max_iter1000 tol1e-5 C[.1,1];10 log hierarchy OOF probabilities clipped1e-8. StandardScaler fitted on outer-training OOF only. Sampleweight inverse training class frequency exponent.5, normalizedmean1. No validation fitting or early stopping.',
        inference='Pointwise42rawfields;full outer-training hierarchy -> 10logprobs -> scaler -> LR; fixed arithmeticmix [.25,.5,1]. No IDs, labels, sequence or neighboringrows.',
        promotion='Relative to latest weak-only geometric.65 seed42 candidate: orderMacro>=+.003;random/group>=-.005;weak4meanF1>=+.003 onrandomANDorder. Then separate3seedconfirmation. No automatic official evaluation.',
        budget='6 fixedLRfits;18 metricrecords;0 newboostingtrials;4CPUthreads,22GiB,1hour.',prior_official_test_metric_records=58,
        exposure='Postround3development;previous official aggregate scores known; fixedweak4andgates retained; official test files blocked.',
        new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    snapshot=RESEARCH/'code_snapshots/hierarchy-logit-focus-v1-20261108'
    for relative,digest in plan['source_sha256'].items():
        dest=snapshot/relative;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/relative,dest)
    write_json(snapshot/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[]
    for path,digest in plan['input_sha256'].items():assert sha256(path)==digest
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        path=ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role/'oof.npz'
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['source_id'],train.id);np.testing.assert_array_equal(saved['truth'],y);oof=saved['probabilities'].copy()
        logp=np.log(np.clip(oof,1e-8,1));scaler=StandardScaler().fit(logp);x=scaler.transform(logp)
        counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts[y]))**.5;weights/=weights.mean()
        base_row=read_json(ARTIFACTS/'runs'/plan['base_ids'][role]/'run.json');base=joblib.load(base_row['model_path']);p=base.predict_proba(val[schema['features']]);folder=FOLDER/role;folder.mkdir(parents=True,exist_ok=True)
        for c in plan['C']:
            marker=folder/f'C{c}_attempt.json';assert not marker.exists(),'Completed/failed fit attempts must remain disclosed; no silent retry.'
            write_json(marker,dict(status='running',started_at=now(),plan_sha256=sha256(PLAN),training_source_id=train.id.tolist(),oof_sha256=sha256(path)))
            progress('training_logit',outer=role,C=c,completed_recipes=len(records));started=time.perf_counter()
            estimator=LogisticRegression(C=c,solver='lbfgs',max_iter=1000,tol=1e-5,random_state=42).fit(x,y,sample_weight=weights)
            seconds=time.perf_counter()-started;assert int(estimator.n_iter_.max())<1000,'Convergence budget exhausted; preserve failed attempt.'
            write_json(marker,dict(status='complete',started_at=read_json(marker)['started_at'],finished_at=now(),plan_sha256=sha256(PLAN),training_source_id=train.id.tolist(),oof_sha256=sha256(path),sample_weights_sha256=__import__('hashlib').sha256(weights.tobytes()).hexdigest(),iterations=estimator.n_iter_.tolist(),fit_seconds=seconds))
            q=estimator.predict_proba(scaler.transform(np.log(np.clip(p,1e-8,1))))
            for weight in plan['meta_weights']:
                probability=(1-weight)*p+weight*q;identity=f'hierarchy_logit-v1-{role}-C{c}-w{weight}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists()
                bundle=HierarchyLogitBundle(base,scaler,estimator,weight,schema['features'],metadata=dict(study=STUDY,pointwise_input_contract=True,plan_sha256=sha256(PLAN),fit_scope='outer_training_oof_only'))
                model_path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(bundle,model_path,compress=3)
                prediction=ARTIFACTS/'predictions'/(identity+'.parquet');out=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=probability.argmax(1),confidence=probability.max(1)))
                for i,label in enumerate(CLASSES):out['p_'+label]=probability[:,i]
                out.to_parquet(prediction,index=False)
                row=dict(id=identity,study=STUDY,model='hierarchy_logit_calibration',status='complete',evaluation=role,seed=42,C=c,meta_weight=weight,metrics=evaluate(truth,probability,CLASSES),train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=10,train_seconds=seconds,model_path=str(model_path),model_sha256=sha256(model_path),prediction_path=str(prediction),prediction_sha256=sha256(prediction),plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now())
                write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    ranking=gate(records,plan);result=dict(status='complete',study=STUDY,development_recipes=18,new_meta_fits=6,new_tree_fit_attempts=0,run_ids=[r['id'] for r in records],ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',completed_recipes=len(records))

if __name__=='__main__':
    with threadpool_limits(limits=4):run()

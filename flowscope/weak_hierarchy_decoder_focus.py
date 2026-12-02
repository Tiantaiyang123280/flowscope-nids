"""Training-OOF decision fitting restricted to the four original weak classes."""
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil
import joblib
import numpy as np
import pandas as pd
from .paths import ROOT,ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .modeling import AdjustedBundle
from .metrics import evaluate
from .prior_robust import stress_scores
from .ensembles import macro_fast
from .tabm_embedding_focus import prevent_test_files

NAME='weak_hierarchy_decoder_focus';STUDY='unsw-weak-hierarchy-decoder-v1'
PLAN=RESEARCH/(NAME+'_plan.json');FOLDER=ARTIFACTS/'benchmarks'/STUDY
WEAK=[1,2,3,5];ROLES=['validation','group_validation','order_validation']
METHODS=['ordinary_weak4','synthetic_prior_weak4']


def now():return datetime.now(timezone.utc).isoformat()


def fit_decoder(y,p,stress):
    logp=np.log(np.clip(p,1e-12,1));bias=np.zeros(10)
    def objective(b):
        hard=(logp+b).argmax(1)
        score=float(np.mean([r['macro_f1'] for r in stress_scores(y,hard)])) if stress else macro_fast(y,hard)
        return score-.0001*float(np.square(b).sum())
    initial=objective(bias);best=initial;history=[]
    for iteration in range(3):
        changed=False
        for c in WEAK:
            old=bias[c];choice=old
            for value in [-2,-1.5,-1,-.6,-.3,0,.3,.6,1,1.5,2]:
                bias[c]=value;score=objective(bias)
                if score>best+1e-7:best=score;choice=value
            bias[c]=choice;changed|=choice!=old
        history.append(dict(pass_number=iteration+1,bias=bias.tolist(),objective=best))
        if not changed:break
    return bias,dict(training_oof_objective_before=initial,training_oof_objective_after=best,history=history)


def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for name,digest in plan['source_sha256'].items():assert sha256(ROOT/name)==digest
        return plan
    assert read_json(RESEARCH/'hierarchy_oof_focus_validation.json')['passed']
    # Parent full-class failures remain failures; this is a feature-scope ablation.
    parent=read_json(RESEARCH/'hierarchy_oof_focus_plan.json')
    paths=[Path(__file__),ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/ensembles.py',ROOT/'flowscope/prior_robust.py']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    banks={role:ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role/'oof.npz' for role in ROLES}
    plan=dict(study=STUDY,roles=ROLES,seed=42,methods=METHODS,weak_class_indices=WEAK,weak_classes=[CLASSES[i] for i in WEAK],development_recipes=6,
        new_tree_fits=0,new_decoder_fits=6,reference_ids=parent['reference_ids'],
        reference_record_sha256=parent['reference_record_sha256'],parent_plan_sha256=sha256(RESEARCH/'hierarchy_oof_focus_plan.json'),
        parent_audit_sha256=sha256(RESEARCH/'hierarchy_oof_focus_validation.json'),oof_sha256={role:sha256(path) for role,path in banks.items()},
        source_sha256=hashes,training_scope='ReuseverifiedoutertrainingOOFonly;3coordinatepassesoveronlyAnalysis/Backdoor/DoS/Fuzzers,allotherbiasesexactly0.Original12pointgridandL2.0001;ordinarytenclassMacroorunchangedsyntheticnormalpriorgrid[.2,.4,.6,.8].',
        promotion=parent['promotion'],existing_failed_full_decoder_gate_preserved=True,
        budget='6fixeddecoderfits,6validationrecipes;0newtrees;4CPUthreads,20min,22GiB.',
        prior_official_test_metric_records=54,new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    snapshot=RESEARCH/'code_snapshots/weak-hierarchy-decoder-v1-20261108'
    for relative,digest in hashes.items():
        target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.copyfile(ROOT/relative,target)
    write_json(snapshot/'manifest.json',dict(source_sha256=hashes,saved_at=now()));write_json(PLAN,plan);return plan


def run():
    prevent_test_files();plan=seal();records=[]
    for role in ROLES:
        train,val,schema=load_development(role);bank=ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role/'oof.npz';assert sha256(bank)==plan['oof_sha256'][role]
        with np.load(bank) as data:
            np.testing.assert_array_equal(data['source_id'],train.id);y=data['truth'].copy();p=data['probabilities'].copy()
        np.testing.assert_array_equal(y,train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}))
        ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');assert sha256(ref['model_path'])==ref['model_sha256'];base=joblib.load(ref['model_path'])
        truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        folder=FOLDER/role;folder.mkdir(parents=True,exist_ok=True)
        for method in METHODS:
            marker=folder/(method+'_fit.json');assert not marker.exists(),'No hidden decoder retry.'
            write_json(marker,dict(status='running',pid=os.getpid(),started_at=now(),plan_sha256=sha256(PLAN)))
            print('fitting',role,method,flush=True);start=time.perf_counter();bias,detail=fit_decoder(y,p,method=='synthetic_prior_weak4');seconds=time.perf_counter()-start
            write_json(marker,dict(status='complete',bias=bias.tolist(),detail=detail,fit_seconds=seconds,plan_sha256=sha256(PLAN),oof_sha256=sha256(bank)))
            assert not bias[[0,4,6,7,8,9]].any()
            identity=f'weak_hierarchy_decode-v1-{role}-{method}-42';model=AdjustedBundle(base,bias,schema['features'],engineered=True,
                metadata=dict(study=STUDY,pointwise_input_contract=True,bias_fitted_on='outertrainingOOFonly',weak_classes=[CLASSES[i] for i in WEAK],plan_sha256=sha256(PLAN)))
            probability=model.predict_proba(val[schema['features']]);path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,path,compress=3)
            out=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=probability.argmax(1),confidence=probability.max(1)))
            for i,c in enumerate(CLASSES):out['p_'+c]=probability[:,i]
            pred=ARTIFACTS/'predictions'/(identity+'.parquet');out.to_parquet(pred,index=False)
            row=dict(id=identity,study=STUDY,model='weak_hierarchy_oof_decision',status='complete',evaluation=role,seed=42,variant=method,bias=bias.tolist(),
                metrics=evaluate(truth,probability,CLASSES),train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=55,train_seconds=seconds,
                train_seconds_scope='Additionaldecoderonly;verified27sourceOOFfitsandouterhierarchyfitcostsintheparentrecords',
                model_path=str(path),model_sha256=sha256(path),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),
                official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,sota_status='not_verified',finished_at=now())
            target=ARTIFACTS/'runs'/identity/'run.json';assert not target.exists();write_json(target,row);records.append(row)
            write_json(RESEARCH/(NAME+'_progress.json'),dict(status='recipe_complete',completed_recipes=len(records),total_recipes=6,new_official_test_evaluations=0))
            print('complete',identity,row['metrics']['macro_f1'],flush=True)
    ranking=[];weak=lambda r:float(np.mean([c['f1'] for c in r['metrics']['per_class'] if c['class'] in ['Analysis','Backdoor','DoS','Fuzzers']]))
    for method in METHODS:
        tracks=[];conditions=[]
        for role in ROLES:
            row=next(r for r in records if r['evaluation']==role and r['variant']==method);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json')
            delta=row['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(row)-weak(ref)
            tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_mean_f1=weak(row),weak_delta_f1=wd))
            conditions.append(delta>=(.003 if role=='order_validation' else -.005))
            if role!='group_validation':conditions.append(wd>=.003)
        ranking.append(dict(method=method,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    result=dict(status='complete',study=STUDY,development_recipes=6,new_tree_fits=0,new_decoder_fits=6,ranking=ranking,eligible_methods=[r['method'] for r in ranking if r['eligible_for_separate_seed_confirmation']],
        run_ids=[r['id'] for r in records],plan_sha256=sha256(PLAN),freeze_eligible=False,new_official_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESEARCH/(NAME+'_development.json'),result);write_json(RESEARCH/(NAME+'_progress.json'),dict(status='complete',completed_recipes=6,eligible_methods=result['eligible_methods'],new_official_test_evaluations=0))


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):run()

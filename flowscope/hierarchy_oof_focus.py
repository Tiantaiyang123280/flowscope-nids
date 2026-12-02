"""Training-only decision learning for the fixed robust hierarchy, no test I/O."""
from pathlib import Path
from datetime import datetime,timezone
import os,shutil,time
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from .paths import ROOT,ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .data import load_development,CLASSES
from .modeling import HierarchicalBundle,AdjustedBundle,make_estimator
from .ensembles import fixed_fold_fit,fit_bias
from .hierarchical import weighted_fit
from .prior_robust import stress_scores,PRIORS
from .robust_hierarchy_focus import stage_fit
from .tabm_embedding_focus import prevent_test_files
from .metrics import evaluate

NAME='hierarchy_oof_focus';STUDY='unsw-hierarchy-oof-focus-v1'
PLAN=RESEARCH/(NAME+'_plan.json');FOLDER=ARTIFACTS/'benchmarks'/STUDY
ROLES=['validation','group_validation','order_validation']


def now():return datetime.now(timezone.utc).isoformat()


def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)


def stress_bias(y,p):
    logits=np.log(np.clip(p,1e-12,1));bias=np.zeros(10)
    objective=lambda b:float(np.mean([r['macro_f1'] for r in stress_scores(y,(logits+b).argmax(1))]))-.0001*float(np.square(b).sum())
    initial=objective(bias);best=initial
    for _ in range(3):
        changed=False
        for c in range(1,10):
            old=bias[c];choice=old
            for value in [-2,-1.5,-1,-.6,-.3,0,.3,.6,1,1.5,2]:
                bias[c]=value;score=objective(bias)
                if score>best+1e-7:best=score;choice=value
            bias[c]=choice;changed|=old!=choice
        if not changed:break
    return bias,dict(training_oof_stress_before=initial,training_oof_stress_after=best)


def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for path,digest in plan['source_sha256'].items():assert sha256(ROOT/path)==digest
        return plan
    parent=read_json(RESEARCH/'robust_hierarchy_focus_plan.json')
    assert read_json(RESEARCH/'robust_hierarchy_focus_validation.json')['passed']
    assert read_json(RESEARCH/'robust_hierarchy_final_official_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/hierarchy_oof_focus_runner.py',ROOT/'scripts/run_hierarchy_oof_guard.py',
        ROOT/'flowscope/robust_hierarchy_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/ensembles.py',ROOT/'flowscope/hierarchical.py',ROOT/'flowscope/prior_robust.py',ROOT/'scripts/research_tree_guard.py']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    refs={r:f'robust_hierarchy-v1-{r}-hierarchy-42' for r in ROLES}
    plan=dict(study=STUDY,roles=ROLES,seed=42,development_recipes=6,new_tree_fit_attempts=27,
        base_template_id=parent['base_template_id'],base_template_sha256=sha256(ARTIFACTS/'runs'/parent['base_template_id']/'run.json'),
        base_rounds=77,gate_attack_params=parent['gate_attack_params'],weight_power=.5,mix=.5,source_sha256=hashes,
        reference_ids=refs,reference_record_sha256={v:sha256(ARTIFACTS/'runs'/v/'run.json') for v in refs.values()},
        inner_folds='Threefoldshuffle42insideeachoutertrainingpartition;groupouterusesStratifiedGroupKFoldby42rawfeaturehash,othersStratifiedKFold. Everyheldrowexcludedfromall3headsandpreprocessing.',
        decoder_methods=['ordinary_oof_macro','synthetic_prior_oof_macro'],synthetic_normal_priors=PRIORS,
        prior_grid_source_sha256=sha256(RESEARCH/'prior_robust_predeclaration.json'),
        decoder='3coordinatepasses;classes1..9;grid[-2,-1.5,-1,-.6,-.3,0,.3,.6,1,1.5,2];L2penalty.0001forstress;ordinaryusesexistingfit_biasunchanged. Normalbiasfixed0. Nooutervalidationdecoderfitting.',
        promotion='Sameoneof2methods:orderMacro-F1>=matched+.003;random/group>=matched-.005;weakmeanF1Analysis/Backdoor/DoS/Fuzzers>=matched+.003onrandomandorder.Thenaseparatethreeseedconfirmation;noautomaticofficialtestscoring.',
        budget='27fixedtreefits=3roles*3folds*3heads;4CPUthreads,22GiBprocess-tree,1hour;reusefulloutermodels;0boostingparametersearchtrials.',
        prior_official_test_metric_records=54,exposure='Disclosedpostround2development;allofficialtestfilesblocked.Frozenpriorstudiesunchanged.',
        new_boosting_hyperparameter_trials=0,new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    snapshot=RESEARCH/'code_snapshots/hierarchy-oof-focus-v1-20261108'
    for relative,digest in hashes.items():
        target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.copyfile(ROOT/relative,target)
    write_json(snapshot/'manifest.json',dict(source_sha256=hashes,saved_at=now()));write_json(PLAN,plan);return plan


def run():
    prevent_test_files();plan=seal();template=read_json(ARTIFACTS/'runs'/plan['base_template_id']/'run.json');records=[]
    from . import robust_hierarchy_focus as parent
    original_plan=parent.PLAN;parent.PLAN=PLAN
    try:
        for role in ROLES:
            train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
            if role=='group_validation':
                groups=pd.util.hash_pandas_object(train[schema['features']],index=False).to_numpy()
                folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42).split(train,y,groups))
            else:folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(train,y))
            folder=FOLDER/role;folder.mkdir(parents=True,exist_ok=True);oof=np.zeros((len(train),10));assignment=np.full(len(train),-1,dtype=int);seconds=0.
            for fold,(fit,hold) in enumerate(folds):
                assert not np.intersect1d(fit,hold).size
                if role=='group_validation':assert not np.intersect1d(groups[fit],groups[hold]).size
                place=folder/f'fold{fold}';place.mkdir(parents=True,exist_ok=True)
                split=place/'indices.npz'
                if split.exists():
                    with np.load(split) as saved:np.testing.assert_array_equal(saved['fit'],fit);np.testing.assert_array_equal(saved['hold'],hold)
                else:np.savez_compressed(split,fit=fit,hold=hold,training_source_id=train.id.to_numpy())
                progress('training_hierarchy_oof',outer=role,fold=fold+1,completed_recipes=len(records))
                source={**template,'seed':42,'best_iteration':77,'params':{**template['params'],'n_estimators':77,'n_jobs':4}}
                base,b=stage_fit(place,'base',lambda:fixed_fold_fit(source,train.iloc[fit],y[fit],schema['features']))
                x=base.transform(train.iloc[fit]);attack=y[fit]!=0
                gate,g=stage_fit(place,'gate',lambda:weighted_fit(make_estimator('lightgbm',42,plan['gate_attack_params']),x,attack.astype(int),.5))
                head,h=stage_fit(place,'attack',lambda:weighted_fit(make_estimator('lightgbm',42,plan['gate_attack_params']),x[attack],y[fit][attack]-1,.5))
                model=HierarchicalBundle(base,gate,head,.5,schema['features'],engineered=True)
                p=model.predict_proba(train.iloc[hold][schema['features']]);oof[hold]=p;assignment[hold]=fold;seconds+=sum(r['train_seconds'] for r in [b,g,h])
                np.savez_compressed(place/'held.npz',source_id=train.id.to_numpy()[hold],truth=y[hold],probabilities=p)
            assert (assignment>=0).all();np.savez_compressed(folder/'oof.npz',source_id=train.id.to_numpy(),truth=y,fold=assignment,probabilities=oof)
            ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');base=joblib.load(ref['model_path']);truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
            for method in plan['decoder_methods']:
                marker=folder/(method+'_decoder.json');assert not marker.exists(),'Decoder attempts are not silently repeated.'
                write_json(marker,dict(status='running',started_at=now(),plan_sha256=sha256(PLAN)))
                start=time.perf_counter();bias,detail=(fit_bias(y,oof) if method=='ordinary_oof_macro' else stress_bias(y,oof));fit_seconds=time.perf_counter()-start
                write_json(marker,dict(status='complete',bias=bias.tolist(),detail=detail,fit_seconds=fit_seconds,plan_sha256=sha256(PLAN),oof_sha256=sha256(folder/'oof.npz')))
                meta=dict(study=STUDY,pointwise_input_contract=True,bias_fitted_on='outertrainingOOFonly',probability_semantics='Normalizeddecisionadjustedscores;notindependentlycalibrated',plan_sha256=sha256(PLAN))
                model=AdjustedBundle(base,bias,schema['features'],metadata=meta,engineered=True);p=model.predict_proba(val[schema['features']])
                identity=f'hierarchy_oof-v1-{role}-{method}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists()
                path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,path,compress=3)
                pred=ARTIFACTS/'predictions'/(identity+'.parquet');out=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):out['p_'+c]=p[:,i]
                out.to_parquet(pred,index=False)
                row=dict(id=identity,study=STUDY,model='hierarchy_oof_decision',status='complete',evaluation=role,seed=42,variant=method,metrics=evaluate(truth,p,CLASSES),
                    train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=55,bias=bias.tolist(),train_seconds=seconds+fit_seconds,
                    model_path=str(path),model_sha256=sha256(path),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),
                    official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,sota_status='not_verified',finished_at=now())
                write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    finally:parent.PLAN=original_plan
    ranking=[]
    weak=lambda r:float(np.mean([c['f1'] for c in r['metrics']['per_class'] if c['class'] in ['Analysis','Backdoor','DoS','Fuzzers']]))
    for method in plan['decoder_methods']:
        checks=[];tracks=[]
        for role in ROLES:
            row=next(r for r in records if r['evaluation']==role and r['variant']==method);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json')
            delta=row['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(row)-weak(ref)
            tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_mean_f1=weak(row),weak_delta_f1=wd))
            checks.append(delta>=(.003 if role=='order_validation' else -.005))
            if role!='group_validation':checks.append(wd>=.003)
        ranking.append(dict(method=method,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(checks))))
    result=dict(status='complete',study=STUDY,development_recipes=6,new_tree_fit_attempts=27,run_ids=[r['id'] for r in records],ranking=ranking,
        eligible_methods=[r['method'] for r in ranking if r['eligible_for_separate_seed_confirmation']],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',**{k:v for k,v in result.items() if k not in ['status','new_official_test_evaluations']})

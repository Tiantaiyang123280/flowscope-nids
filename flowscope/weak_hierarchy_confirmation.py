"""Fixed selected weak-only fusion: three tracks, three fitting seeds."""
from pathlib import Path
from datetime import datetime,timezone
import os,shutil,time
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from .paths import ROOT,DATA,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .modeling import HierarchicalBundle,AdjustedBundle,VotingBundle,make_estimator
from .ensembles import fixed_fold_fit
from .hierarchical import weighted_fit
from .robust_hierarchy_focus import stage_fit
from .weak_hierarchy_decoder_focus import fit_decoder
from .tabm_embedding_focus import prevent_test_files
from .metrics import evaluate,paired_bootstrap,paired_feature_group_bootstrap

NAME='weak_hierarchy_confirmation';STUDY='unsw-weak-hierarchy-confirmation-v1'
PLAN=RESEARCH/(NAME+'_plan.json');FOLDER=ARTIFACTS/'benchmarks'/STUDY
ROLES=['validation','group_validation','order_validation'];SEEDS=[42,2025,2026]


def now():return datetime.now(timezone.utc).isoformat()


def progress(status,**kw):
    row={**kw,'status':status,'pid':os.getpid(),'process_created_at':psutil.Process().create_time(),'updated_at':now(),'new_official_test_evaluations':0}
    write_json(RESEARCH/(NAME+'_progress.json'),row);print(status,kw,flush=True)


def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for relative,digest in plan['source_sha256'].items():assert sha256(ROOT/relative)==digest
        return plan
    parent_result=read_json(RESEARCH/'weak_hierarchy_fusion_refinement_development.json')
    audit=read_json(RESEARCH/'weak_hierarchy_fusion_refinement_validation.json')
    assert audit['passed'] and parent_result['primary_confirmation_candidate'] is not None
    selected=parent_result['primary_confirmation_candidate'];assert selected['eligible_for_separate_seed_confirmation']
    kind=selected['kind'];weight=selected['stress_weight']
    seed42={role:f'weak_hierarchy_refine-v1-{role}-{kind}-w{weight}-42' for role in ROLES}
    refs={role:{str(seed):f'robust_hierarchy-v1-{role}-hierarchy-{seed}' for seed in SEEDS} for role in ROLES}
    paths=[Path(__file__),ROOT/'flowscope/weak_hierarchy_confirmation_runner.py',ROOT/'scripts/run_weak_hierarchy_confirmation_guard.py',
        ROOT/'flowscope/weak_hierarchy_decoder_focus.py',ROOT/'flowscope/robust_hierarchy_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',
        ROOT/'flowscope/ensembles.py',ROOT/'flowscope/hierarchical.py',ROOT/'scripts/research_tree_guard.py']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths};parent=read_json(RESEARCH/'robust_hierarchy_focus_plan.json')
    new_ids=[f'weak_hierarchy_confirm-v1-{role}-candidate-{seed}' for role in ROLES for seed in [2025,2026]]+[f'weak_hierarchy_confirm-v1-{role}-{kind}-mean' for role in ROLES for kind in ['candidate','control']]
    plan=dict(study=STUDY,roles=ROLES,seeds=SEEDS,kind=kind,stress_weight=weight,selected_on='Alreadydisclosedcoarse-to-finethreetrackdevelopment;noadditionalrecipechoiceinconfirmation.',
        seed42_run_ids=seed42,reference_ids=refs,new_tree_fit_attempts=54,new_decoder_fits=12,development_recipes=12,allowed_new_ids=new_ids,
        base_template_id=parent['base_template_id'],base_template_sha256=sha256(ARTIFACTS/'runs'/parent['base_template_id']/'run.json'),base_rounds=77,gate_attack_params=parent['gate_attack_params'],weight_power=.5,mix=.5,
        source_record_sha256={identity:sha256(ARTIFACTS/'runs'/identity/'run.json') for identity in list(seed42.values())+[i for r in refs.values() for i in r.values()]},
        parent_plan_sha256=sha256(RESEARCH/'weak_hierarchy_fusion_refinement_plan.json'),parent_audit_sha256=sha256(RESEARCH/'weak_hierarchy_fusion_refinement_validation.json'),
        source_sha256=hashes,official_train_sha256=sha256(DATA/'processed/unsw-nb15/official_train.parquet'),
        fold_scope='Forseeds2025/2026,threefoldshuffledOOFinsideeachoutertrain. Grouptrackgroups42rawfields;othertracksstratified. Reuseverifiedseed42OOFandall9fullouterhierarchycontrols.',
        promotion='Predeclaredoriginalmacro/weakgatesmustholdforboththreeindividualseedmetricmeansandthree-seedprobabilitymeans:orderMacro>=matched+.003;random/group>=matched-.005;weak4meanF1>=matched+.003onrandomandorder.AlltrackindividualcandidateMacroseedstd<=.01.Onlythenseparatefulltrainingreview.',
        primary='EqualprobabilitymeanofALL3seeds,separatelyoneachtrack;donotreplacewithbestseedormeanofscalarF1.',
        cost_scope='54newfixedfoldtreefits+12trainOOFdecoderfits;6newseedmodels+3candidatemeans+3matchedcontrolmeans. Previouslytrained9outercontrolsandseed42candidatearenotrefitted.',
        budget='1hourfromthisplan_timestamp,22GiBprocess-tree,4CPUthreads;0newboostinghyperparametersearchtrials;incompleteattemptsretained.',
        prior_official_test_metric_records=54,new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    snapshot=RESEARCH/'code_snapshots/weak-hierarchy-confirmation-v1-20261108'
    for relative,digest in hashes.items():
        target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.copyfile(ROOT/relative,target)
    write_json(snapshot/'manifest.json',dict(source_sha256=hashes,saved_at=now()));write_json(PLAN,plan);return plan


def build_oof(role,seed,train,schema,template,plan):
    folder=FOLDER/role/str(seed);folder.mkdir(parents=True,exist_ok=True);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    groups=pd.util.hash_pandas_object(train[schema['features']],index=False).to_numpy()
    splitter=StratifiedGroupKFold(3,shuffle=True,random_state=seed) if role=='group_validation' else StratifiedKFold(3,shuffle=True,random_state=seed)
    folds=splitter.split(train,y,groups) if role=='group_validation' else splitter.split(train,y)
    oof=np.zeros((len(train),10));assignment=np.full(len(train),-1,dtype=int);seconds=0.
    for f,(fit,hold) in enumerate(folds):
        if role=='group_validation':assert not np.intersect1d(groups[fit],groups[hold]).size
        place=folder/f'fold{f}';place.mkdir(exist_ok=True);split=place/'indices.npz'
        if split.exists():
            with np.load(split) as old:np.testing.assert_array_equal(old['fit'],fit);np.testing.assert_array_equal(old['hold'],hold)
        else:np.savez_compressed(split,fit=fit,hold=hold,source_id=train.id.to_numpy())
        progress('training_confirmation_oof',outer=role,seed=seed,fold=f+1)
        source={**template,'seed':seed,'best_iteration':77,'params':{**template['params'],'n_estimators':77,'n_jobs':4}}
        base,b=stage_fit(place,'base',lambda:fixed_fold_fit(source,train.iloc[fit],y[fit],schema['features']))
        x=base.transform(train.iloc[fit]);attack=y[fit]!=0
        gate,g=stage_fit(place,'gate',lambda:weighted_fit(make_estimator('lightgbm',seed,plan['gate_attack_params']),x,attack.astype(int),.5))
        head,h=stage_fit(place,'attack',lambda:weighted_fit(make_estimator('lightgbm',seed,plan['gate_attack_params']),x[attack],y[fit][attack]-1,.5))
        model=HierarchicalBundle(base,gate,head,.5,schema['features'],engineered=True);p=model.predict_proba(train.iloc[hold][schema['features']])
        oof[hold]=p;assignment[hold]=f;seconds+=sum(r['train_seconds'] for r in [b,g,h])
        np.savez_compressed(place/'held.npz',source_id=train.id.to_numpy()[hold],truth=y[hold],probabilities=p)
    assert (assignment>=0).all();bank=folder/'oof.npz';np.savez_compressed(bank,source_id=train.id.to_numpy(),truth=y,fold=assignment,probabilities=oof)
    biases=[]
    for method in ['ordinary_weak4','synthetic_prior_weak4']:
        marker=folder/(method+'_fit.json');old=read_json(marker)
        if old:
            assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN) and old['oof_sha256']==sha256(bank);bias=np.asarray(old['bias'])
        else:
            write_json(marker,dict(status='running',started_at=now(),plan_sha256=sha256(PLAN)));start=time.perf_counter()
            bias,detail=fit_decoder(y,oof,method=='synthetic_prior_weak4');elapsed=time.perf_counter()-start;seconds+=elapsed
            write_json(marker,dict(status='complete',bias=bias.tolist(),detail=detail,fit_seconds=elapsed,oof_sha256=sha256(bank),plan_sha256=sha256(PLAN)))
        biases.append(bias)
    return biases,seconds


def publish(identity,model,role,seed,variant,train,val,seconds,source_ids):
    target=ARTIFACTS/'runs'/identity/'run.json';assert not target.exists(),'No duplicate confirmation scoring.'
    p=model.predict_proba(val[model.raw_features]);truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,path,compress=3)
    np.testing.assert_allclose(joblib.load(path).predict_proba(val[model.raw_features].iloc[:131].iloc[::-1]),p[:131][::-1],rtol=1e-10,atol=1e-12)
    out=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
    for i,c in enumerate(CLASSES):out['p_'+c]=p[:,i]
    pred=ARTIFACTS/'predictions'/(identity+'.parquet');out.to_parquet(pred,index=False)
    row=dict(id=identity,study=STUDY,model='weak_hierarchy_seed_mean' if seed is None else 'weak_hierarchy_confirmed',status='complete',evaluation=role,seed=seed,variant=variant,
        metrics=evaluate(truth,p,CLASSES),train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=55,train_seconds=seconds,
        model_path=str(path),model_sha256=sha256(path),prediction_path=str(pred),prediction_sha256=sha256(pred),source_run_ids=source_ids,plan_sha256=sha256(PLAN),
        official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,sota_status='not_verified',finished_at=now())
    write_json(target,row);print('published',identity,row['metrics']['macro_f1'],flush=True);return row


def run():
    prevent_test_files();plan=seal();assert sha256(ARTIFACTS/'runs'/plan['base_template_id']/'run.json')==plan['base_template_sha256'];template=read_json(ARTIFACTS/'runs'/plan['base_template_id']/'run.json');records=[];tracks={};comparisons=[]
    for identity,digest in plan['source_record_sha256'].items():assert sha256(ARTIFACTS/'runs'/identity/'run.json')==digest
    assert sha256(DATA/'processed/unsw-nb15/official_train.parquet')==plan['official_train_sha256']
    from . import robust_hierarchy_focus as parent
    original=parent.PLAN;parent.PLAN=PLAN
    try:
        for role in ROLES:
            train,val,schema=load_development(role);candidate_rows=[];control_rows=[];models=[];controls=[]
            for seed in SEEDS:
                ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role][str(seed)]/'run.json');assert sha256(ref['model_path'])==ref['model_sha256']
                base=joblib.load(ref['model_path']);controls.append(base);control_rows.append(ref)
                if seed==42:
                    row=read_json(ARTIFACTS/'runs'/plan['seed42_run_ids'][role]/'run.json');assert sha256(row['model_path'])==row['model_sha256'];model=joblib.load(row['model_path'])
                else:
                    biases,seconds=build_oof(role,seed,train,schema,template,plan);weight=plan['stress_weight']
                    meta=dict(study=STUDY,pointwise_input_contract=True,seed=seed,plan_sha256=sha256(PLAN))
                    if plan['kind']=='geometric':model=AdjustedBundle(base,(1-weight)*biases[0]+weight*biases[1],schema['features'],metadata=meta,engineered=True)
                    else:model=VotingBundle([AdjustedBundle(base,biases[0],schema['features']),AdjustedBundle(base,biases[1],schema['features'])],schema['features'],weights=[1-weight,weight],metadata=meta,engineered=True)
                    row=publish(f'weak_hierarchy_confirm-v1-{role}-candidate-{seed}',model,role,seed,'candidate',train,val,seconds,[ref['id']]);records.append(row)
                models.append(model);candidate_rows.append(row)
            mean_records={}
            for kind,members,rows in [('candidate',models,candidate_rows),('control',controls,control_rows)]:
                model=VotingBundle(members,schema['features'],metadata=dict(study=STUDY,pointwise_input_contract=True,plan_sha256=sha256(PLAN),seeds=SEEDS),engineered=True)
                row=publish(f'weak_hierarchy_confirm-v1-{role}-{kind}-mean',model,role,None,kind+'_mean',train,val,sum(r.get('train_seconds',0) for r in rows),[r['id'] for r in rows]);records.append(row);mean_records[kind]=row
            weak=lambda r:float(np.mean([c['f1'] for c in r['metrics']['per_class'] if c['class'] in ['Analysis','Backdoor','DoS','Fuzzers']]))
            tracks[role]={}
            for kind,rows in [('candidate',candidate_rows),('control',control_rows)]:
                values=[r['metrics']['macro_f1'] for r in rows];tracks[role][kind]=dict(run_ids=[r['id'] for r in rows],seed_macro_f1=values,seed_weak_mean_f1=[weak(r) for r in rows],mean_macro_f1=float(np.mean(values)),sample_std_macro_f1=float(np.std(values,ddof=1)),mean_weak_f1=float(np.mean([weak(r) for r in rows])),primary_probability_mean_macro_f1=mean_records[kind]['metrics']['macro_f1'],primary_probability_mean_weak_f1=weak(mean_records[kind]),primary_run_id=mean_records[kind]['id'])
            a=pd.read_parquet(mean_records['candidate']['prediction_path']);b=pd.read_parquet(mean_records['control']['prediction_path']);groups=pd.util.hash_pandas_object(val[schema['features']],index=False).to_numpy()
            comparisons.append(dict(role=role,paired_rows=paired_bootstrap(a.truth,a.prediction,b.prediction,CLASSES),paired_feature_groups=paired_feature_group_bootstrap(a.truth,a.prediction,b.prediction,groups,CLASSES)))
    finally:parent.PLAN=original
    conditions=[]
    for role,t in tracks.items():
        candidate,control=t['candidate'],t['control'];margin=.003 if role=='order_validation' else -.005
        for prefix in ['mean','primary_probability_mean']:
            conditions.append(candidate[prefix+'_macro_f1']>=control[prefix+'_macro_f1']+margin)
            if role!='group_validation':
                weak_key='mean_weak_f1' if prefix=='mean' else 'primary_probability_mean_weak_f1'
                conditions.append(candidate[weak_key]>=control[weak_key]+.003)
        conditions.append(candidate['sample_std_macro_f1']<=.01)
    assert len(records)==12 and set(r['id'] for r in records)==set(plan['allowed_new_ids'])
    result=dict(status='complete',study=STUDY,new_tree_fit_attempts=54,new_decoder_fits=12,new_development_recipes=12,run_ids=[r['id'] for r in records],tracks=tracks,comparisons=comparisons,
        eligible_for_full_training_review=bool(all(conditions)),freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',eligible_for_full_training_review=result['eligible_for_full_training_review'],new_development_recipes=12)

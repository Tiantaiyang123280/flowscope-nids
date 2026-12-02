"""Fixed50%causal confirmation on an unseen outer group split and source seeds."""
from pathlib import Path
from dataclasses import dataclass,field
from datetime import datetime,timezone
import os,time,shutil
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from .paths import ROOT,RESEARCH,ARTIFACTS,resolve_record_path
from .data import load_development,CLASSES
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .sequence_context import training_features,sequence_features,CausalSequenceBundle
from .tabm_embedding_focus import weak_f1,prevent_test_files

NAME='sequence_confirmation'
STUDY='sequence-unsw-confirmation-v1'
PLAN=RESEARCH/(NAME+'_plan.json')
FOLDER=ARTIFACTS/'benchmarks'/STUDY
CASES=[('group42','group_validation',42),('seed2025','validation',2025),('seed2026','validation',2026)]


def now():return datetime.now(timezone.utc).isoformat()


def progress(status,**values):
    record={**values,'status':status,'pid':os.getpid(),'process_created_at':psutil.Process().create_time(),
        'updated_at':now(),'new_official_test_evaluations':0}
    write_json(RESEARCH/(NAME+'_progress.json'),record);print(status,values,flush=True)


def reference_record(case):
    identity='nonlinear_group_probe-v1-group_validation-stack-42' if case=='group42' else f'nonlinear_seed_focus-v1-validation-stack-{case[4:]}'
    row=read_json(ARTIFACTS/'runs'/identity/'run.json');assert row['status']=='complete'
    for category in ['model','prediction']:assert sha256(row[category+'_path'])==row[category+'_sha256']
    return row


def prepare_case(case,role,seed):
    train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
    truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
    source=ARTIFACTS/'benchmarks'/('unsw-standard-oof-bank-v1/group_validation' if case=='group42' else 'unsw-nonlinear-seed-focus-v1/'+str(seed))
    fold_assignment=np.full(len(train),-1,dtype=np.int64);oof=np.zeros((len(train),3,10));full=[];paths=[];hashes=[];receipts=[]
    with np.load(source/'folds.npz') as split:
        np.testing.assert_array_equal(split['source_id'],train.id);np.testing.assert_array_equal(split['truth'],y)
        for fold,(fit,hold) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(train,y)):
            np.testing.assert_array_equal(split[f'fit{fold}'],fit);np.testing.assert_array_equal(split[f'hold{fold}'],hold)
            fold_assignment[hold]=fold
    for m in range(3):
        for fold in range(3):
            place=source/f'source{m}/fold{fold}';row=read_json(place/'fit.json')
            assert row['status']=='complete' and sha256(place/'model.joblib')==row['model_sha256'] and sha256(place/'held.npz')==row['predictions_sha256']
            with np.load(place/'held.npz') as saved:
                held=saved['held_indices'];np.testing.assert_array_equal(held,np.flatnonzero(fold_assignment==fold))
                np.testing.assert_array_equal(saved['source_id'],train.id.to_numpy()[held]);np.testing.assert_array_equal(saved['truth'],y[held])
                oof[held,m]=saved['probabilities']
            receipts.append(dict(path=str(place/'fit.json'),sha256=sha256(place/'fit.json')))
        place=source/f'source{m}/full';row=read_json(place/'fit.json')
        assert row['status']=='complete' and sha256(place/'model.joblib')==row['model_sha256'] and sha256(place/'validation.npz')==row['predictions_sha256']
        with np.load(place/'validation.npz') as saved:
            np.testing.assert_array_equal(saved['source_id'],val.id);np.testing.assert_array_equal(saved['truth'],truth);full.append(saved['probabilities'].copy())
        paths.append(str(place/'model.joblib'));hashes.append(row['model_sha256']);receipts.append(dict(path=str(place/'fit.json'),sha256=sha256(place/'fit.json')))
    assert not np.intersect1d(train.id,val.id).size
    np.testing.assert_allclose(oof.sum(2),1,atol=1e-6,rtol=0)
    x=np.log(np.clip(oof,1e-8,1)).reshape(len(train),30).astype(np.float32)
    vx=np.log(np.clip(np.stack(full,axis=1),1e-8,1)).reshape(len(val),30).astype(np.float32)
    folder=FOLDER/case;folder.mkdir(parents=True,exist_ok=True);path=folder/'inputs.npz'
    values=dict(training_source_id=train.id.to_numpy(),validation_source_id=val.id.to_numpy(),training_truth=y,
        validation_truth=truth,training_log_probabilities=x,validation_log_probabilities=vx,fold_assignment=fold_assignment)
    if path.exists():
        with np.load(path) as saved:
            for key,value in values.items():np.testing.assert_array_equal(saved[key],value)
    else:np.savez_compressed(path,**values)
    ref=reference_record(case)
    identity=dict(case=case,outer_role=role,seed=seed,input_sha256=sha256(path),source_paths=paths,source_sha256=hashes,
        source_folds_sha256=sha256(source/'folds.npz'),source_fit_receipts=receipts,
        reference_id=ref['id'],reference_model_sha256=ref['model_sha256'],reference_prediction_sha256=ref['prediction_sha256'],
        training_rows=len(train),validation_rows=len(val),new_source_model_fits=0)
    receipt=folder/'inputs.json'
    if receipt.exists():assert read_json(receipt)==identity
    else:write_json(receipt,identity)
    return identity


def seal():
    audit=read_json(RESEARCH/'sequence_causal_focus_validation.json')
    assert audit['passed'] and audit['eligible_weights']==[.5] and audit['complete_model_replays']==16
    cases=[prepare_case(*case) for case in CASES]
    files=[Path(__file__),ROOT/'flowscope/sequence_confirmation_runner.py',ROOT/'scripts/run_sequence_confirmation_guard.py',
        ROOT/'flowscope/sequence_context.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'scripts/research_tree_guard.py']
    source={str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in files}
    plan=dict(study=STUDY,cases=cases,maximum_meta_fits=6,new_source_model_fits=0,boosting_trials_added=0,
        parameters=dict(window=16,C=1.,solver='lbfgs',max_iter=200,tol=1e-5,weight_power=.25,blend_weight=.5),
        recipes='Sixfixedheads:own30vsfold-isolatedcausal60ineachcase,eachblended50%withfixedsame-recipepointwisereference. Plus two predeclared3seedprobabilitymeans on fixed random-developmentrows.',
        reused_seed42_ids=['sequence_causal-v1-validation-own-w0.5-42','sequence_causal-v1-validation-causal16-w0.5-42'],
        primary='Equal probability mean of seeds42/2025/2026causalmodels;also report mean and sample std of individual seedMacro-F1.',
        confirmation_gate='groupcausal>=.6580535179215495 andgroupMacro gain>=.003 /weakmeanF1gain>=.01overmatchedowncontrol;all3randomseedcausalMacro gains>0overowncontrols;randommean>=same-seedreferenceMacro mean+.003 andsamplestd<=.015.',
        scope='Ordered-file-context development confirmation. Original CSV order is not proven time; published same-protocol global ceiling remains unqualified. No automatic test freeze.',
        source_sha256=source,parent_independent_audit_sha256=sha256(RESEARCH/'sequence_causal_focus_validation.json'),
        resource_budget='4CPUthreads,22GiBprocess-tree,6linearheads max200solveriterations,45minutecampaign.',
        new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    if PLAN.exists():assert all(read_json(PLAN).get(k)==v for k,v in plan.items() if k!='declared_at')
    else:
        snapshot=RESEARCH/'code_snapshots/sequence-confirmation-v1-20261108'
        for relative,digest in source.items():
            p=snapshot/relative;p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():assert sha256(p)==digest
            else:shutil.copyfile(ROOT/relative,p)
        write_json(snapshot/'manifest.json',dict(source_sha256=source,saved_at=now()));write_json(PLAN,plan)
    return read_json(PLAN)


@dataclass
class CausalSeedMeanBundle:
    member_paths:list
    member_sha256:list
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if not k.startswith('_cached')}

    def predict_proba(self,frame):
        if not hasattr(self,'_cached_members'):
            for path,digest in zip(self.member_paths,self.member_sha256):assert sha256(resolve_record_path(path))==digest
            self._cached_members=[joblib.load(resolve_record_path(p)) for p in self.member_paths]
        return np.mean([member.predict_proba(frame) for member in self._cached_members],axis=0)


def publish(identity,bundle,probability,role,seed,variant,train,val,extra):
    path=ARTIFACTS/'runs'/identity/'run.json';old=read_json(path)
    if old:
        assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN)
        for category in ['model','prediction']:assert sha256(old[category+'_path'])==old[category+'_sha256']
        return old
    model=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(bundle,model,compress=3)
    order=np.argsort(val.id.to_numpy(),kind='stable')
    np.testing.assert_allclose(joblib.load(model).predict_proba(val.iloc[order[:65]][bundle.raw_features]),probability[order[:65]],rtol=2e-5,atol=2e-6)
    truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
    frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=probability.argmax(1),confidence=probability.max(1)))
    for i,c in enumerate(CLASSES):frame['p_'+c]=probability[:,i]
    pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame.to_parquet(pred,index=False)
    row=dict(id=identity,model='causal_sequence_seed_mean' if 'mean' in variant else 'causal_sequence_meta',study=STUDY,
        status='complete',seed=seed,evaluation='ordered_file_'+role,development_role=role,variant=variant,meta_weight=.5,
        metrics=evaluate(truth,probability,CLASSES),train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=60 if 'causal' in variant else 30,
        model_path=str(model),model_sha256=sha256(model),prediction_path=str(pred),prediction_sha256=sha256(pred),
        plan_sha256=sha256(PLAN),ordered_context_protocol='causal' in variant,new_official_test_evaluations=0,
        official_test_opened_in_this_campaign=False,sota_status='ordered_input_protocol_not_qualified',finished_at=now(),**extra)
    write_json(path,row);return row


def run():
    prevent_test_files();plan=seal();records=[];by_case={}
    for case,role,seed in CASES:
        meta=read_json(FOLDER/case/'inputs.json');assert sha256(FOLDER/case/'inputs.npz')==meta['input_sha256']
        train,val,schema=load_development(role)
        with np.load(FOLDER/case/'inputs.npz') as saved:
            x,vx,y,fold=[saved[k].copy() for k in ['training_log_probabilities','validation_log_probabilities','training_truth','fold_assignment']]
        order=np.argsort(val.id.to_numpy(),kind='stable');ref=reference_record(case)
        saved_ref=pd.read_parquet(ref['prediction_path']);np.testing.assert_array_equal(saved_ref.source_id,val.id)
        base=saved_ref[['p_'+c for c in CLASSES]].to_numpy()
        by_case[case]={}
        for variant in ['own','causal16']:
            folder=FOLDER/case/variant;folder.mkdir(parents=True,exist_ok=True);fitted=read_json(folder/'fit.json')
            if fitted:
                assert fitted['status']=='complete' and fitted['plan_sha256']==sha256(PLAN) and sha256(folder/'fit.joblib')==fitted['fit_sha256']
                model=joblib.load(folder/'fit.joblib');classifier,scaler=model['classifier'],model['standardizer']
            else:
                if (folder/'fit_status.json').exists():raise RuntimeError('Incomplete confirmation fits cannot restart silently.')
                write_json(folder/'fit_status.json',dict(status='running',started_at=now(),plan_sha256=sha256(PLAN)))
                progress('training_confirmation_head',case=case,outer=role,seed=seed,variant=variant)
                features=training_features(x,train.id.to_numpy(),fold,variant=='causal16');scaler=StandardScaler().fit(features)
                counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts))**.25;weights/=weights[y].mean()
                classifier=LogisticRegression(C=1.,solver='lbfgs',max_iter=200,tol=1e-5,random_state=seed)
                start=time.perf_counter()
                with threadpool_limits(limits=4):classifier.fit(scaler.transform(features),y,sample_weight=weights[y])
                joblib.dump(dict(classifier=classifier,standardizer=scaler),folder/'fit.joblib',compress=3)
                fitted=dict(status='complete',case=case,variant=variant,seed=seed,train_seconds=time.perf_counter()-start,
                    solver_iterations=classifier.n_iter_.tolist(),fit_sha256=sha256(folder/'fit.joblib'),plan_sha256=sha256(PLAN))
                write_json(folder/'fit.json',fitted);write_json(folder/'fit_status.json',dict(status='complete',finished_at=now()))
            sorted_meta=classifier.predict_proba(scaler.transform(sequence_features(vx[order],variant=='causal16')))
            probability=np.empty_like(sorted_meta);probability[order]=sorted_meta;probability=.5*base+.5*probability
            bundle=CausalSequenceBundle(classifier,scaler,meta['source_paths'],meta['source_sha256'],schema['features'],variant=='causal16',
                ref['model_path'],ref['model_sha256'],.5,metadata=dict(study=STUDY,case=case,requires_ordered_batch=variant=='causal16',
                context_window=16 if variant=='causal16' else 0,context_reset='call_start',plan_sha256=sha256(PLAN)))
            record=publish(f'sequence_confirm-v1-{case}-{variant}-{seed}',bundle,probability,role,seed,variant,train,val,dict(train_seconds=fitted['train_seconds']))
            records.append(record);by_case[case][variant]=record;progress('recipe_complete',case=case,variant=variant,completed_recipes=len(records),macro_f1=record['metrics']['macro_f1'])
    train,val,schema=load_development('validation');seed_records={}
    for variant in ['own','causal16']:
        member=[read_json(ARTIFACTS/'runs'/f'sequence_causal-v1-validation-{variant}-w0.5-42'/'run.json'),by_case['seed2025'][variant],by_case['seed2026'][variant]]
        seed_records[variant]=member
        mean=np.mean([pd.read_parquet(r['prediction_path'])[['p_'+c for c in CLASSES]].to_numpy() for r in member],axis=0)
        bundle=CausalSeedMeanBundle([r['model_path'] for r in member],[r['model_sha256'] for r in member],schema['features'],
            metadata=dict(study=STUDY,seeds=[42,2025,2026],requires_ordered_batch=variant=='causal16',context_window=16 if variant=='causal16' else 0,plan_sha256=sha256(PLAN)))
        records.append(publish(f'sequence_confirm-v1-validation-{variant}-mean',bundle,mean,'validation',42,variant+'_mean',train,val,dict(seeds=[42,2025,2026])))
    candidate=seed_records['causal16'];control=seed_records['own'];group=by_case['group42']
    ref_ids=['nonlinear_stack_focus-v1-validation-raw_scores-m1.0-42','nonlinear_seed_focus-v1-validation-stack-2025','nonlinear_seed_focus-v1-validation-stack-2026']
    ref_mean=float(np.mean([read_json(ARTIFACTS/'runs'/identity/'run.json')['metrics']['macro_f1'] for identity in ref_ids]))
    values=[r['metrics']['macro_f1'] for r in candidate]
    eligible=bool(group['causal16']['metrics']['macro_f1']>=.6580535179215495 and
        group['causal16']['metrics']['macro_f1']>=group['own']['metrics']['macro_f1']+.003 and
        weak_f1(group['causal16']['metrics'])>=weak_f1(group['own']['metrics'])+.01 and
        all(a['metrics']['macro_f1']>b['metrics']['macro_f1'] for a,b in zip(candidate,control)) and
        np.mean(values)>=ref_mean+.003 and np.std(values,ddof=1)<=.015)
    result=dict(status='complete',study=STUDY,new_meta_fits=6,new_development_recipes=8,source_model_fits=0,
        run_ids=[r['id'] for r in records],candidate_seed_macro_f1=values,seed_mean_macro_f1=float(np.mean(values)),
        seed_sample_std_macro_f1=float(np.std(values,ddof=1)),reference_seed_mean_macro_f1=ref_mean,
        group_causal_macro_f1=group['causal16']['metrics']['macro_f1'],group_own_macro_f1=group['own']['metrics']['macro_f1'],
        primary_seed_mean_run_id='sequence_confirm-v1-validation-causal16-mean',
        primary_probability_mean_macro_f1=records[-1]['metrics']['macro_f1'],
        eligible_for_protocol_and_final_training_review=eligible,freeze_eligible=False,sota_claim_allowed=False,
        new_official_test_evaluations=0,plan_sha256=sha256(PLAN))
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',**{k:v for k,v in result.items() if k!='status'});return result

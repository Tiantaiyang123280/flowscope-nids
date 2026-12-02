"""Fixed causal-neighbor screen on official-training development sequences.

This is a separately named ordered-input development protocol. Pointwise study
scores and official-test records are not changed by these experiments.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from .paths import ROOT,RESEARCH,ARTIFACTS,resolve_record_path
from .io import read_json,write_json,sha256
from .data import CLASSES
from .metrics import evaluate
from .meta_resampling import read_source_bank
from .sequence_context import training_features,sequence_features,CausalSequenceBundle,WINDOW
from .tabm_embedding_focus import reference,weak_f1,prevent_test_files

NAME='sequence_causal_focus'
STUDY='sequence-unsw-causal-focus-v1'
PLAN=RESEARCH/(NAME+'_plan.json')
FOLDER=ARTIFACTS/'benchmarks'/STUDY
ROLES=['validation','order_validation']
MIXES=[.1,.25,.5,1.]


def now():return datetime.now(timezone.utc).isoformat()


def progress(status,**values):
    value=dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),
        new_official_test_evaluations=0,**values)
    write_json(RESEARCH/(NAME+'_progress.json'),value);print(status,values,flush=True)


def input_bank(role):
    train,val,schema,y,truth,x,vx,identity=read_source_bank(role)
    assignment=np.full(len(train),-1,dtype=np.int64)
    for fold,(_,hold) in enumerate(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(x,y)):assignment[hold]=fold
    if role=='order_validation':
        original=ARTIFACTS/'benchmarks/unsw-standard-oof-bank-v1/order_validation/folds.npz'
        with np.load(original) as saved:
            np.testing.assert_array_equal(saved['source_id'],train.id)
            for fold in range(3):np.testing.assert_array_equal(saved[f'hold{fold}'],np.flatnonzero(assignment==fold))
    cache=FOLDER/role/'source_inputs.npz'
    if cache.exists():
        receipt=read_json(FOLDER/role/'source_inputs.json');assert sha256(cache)==receipt['input_sha256']
        assert identity==receipt['source_identity']
        with np.load(cache) as saved:
            for key,value in dict(training_source_id=train.id.to_numpy(),validation_source_id=val.id.to_numpy(),
                training_truth=y,validation_truth=truth,training_log_probabilities=x,validation_log_probabilities=vx,
                fold_assignment=assignment).items():np.testing.assert_array_equal(saved[key],value)
    return train,val,schema,y,truth,x,vx,identity,assignment


def seal():
    proof=read_json(RESEARCH/'sequence_context_source_preflight_20261108.json')
    assert proof['passed'] and proof['new_source_model_fits']==0
    files=[Path(__file__),ROOT/'flowscope/sequence_context.py',ROOT/'flowscope/sequence_causal_focus_runner.py',ROOT/'scripts/run_sequence_causal_guard.py',
        ROOT/'flowscope/meta_resampling.py',ROOT/'flowscope/ensembles.py',ROOT/'flowscope/standard_oof_bank.py',
        ROOT/'flowscope/context_stack_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',
        ROOT/'scripts/research_tree_guard.py',ROOT/'requirements.lock.txt']
    sources={str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in files}
    plan=dict(study=STUDY,outer_roles=ROLES,variants=['own','causal16'],meta_weights=MIXES,maximum_meta_fits=4,
        main_development_recipes=16,permutation_diagnostics=2,new_source_model_fits=0,boosting_trials_added=0,
        inputs='Only fixed30logprobability features from previously audited three-source OOF banks. Causal variant adds30logmeanprobability features from the preceding16records. No truth/row-ID value enters model features.',
        training_isolation='Construct each training context strictly within its own held-out OOF fold, ordered by source-file position. Never mix different-fold OOF predictions into a target context; all context-source predictions exclude that heldfold labels.',
        ordering='Development inputs are ordered by original source-file position solely as sequence metadata; output scores are restored to original source_id alignment. CSV order is not established capture time.',
        deployment_contract='predict_proba uses submitted row order and resets at call start; only previous16records are used. No timestamps, IDs or labels are read by the bundle. Full-file inference must preserve overlap across chunks before production promotion.',
        controls='Own30features vs same4CPUthreads linearhead on60causalfeatures; frozen uniform first-record context. Also evaluate fixed seed2026permuted validation sequence for causal standalone only.',
        parameters=dict(C=1.,solver='lbfgs',max_iter=200,tol=1e-5,weight_power=.25,window=WINDOW,seed=42),
        preprocessing='StandardScaler fitted only on outer-training OOF features; no resampling and no validation fitting.',
        reference='Same-role nonlinear_stack_focus-v1-{role}-raw_scores-m1.0-42, fixed before new fits.',
        selection='Same causal blend weight must improve its own-only matched control byMacro-F1>=.003 andweakmeanF1>=.01 onBOTHroles; additionally random>=.701122110236969 andorder>=.5688788218057896. Then separately register grouped/seed and protocol confirmation. No automatic official-test evaluation or SOTA claim.',
        resource_budget='4CPUthreads,22GiBprocess-tree,4linearheads each max200solveriterations;45minute campaign. Existing nativeTabM recovery is separate and retains its own resource ledger.',
        source_sha256=sources,source_bank_preflight_sha256=sha256(RESEARCH/'sequence_context_source_preflight_20261108.json'),
        causal_tests_sha256=sha256(RESEARCH/'sequence_context_preflight_tests_20261108.xml'),
        new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    if PLAN.exists():assert all(read_json(PLAN).get(k)==v for k,v in plan.items() if k!='declared_at')
    else:
        snapshot=RESEARCH/'code_snapshots/sequence-causal-focus-v1-20261108'
        for relative,digest in sources.items():
            target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha256(target)==digest
            else:shutil.copyfile(ROOT/relative,target)
        write_json(snapshot/'manifest.json',dict(source_sha256=sources,saved_at=now()))
        write_json(PLAN,plan)
    return read_json(PLAN)


def run():
    prevent_test_files();plan=seal();records=[];diagnostics=[]
    for role in ROLES:
        train,val,schema,y,truth,x,vx,identity,assignment=input_bank(role)
        train_ids=train.id.to_numpy();order=np.argsort(val.id.to_numpy(),kind='stable')
        ref=reference(role);saved=pd.read_parquet(resolve_record_path(ref['prediction_path']))
        np.testing.assert_array_equal(saved.source_id,val.id);base=saved[['p_'+c for c in CLASSES]].to_numpy()
        for method in ['own','causal16']:
            folder=FOLDER/role/method;folder.mkdir(parents=True,exist_ok=True);state=read_json(folder/'fit.json')
            if state:
                assert state['status']=='complete' and state['plan_sha256']==sha256(PLAN)
                assert sha256(folder/'fit.joblib')==state['fit_sha256']
                fitted=joblib.load(folder/'fit.joblib');classifier,scaler=fitted['classifier'],fitted['standardizer']
            else:
                if (folder/'fit_status.json').exists():raise RuntimeError('An incomplete causal head must not silently restart.')
                write_json(folder/'fit_status.json',dict(status='running',pid=os.getpid(),started_at=now(),plan_sha256=sha256(PLAN)))
                progress('training_linear_head',outer=role,variant=method,completed_recipes=len(records))
                features=training_features(x,train_ids,assignment,method=='causal16')
                np.savez_compressed(folder/'training_contract.npz',source_id=train_ids,truth=y,fold_assignment=assignment)
                scaler=StandardScaler().fit(features);counts=np.bincount(y,minlength=10)
                weights=(len(y)/(10*counts))**.25;weights/=weights[y].mean()
                classifier=LogisticRegression(C=1.,solver='lbfgs',max_iter=200,tol=1e-5,random_state=42)
                start=time.perf_counter()
                with threadpool_limits(limits=4):classifier.fit(scaler.transform(features),y,sample_weight=weights[y])
                seconds=time.perf_counter()-start
                joblib.dump(dict(classifier=classifier,standardizer=scaler),folder/'fit.joblib',compress=3)
                state=dict(status='complete',outer=role,variant=method,feature_count=features.shape[1],train_seconds=seconds,
                    train_rows=len(train),solver_iterations=classifier.n_iter_.tolist(),source_identity=identity,
                    training_contract_sha256=sha256(folder/'training_contract.npz'),fit_sha256=sha256(folder/'fit.joblib'),
                    plan_sha256=sha256(PLAN),finished_at=now())
                write_json(folder/'fit.json',state);write_json(folder/'fit_status.json',dict(status='complete',finished_at=now()))
            sorted_probability=classifier.predict_proba(scaler.transform(sequence_features(vx[order],method=='causal16')))
            meta=np.empty_like(sorted_probability);meta[order]=sorted_probability
            for weight in MIXES:
                run_id=f'sequence_causal-v1-{role}-{method}-w{weight}-42';path=ARTIFACTS/'runs'/run_id/'run.json'
                old=read_json(path)
                if old:
                    assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN)
                    for category in ['model','prediction']:assert sha256(old[category+'_path'])==old[category+'_sha256']
                    records.append(old);continue
                p=(1-weight)*base+weight*meta
                bundle=CausalSequenceBundle(classifier,scaler,identity['source_paths'],identity['source_model_sha256'],schema['features'],
                    method=='causal16',ref['model_path'],ref['model_sha256'],weight,metadata=dict(
                        study=STUDY,outer=role,variant=method,requires_ordered_batch=method=='causal16',context_window=16 if method=='causal16' else 0,
                        context_reset='call_start',input_order='submitted sequence order; no ID value feature',plan_sha256=sha256(PLAN),
                        probability_semantics='class-weighted meta scores; calibration not established'))
                model=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model,compress=3)
                # Prefix invariance: future records cannot affect the first submitted rows.
                prefix=val.iloc[order[:65]][schema['features']]
                np.testing.assert_allclose(joblib.load(model).predict_proba(prefix),p[order[:65]],rtol=2e-5,atol=2e-6)
                frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
                pred=ARTIFACTS/'predictions'/(run_id+'.parquet');frame.to_parquet(pred,index=False)
                row=dict(id=run_id,model='causal_sequence_meta',study=STUDY,status='complete',seed=42,
                    evaluation='ordered_file_'+role,development_role=role,variant=method,meta_weight=weight,
                    metrics=evaluate(truth,p,CLASSES),train_rows=len(train),evaluation_rows=len(val),
                    raw_feature_count=42,feature_count=state['feature_count'],train_seconds=state['train_seconds'],
                    model_path=str(model),model_sha256=sha256(model),prediction_path=str(pred),prediction_sha256=sha256(pred),
                    plan_sha256=sha256(PLAN),ordered_context_protocol=True,new_official_test_evaluations=0,
                    official_test_opened_in_this_campaign=False,sota_status='different_ordered_input_contract_not_qualified',finished_at=now())
                write_json(path,row);records.append(row);progress('recipe_complete',outer=role,variant=method,completed_recipes=len(records),macro_f1=row['metrics']['macro_f1'])
            if method=='causal16':
                permutation=np.random.default_rng(2026).permutation(len(val))
                shuffled=classifier.predict_proba(scaler.transform(sequence_features(vx[permutation],True)))
                restored=np.empty_like(shuffled);restored[permutation]=shuffled
                diagnostics.append(dict(outer=role,kind='fixed_seed2026permuted_standalone',metrics=evaluate(truth,restored,CLASSES)))
    assert len(records)==16
    by_key={(r['development_role'],r['variant'],r['meta_weight']):r for r in records};eligible=[]
    for weight in MIXES:
        checks=[]
        for role in ROLES:
            a,b=by_key[(role,'causal16',weight)],by_key[(role,'own',weight)]
            checks += [a['metrics']['macro_f1']>=b['metrics']['macro_f1']+.003,weak_f1(a['metrics'])>=weak_f1(b['metrics'])+.01,
                a['metrics']['macro_f1']>=(.701122110236969 if role=='validation' else .5688788218057896)]
        if all(checks):eligible.append(weight)
    best={role:max((r for r in records if r['development_role']==role),key=lambda r:r['metrics']['macro_f1']) for role in ROLES}
    result=dict(status='complete',study=STUDY,development_recipes=16,meta_model_fits=4,source_model_fits=0,
        run_ids=[r['id'] for r in records],best_by_role={role:dict(id=r['id'],macro_f1=r['metrics']['macro_f1'],weak_mean_f1=weak_f1(r['metrics'])) for role,r in best.items()},
        permutation_diagnostics=diagnostics,eligible_weights=eligible,eligible_for_separate_confirmation=bool(eligible),
        comparison_scope='Ordered-file-context development; separate from the pointwise42-field benchmark contract.',
        freeze_eligible=False,sota_claim_allowed=False,new_official_test_evaluations=0,plan_sha256=sha256(PLAN))
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',**{k:v for k,v in result.items() if k!='status'})
    return result

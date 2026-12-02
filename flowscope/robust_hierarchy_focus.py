"""Prospective minimax-proxy hierarchy with ONE uniform pointwise recipe.

This is a new robustness objective. The earlier hierarchical random-score gate
remains failed and its original plans/results are never altered.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil
import joblib
import numpy as np
import pandas as pd
import psutil
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import load_development,CLASSES
from .modeling import make_estimator,HierarchicalBundle
from .ensembles import fixed_fold_fit
from .hierarchical import weighted_fit
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='robust_hierarchy_focus'
STUDY='unsw-robust-hierarchy-focus-v1'
PLAN=RESEARCH/(NAME+'_plan.json')
FOLDER=ARTIFACTS/'benchmarks'/STUDY
ROLES=['validation','group_validation','order_validation']
SEEDS=[42,2025,2026]


def now():return datetime.now(timezone.utc).isoformat()


def progress(status,**values):
    data={**values,'status':status,'pid':os.getpid(),'process_created_at':psutil.Process().create_time(),
        'updated_at':now(),'new_official_test_evaluations':0}
    write_json(RESEARCH/(NAME+'_progress.json'),data);print(status,values,flush=True)


def seal():
    old=read_json(RESEARCH/'hierarchical_plan.json');old_result=read_json(RESEARCH/'hierarchical_development.json')
    selected=next(r for r in old_result['ranking'] if r['weight_power']==.5 and r['mix']==.5)
    assert not selected['eligible_for_separate_seed_confirmation']
    parent_ids=old['source_run_ids'];parents={role:read_json(ARTIFACTS/'runs'/identity/'run.json') for role,identity in parent_ids.items()}
    rounds=min(r['best_iteration'] for r in parents.values());assert rounds==77
    source=[Path(__file__),ROOT/'flowscope/robust_hierarchy_focus_runner.py',ROOT/'scripts/run_robust_hierarchy_guard.py',
        ROOT/'flowscope/hierarchical.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/ensembles.py',ROOT/'flowscope/data.py',ROOT/'scripts/research_tree_guard.py']
    hashes={str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in source}
    plan=dict(study=STUDY,roles=ROLES,seeds=SEEDS,new_tree_fit_attempts=27,development_recipes=18,
        base_template_id=parent_ids['validation'],base_template_record_sha256=sha256(ARTIFACTS/'runs'/parent_ids['validation']/'run.json'),
        global_base_rounds=rounds,round_selection='Before new outcomes:minimum of the three already published semantic-full control roundcounts233/185/77. Apply77uniformly to ALLtracks and ALLseeds; no outer-development early stopping.',
        gate_attack_params=old['fixed_params'],weight_power=.5,hierarchy_mix=.5,
        original_failed_gate_preserved=True,original_plan_sha256=sha256(RESEARCH/'hierarchical_plan.json'),
        original_results_sha256=sha256(RESEARCH/'hierarchical_development.json'),
        objective='New worst-track robustness screen, not retrospective approval of the old random-score gate. Test a single global recipe on3tracks/3seeds with matched multiclass controls.',
        selection='Worst of three track meanMacro-F1>=.565;each trackmean>=.63exceptorder;ordermean gain>=.003overmatchedmulticlasscontrol;groupmean>=control-.005;randommean>=control-.02;alltrack seed sample std<=.01. Then a separate final-training/protocol review; no automatic test scoring.',
        budget='27fixedLightGBMfits=9bases+9binarygates+9nineclassheads;4CPUthreads,22GiBprocess-tree,1hourcampaign. No additional boosting hyperparameter search trials.',
        source_sha256=hashes,new_boosting_hyperparameter_trials=0,new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    if PLAN.exists():assert all(read_json(PLAN).get(k)==v for k,v in plan.items() if k!='declared_at')
    else:
        snapshot=RESEARCH/'code_snapshots/robust-hierarchy-focus-v1-20261108'
        for relative,digest in hashes.items():
            target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha256(target)==digest
            else:shutil.copyfile(ROOT/relative,target)
        write_json(snapshot/'manifest.json',dict(source_sha256=hashes,saved_at=now()));write_json(PLAN,plan)
    return read_json(PLAN)


def stage_fit(folder,name,function):
    record_path=folder/(name+'_fit.json');path=folder/(name+'.joblib');record=read_json(record_path)
    if record:
        assert record['status']=='complete' and record['plan_sha256']==sha256(PLAN) and sha256(path)==record['model_sha256']
        return joblib.load(path),record
    marker=folder/(name+'_fit_status.json')
    if marker.exists():raise RuntimeError('An incomplete tree stage cannot silently restart.')
    write_json(marker,dict(status='running',pid=os.getpid(),started_at=now(),plan_sha256=sha256(PLAN)))
    start=time.perf_counter();model=function();joblib.dump(model,path,compress=3)
    record=dict(status='complete',name=name,train_seconds=time.perf_counter()-start,model_sha256=sha256(path),
        plan_sha256=sha256(PLAN),finished_at=now())
    write_json(record_path,record);write_json(marker,dict(status='complete',finished_at=now()));return model,record


def publish(identity,bundle,role,seed,kind,train,val,seconds):
    path=ARTIFACTS/'runs'/identity/'run.json';old=read_json(path)
    if old:
        assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN)
        for category in ['model','prediction']:assert sha256(old[category+'_path'])==old[category+'_sha256']
        return old
    p=bundle.predict_proba(val);truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    model=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(bundle,model,compress=3)
    np.testing.assert_allclose(joblib.load(model).predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],rtol=1e-6,atol=1e-7)
    frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
    for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
    pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame.to_parquet(pred,index=False)
    row=dict(id=identity,model='robust_hierarchical' if kind=='hierarchy' else 'robust_hierarchy_control',study=STUDY,status='complete',
        evaluation=role,seed=seed,variant=kind,global_base_rounds=77,weight_power=.5,mix=.5 if kind=='hierarchy' else 0,
        metrics=evaluate(truth,p,CLASSES),train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=len(bundle.base.feature_names()) if kind=='hierarchy' else len(bundle.feature_names()),
        train_seconds=seconds,model_path=str(model),model_sha256=sha256(model),prediction_path=str(pred),prediction_sha256=sha256(pred),
        plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,sota_status='not_verified',finished_at=now())
    write_json(path,row);return row


def run():
    prevent_test_files();plan=seal();template=read_json(ARTIFACTS/'runs'/plan['base_template_id']/'run.json');records=[]
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        binary=(y!=CLASSES.index('Normal')).astype(int);attack_rows=binary.astype(bool)
        attack_ids=[i for i,c in enumerate(CLASSES) if c!='Normal'];mapping={v:i for i,v in enumerate(attack_ids)}
        conditional=np.array([mapping[v] for v in y[attack_rows]])
        for seed in SEEDS:
            folder=FOLDER/role/str(seed);folder.mkdir(parents=True,exist_ok=True)
            source={**template,'seed':seed,'best_iteration':77,'params':{**template['params'],'n_estimators':77,'n_jobs':4}}
            progress('fitting_pointwise_hierarchy',outer=role,seed=seed,completed_recipes=len(records))
            base,base_record=stage_fit(folder,'base',lambda:fixed_fold_fit(source,train,y,schema['features']))
            x=base.transform(train)
            gate,gate_record=stage_fit(folder,'gate',lambda:weighted_fit(make_estimator('lightgbm',seed,plan['gate_attack_params']),x,binary,.5))
            attack,attack_record=stage_fit(folder,'attack',lambda:weighted_fit(make_estimator('lightgbm',seed,plan['gate_attack_params']),x[attack_rows],conditional,.5))
            bundle=HierarchicalBundle(base,gate,attack,.5,schema['features'],metadata=dict(study=STUDY,outer=role,seed=seed,
                global_base_rounds=77,pointwise_input_contract=True,plan_sha256=sha256(PLAN)),engineered=True)
            for kind,model,seconds in [('control',base,base_record['train_seconds']),('hierarchy',bundle,
                sum(v['train_seconds'] for v in [base_record,gate_record,attack_record]))]:
                row=publish(f'robust_hierarchy-v1-{role}-{kind}-{seed}',model,role,seed,kind,train,val,seconds)
                records.append(row);progress('recipe_complete',outer=role,seed=seed,variant=kind,completed_recipes=len(records),macro_f1=row['metrics']['macro_f1'])
    summary={}
    for role in ROLES:
        summary[role]={}
        for kind in ['control','hierarchy']:
            values=[r['metrics']['macro_f1'] for r in records if r['evaluation']==role and r['variant']==kind]
            summary[role][kind]=dict(values=values,mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)))
    means=[summary[r]['hierarchy']['mean'] for r in ROLES]
    eligible=bool(min(means)>=.565 and summary['validation']['hierarchy']['mean']>=.63 and summary['group_validation']['hierarchy']['mean']>=.63 and
        summary['order_validation']['hierarchy']['mean']>=summary['order_validation']['control']['mean']+.003 and
        summary['group_validation']['hierarchy']['mean']>=summary['group_validation']['control']['mean']-.005 and
        summary['validation']['hierarchy']['mean']>=summary['validation']['control']['mean']-.02 and
        all(summary[r]['hierarchy']['sample_std']<=.01 for r in ROLES))
    result=dict(status='complete',study=STUDY,development_recipes=18,new_tree_fit_attempts=27,run_ids=[r['id'] for r in records],
        tracks=summary,worst_track_mean_macro_f1=min(means),eligible_for_final_training_review=eligible,
        original_random_gate_still_failed=True,freeze_eligible=False,new_official_test_evaluations=0,
        sota_claim_allowed=False,plan_sha256=sha256(PLAN))
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',**{k:v for k,v in result.items() if k!='status'});return result

"""Prospective full-training/frozen official evaluation of the uniform hierarchy.

Training and evaluation are separate processes. No recipe may change after seal.
Prior official outcomes are explicitly disclosed; this is a new evaluation round.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, time, shutil
import joblib
import numpy as np
import pandas as pd
import psutil
from .paths import ROOT, DATA, ARTIFACTS, RESEARCH
from .io import read_json, write_json, sha256
from .data import CLASSES
from .modeling import HierarchicalBundle, VotingBundle, make_estimator
from .ensembles import fixed_fold_fit
from .hierarchical import weighted_fit
from .metrics import evaluate, paired_bootstrap, paired_feature_group_bootstrap
from .robust_hierarchy_focus import stage_fit
from .tabm_embedding_focus import prevent_test_files

NAME = 'robust_hierarchy_final'
STUDY = 'official-robust-hierarchy-v1'
PLAN = RESEARCH/(NAME+'_plan.json')
FOLDER = ARTIFACTS/'benchmarks'/STUDY
FREEZE = RESEARCH/'freezes/official-robust-hierarchy-v1-20261108.json'
SEEDS = [42, 2025, 2026]


def now(): return datetime.now(timezone.utc).isoformat()


def progress(status, **values):
    row = dict(status=status, updated_at=now(), pid=os.getpid(), process_created_at=psutil.Process().create_time(), **values)
    write_json(RESEARCH/(NAME+'_progress.json'), row)
    print(status, values, flush=True)


def seal():
    if PLAN.exists():
        plan = read_json(PLAN)
        for path, digest in plan['source_sha256'].items(): assert sha256(ROOT/path) == digest
        return plan
    parent = read_json(RESEARCH/'robust_hierarchy_focus_plan.json')
    audit = read_json(RESEARCH/'robust_hierarchy_focus_validation.json')
    result = read_json(RESEARCH/'robust_hierarchy_focus_development.json')
    assert audit['passed'] and audit['independently_recomputed_gate'] and result['eligible_for_final_training_review']
    old = read_json(RESEARCH/'official_confirmation.json')
    oldfreeze = read_json(old['freeze_path'])
    prior = [read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
    prior = [r for r in prior if r.get('evaluation') == 'official_test' and r.get('status') == 'complete']
    assert len(prior) == 46
    best = max(prior, key=lambda r:r['metrics']['macro_f1'])
    primary = oldfreeze['primary_ensemble_id']
    paths = [Path(__file__), ROOT/'flowscope/robust_hierarchy_final_runner.py', ROOT/'scripts/run_robust_hierarchy_final_guard.py',
        ROOT/'flowscope/robust_hierarchy_focus.py', ROOT/'flowscope/modeling.py', ROOT/'flowscope/ensembles.py',
        ROOT/'flowscope/hierarchical.py', ROOT/'flowscope/data.py', ROOT/'flowscope/metrics.py', ROOT/'scripts/research_tree_guard.py']
    source = {p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    ids = [f'robust_final-v1-{kind}-{seed}' for seed in SEEDS for kind in ['control','hierarchy']] + ['robust_final-v1-control-mean','robust_final-v1-hierarchy-mean']
    plan = dict(study=STUDY, declared_at=now(), parent_plan_sha256=sha256(RESEARCH/'robust_hierarchy_focus_plan.json'),
        parent_audit_sha256=sha256(RESEARCH/'robust_hierarchy_focus_validation.json'), parent_result_sha256=sha256(RESEARCH/'robust_hierarchy_focus_development.json'),
        seeds=SEEDS, base_template_id=parent['base_template_id'], base_template_sha256=sha256(ARTIFACTS/'runs'/parent['base_template_id']/'run.json'),
        global_base_rounds=77, gate_attack_params=parent['gate_attack_params'], weight_power=.5, mix=.5,
        new_tree_fit_attempts=9, maximum_new_metric_records=8, allowed_run_ids=ids,
        primary_id='robust_final-v1-hierarchy-mean', matched_control_id='robust_final-v1-control-mean',
        protocol='UNSW-NB15 official175341/82332 ten-class;42rawinput fields;13training-defined engineered fields;pointwiseindependent inference;noID,label,attack_cat inputs.',
        fit_scope='All175341officialtrainingrows;allpreprocessingfitontrain;fixed77multiclasstrees+400binarygate+400nineattacktrees;threefittingseeds;noearlystopping;noOOF/testselection.',
        primary_rule='Equal probability mean of all three hierarchy seeds. Retain it even if a single seed or control scores higher.',
        prior_official_test_metric_records=46, prior_records={r['id']:sha256(ARTIFACTS/'runs'/r['id']/'run.json') for r in prior},
        prior_primary_id=primary, prior_highest_secondary_id=best['id'],
        exposure='The previous46officialmetrics and error summaries were already reviewed. This is a disclosed follow-up round, not a first untouched test.',
        comparisons='Predeclared paired2000repeat row+identical42feature-groupbootstrap(seed42) versus matchedcontrolmean,previousfrozenprimary,andprevioushighestsecondary. No sessiondependenceclaim.',
        source_sha256=source, expected_processed_checksums=oldfreeze['processed_checksums'],
        budget='9fixedtreefits,4CPUthreads,22GiBprocess-tree,1hour;noadditionalhyperparametersearch;incompleteattemptsretained.',
        new_boosting_hyperparameter_trials=0, sota_claim_allowed=False)
    snapshot = RESEARCH/'code_snapshots/robust-hierarchy-final-v1-20261108'
    for relative, digest in source.items():
        target = snapshot/relative; target.parent.mkdir(parents=True, exist_ok=True)
        assert not target.exists()
        shutil.copyfile(ROOT/relative, target)
    write_json(snapshot/'manifest.json', dict(source_sha256=source, saved_at=now()))
    write_json(PLAN, plan)
    return plan


def train_and_freeze():
    prevent_test_files()
    plan = seal()
    if FREEZE.exists():
        raise RuntimeError('This cohort is already frozen; no silent training restart.')
    train_path = DATA/'processed/unsw-nb15/official_train.parquet'
    assert sha256(train_path) == plan['expected_processed_checksums']['train']
    frame = pd.read_parquet(train_path)
    schema = read_json(DATA/'processed/unsw-nb15/manifest.json')
    assert len(frame) == 175341 and len(schema['features']) == 42
    y = frame.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    attack = y != 0
    template = read_json(ARTIFACTS/'runs'/plan['base_template_id']/'run.json')
    models, stages = {}, []
    # Reuse the checkpoint mechanism with this separate immutable plan binding.
    from . import robust_hierarchy_focus as parent
    original_plan = parent.PLAN
    parent.PLAN = PLAN
    try:
        for seed in SEEDS:
            folder = FOLDER/str(seed); folder.mkdir(parents=True, exist_ok=True)
            source = {**template, 'seed':seed, 'best_iteration':77, 'params':{**template['params'],'n_estimators':77,'n_jobs':4}}
            progress('full_training', seed=seed, completed_tree_stages=len(stages), official_test_opened=False)
            base, b = stage_fit(folder, 'base', lambda:fixed_fold_fit(source, frame, y, schema['features']))
            x = base.transform(frame)
            gate, g = stage_fit(folder, 'gate', lambda:weighted_fit(make_estimator('lightgbm',seed,plan['gate_attack_params']),x,attack.astype(int),.5))
            head, h = stage_fit(folder, 'attack', lambda:weighted_fit(make_estimator('lightgbm',seed,plan['gate_attack_params']),x[attack],y[attack]-1,.5))
            meta = dict(study=STUDY, seed=seed, plan_sha256=sha256(PLAN), pointwise_input_contract=True, full_train_rows=175341)
            hierarchy = HierarchicalBundle(base, gate, head, .5, schema['features'], metadata=meta, engineered=True)
            for kind, bundle, seconds in [('control',base,b['train_seconds']),('hierarchy',hierarchy,sum(v['train_seconds'] for v in [b,g,h]))]:
                identity = f'robust_final-v1-{kind}-{seed}'
                path = ARTIFACTS/'models'/(identity+'.joblib')
                assert not path.exists()
                joblib.dump(bundle,path,compress=3)
                raw = frame[schema['features']].iloc[:131]
                p = bundle.predict_proba(raw)
                np.testing.assert_allclose(joblib.load(path).predict_proba(raw.iloc[::-1]),p[::-1],rtol=1e-10,atol=1e-12)
                models[identity] = dict(model_path=str(path),model_sha256=sha256(path),kind=kind,seed=seed,train_seconds=seconds)
            stages.extend([dict(seed=seed,stage=name,**rec) for name,rec in [('base',b),('gate',g),('attack',h)]])
        for kind in ['control','hierarchy']:
            members = [f'robust_final-v1-{kind}-{seed}' for seed in SEEDS]
            identity = f'robust_final-v1-{kind}-mean'
            bundle = VotingBundle([joblib.load(models[m]['model_path']) for m in members],schema['features'],metadata=dict(study=STUDY,pointwise_input_contract=True,plan_sha256=sha256(PLAN)),engineered=True)
            path = ARTIFACTS/'models'/(identity+'.joblib'); assert not path.exists()
            joblib.dump(bundle,path,compress=3)
            models[identity] = dict(model_path=str(path),model_sha256=sha256(path),kind=kind,seed=None,members=members,train_seconds=sum(models[m]['train_seconds'] for m in members))
    finally:
        parent.PLAN = original_plan
    assert set(models) == set(plan['allowed_run_ids']) and len(stages) == 9
    freeze = dict(study=STUDY, frozen_at=now(), plan_sha256=sha256(PLAN), models=models, tree_stages=stages,
        classes=CLASSES, raw_features=schema['features'], primary_id=plan['primary_id'], matched_control_id=plan['matched_control_id'],
        source_sha256=plan['source_sha256'], expected_processed_checksums=plan['expected_processed_checksums'], official_test_opened_in_training=False,
        prior_official_test_metric_records=46, planned_metric_records=8, sota_claim_allowed=False)
    write_json(FREEZE,freeze)
    progress('frozen_awaiting_training_audit', models=8, completed_tree_stages=9, official_test_opened=False, freeze_sha256=sha256(FREEZE))


def official_evaluate():
    plan = seal(); freeze = read_json(FREEZE)
    audit = read_json(RESEARCH/(NAME+'_training_validation.json'))
    assert audit['passed'] and audit['freeze_sha256'] == sha256(FREEZE)
    assert freeze['plan_sha256'] == sha256(PLAN)
    for name,digest in plan['source_sha256'].items(): assert sha256(ROOT/name) == digest
    for identity,digest in plan['prior_records'].items(): assert sha256(ARTIFACTS/'runs'/identity/'run.json') == digest
    for spec in freeze['models'].values(): assert sha256(spec['model_path']) == spec['model_sha256']
    marker = FOLDER/'official_test_opened.json'
    assert not marker.exists(), 'A prior test attempt cannot silently restart.'
    write_json(marker,dict(started_at=now(),freeze_sha256=sha256(FREEZE),predeclared_ids=plan['allowed_run_ids'],new_test_round=2))
    test_path = DATA/'processed/unsw-nb15/official_test.parquet'
    assert sha256(test_path) == freeze['expected_processed_checksums']['test']
    test = pd.read_parquet(test_path); assert len(test) == 82332
    truth = test.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    raw = test[freeze['raw_features']]; records = {}; probabilities = {}
    for identity in plan['allowed_run_ids']:
        spec = freeze['models'][identity]
        progress('official_test_evaluation', run_id=identity, completed_metric_records=len(records), total=8)
        start=time.perf_counter()
        p=joblib.load(spec['model_path']).predict_proba(raw)
        seconds=time.perf_counter()-start
        dest=ARTIFACTS/'predictions'/(identity+'.parquet')
        out=pd.DataFrame(dict(source_id=test.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
        for i,c in enumerate(CLASSES):out['p_'+c]=p[:,i]
        assert not dest.exists();out.to_parquet(dest,index=False)
        row=dict(id=identity,study=STUDY,model='robust_hierarchical' if spec['kind']=='hierarchy' else 'robust_hierarchy_control',
            status='complete',evaluation='official_test',seed=spec['seed'],variant=spec['kind'],metrics=evaluate(truth,p,CLASSES),
            train_rows=175341,evaluation_rows=82332,raw_feature_count=42,feature_count=55,engineered=True,
            model_path=spec['model_path'],model_sha256=spec['model_sha256'],prediction_path=str(dest),prediction_sha256=sha256(dest),
            model_bytes=Path(spec['model_path']).stat().st_size,train_seconds=spec['train_seconds'],inference_seconds=seconds,rows_per_second=len(test)/seconds,
            freeze_sha256=sha256(FREEZE),plan_sha256=sha256(PLAN),source_run_ids=spec.get('members',[]),
            official_test_round=2,previous_metric_records=46,sota_status='not_verified',finished_at=now(),
            reproduction='python -m flowscope.robust_hierarchy_final_runner run evaluate (frozen cohort; refuses a duplicate test attempt)')
        target=ARTIFACTS/'runs'/identity/'run.json';assert not target.exists();write_json(target,row)
        probabilities[identity]=p;records[identity]=row
    for kind in ['control','hierarchy']:
        np.testing.assert_allclose(probabilities[f'robust_final-v1-{kind}-mean'],np.mean([probabilities[f'robust_final-v1-{kind}-{s}'] for s in SEEDS],axis=0),rtol=1e-10,atol=1e-12)
    primary=records[plan['primary_id']]
    groups=pd.util.hash_pandas_object(raw,index=False).to_numpy();comparisons=[]
    for identity in [plan['matched_control_id'],plan['prior_primary_id'],plan['prior_highest_secondary_id']]:
        row=records.get(identity) or read_json(ARTIFACTS/'runs'/identity/'run.json')
        old=pd.read_parquet(row['prediction_path']);np.testing.assert_array_equal(old.source_id,test.id);np.testing.assert_array_equal(old.truth,truth)
        comparisons.append(dict(reference_id=identity,delta_macro_f1=primary['metrics']['macro_f1']-row['metrics']['macro_f1'],
            paired_rows=paired_bootstrap(truth,probabilities[plan['primary_id']].argmax(1),old.prediction.to_numpy(),CLASSES),
            paired_feature_groups=paired_feature_group_bootstrap(truth,probabilities[plan['primary_id']].argmax(1),old.prediction.to_numpy(),groups,CLASSES)))
    values=[records[f'robust_final-v1-hierarchy-{s}']['metrics']['macro_f1'] for s in SEEDS]
    result=dict(status='complete',study=STUDY,primary_id=plan['primary_id'],primary_macro_f1=primary['metrics']['macro_f1'],
        hierarchy_seed_values=values,hierarchy_seed_mean=float(np.mean(values)),hierarchy_seed_sample_std=float(np.std(values,ddof=1)),
        matched_control_macro_f1=records[plan['matched_control_id']]['metrics']['macro_f1'],comparisons=comparisons,
        run_ids=list(records),new_metric_records=8,new_full_test_forwards=8,total_unsw_official_metric_records=54,total_official_test_rounds=2,
        freeze_sha256=sha256(FREEZE),plan_sha256=sha256(PLAN),sota_claim_allowed=False,finished_at=now())
    write_json(RESEARCH/(NAME+'_official_confirmation.json'),result)
    progress('complete',primary_macro_f1=result['primary_macro_f1'],new_metric_records=8,total_official_metric_records=54)

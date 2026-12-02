"""Explicit recovery amendment for the interrupted native TabM screen.

The original fit bytecode is reused verbatim with four non-scientific bindings
(output folder, plan path, study name, progress callback). No original file or
completed result is reset. The interrupted tree attempt counts in lifetime totals.
"""
from pathlib import Path
from datetime import datetime, timezone
import os
import shutil
import types
import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from . import tabm_embedding_focus as core
from .paths import ROOT, RESEARCH, ARTIFACTS, resolve_record_path
from .io import read_json, write_json, sha256
from .data import CLASSES, load_development
from .metrics import evaluate

NAME = 'tabm_embedding_recovery'
PLAN = RESEARCH / (NAME+'_plan.json')
FOLDER = ARTIFACTS/'benchmarks/unsw-tabm-embedding-recovery-v1'
TARGETS = [('validation','tree'),('order_validation','none'),('order_validation','quantile'),('order_validation','tree')]


def now(): return datetime.now(timezone.utc).isoformat()


def progress(status, **values):
    data = dict(status=status, updated_at=now(), pid=os.getpid(),
                process_created_at=psutil.Process().create_time(), recovery_campaign=NAME,
                new_official_test_evaluations=0, **values)
    write_json(RESEARCH/(NAME+'_progress.json'),data)
    write_json(RESEARCH/'tabm_embedding_focus_progress.json',data)
    print(status,values,flush=True)


def fit_function():
    replacements = dict(FOLDER=FOLDER, PLAN=PLAN, STUDY=core.STUDY, progress=progress)
    namespace = {**core.fit.__globals__, **replacements}
    function = types.FunctionType(core.fit.__code__, namespace, core.fit.__name__, core.fit.__defaults__, core.fit.__closure__)
    assert function.__code__ is core.fit.__code__
    assert {k for k in namespace if namespace[k] is not core.fit.__globals__.get(k)} <= set(replacements)
    return function


def inherited_records():
    rows = [read_json(p) for p in sorted((ARTIFACTS/'runs').glob('tabm_embedding_focus-v1-*/run.json'))]
    assert len(rows)==8
    for row in rows:
        assert row['status']=='complete' and row['evaluation']=='validation' and row['variant'] in ['none','quantile']
        assert row['plan_sha256']==sha256(core.PLAN)
        for category in ['model','prediction']:
            assert sha256(resolve_record_path(row[category+'_path']))==row[category+'_sha256']
    return rows


def seal():
    old_plan=read_json(core.PLAN)
    for relative,digest in old_plan['source_sha256'].items(): assert sha256(ROOT/relative)==digest
    records=inherited_records()
    old_guard=read_json(RESEARCH/'tabm_embedding_focus_guard_progress.json')
    try:
        p=psutil.Process(old_guard['controller_pid'])
        assert abs(p.create_time()-old_guard['controller_created_at'])>=.01 or 'flowscope.tabm_embedding_focus_runner' not in p.cmdline()
    except psutil.NoSuchProcess:pass
    tree=core.FOLDER/'validation/tree'
    assert (tree/'fit_status.json').exists() and (tree/'training_contract.npz').exists() and not (tree/'fit.json').exists()
    assert not (tree/'history.json').exists() and not (tree/'model.joblib').exists()
    original_quantile=read_json(core.FOLDER/'validation/quantile/fit.json')
    files=[Path(__file__),ROOT/'scripts/run_tabm_embedding_recovery_guard.py',*core.source_files()]
    source={str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in files}
    plan=dict(study=core.STUDY,campaign=NAME,parent_plan_sha256=sha256(core.PLAN),
        targets=[list(v) for v in TARGETS],parameters=core.PARAMS,seed=42,new_scientific_fit_attempts=4,
        inherited_completed_fits=2,inherited_complete_recipes=8,new_recipes=16,total_primary_recipes=24,
        lifetime_fit_attempts_including_interrupted_tree=7,original_declared_fit_limit=6,
        budget_amendment='One explicit additional interrupted-tree retry; three previously unstarted order fits. No prior attempt, score, budget or freeze is deleted or reset.',
        source_sha256=source,original_tree_marker_sha256=sha256(tree/'fit_status.json'),
        original_tree_contract_sha256=sha256(tree/'training_contract.npz'),
        inherited_runs={r['id']:dict(model_sha256=r['model_sha256'],prediction_sha256=r['prediction_sha256']) for r in records},
        reused_fit_bytecode='Verbatim core.fit.__code__; only FOLDER, PLAN, STUDY and progress bindings are replaced. PARAMS, preprocessing, architecture, optimizer, loss, random seed, stopping and inference are unchanged.',
        original_quantile_resource_deviation=dict(train_seconds=original_quantile['train_seconds'],
            declared_fit_seconds=core.PARAMS['max_fit_seconds'],completed_epochs=original_quantile['completed_epochs'],
            handling='Retain all four original quantile results. Any quantile candidate remains ineligible for confirmation from this campaign because its random-track fit exceeded the declared wall budget. The cause of the excess duration is not established.'),
        screening=old_plan['selection'],resource_budget='4CPUthreads,22GiBprocess-tree,1200seconds per fit,3hourrecoverycampaign.',
        new_official_test_evaluations=0,boosting_trials_added=0,sota_claim_allowed=False,declared_at=now())
    if PLAN.exists():
        assert all(read_json(PLAN).get(k)==v for k,v in plan.items() if k!='declared_at')
        return read_json(PLAN)
    snapshot=RESEARCH/'code_snapshots/tabm-embedding-recovery-v1-20261108'
    for relative,digest in source.items():
        path=snapshot/relative;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert sha256(path)==digest
        else:shutil.copyfile(ROOT/relative,path)
    history=snapshot/'interrupted_state'
    for path in [RESEARCH/'tabm_embedding_focus_progress.json',RESEARCH/'tabm_embedding_focus_guard_progress.json',
                 RESEARCH/'tabm_embedding_focus_console.log',tree/'fit_status.json']:
        target=history/path.name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha256(target)==sha256(path)
        else:shutil.copyfile(path,target)
    write_json(snapshot/'manifest.json',dict(source_sha256=source,saved_at=now(),interrupted_controller_not_running=True))
    write_json(PLAN,plan)
    return plan


def run():
    core.prevent_test_files();torch.set_num_threads(4)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    plan=seal();records=inherited_records();fit=fit_function()
    for role,variant in TARGETS:
        train,val,schema=load_development(role);ref=core.reference(role)
        saved=pd.read_parquet(resolve_record_path(ref['prediction_path']))
        truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(saved.source_id,val.id);np.testing.assert_array_equal(saved.truth,truth)
        base=saved[['p_'+c for c in CLASSES]].to_numpy()
        progress('preparing_native_tabm',outer=role,variant=variant,completed_recipes=len(records),maximum_recipes=24)
        fitted=fit(role,variant,train,val,schema);source=joblib.load(fitted['model_path']);neural=source.predict_proba(val)
        for weight in core.MIXES:
            identity=f'tabm_embedding_recovery-v1-{role}-{variant}-w{weight}-42'
            path=ARTIFACTS/'runs'/identity/'run.json';old=read_json(path)
            if old:
                assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN)
                for category in ['model','prediction']:assert sha256(old[category+'_path'])==old[category+'_sha256']
                records.append(old);continue
            probability=(1-weight)*base+weight*neural
            bundle=source if weight==1 else core.EmbeddedTabMBlend(ref['model_path'],ref['model_sha256'],
                fitted['model_path'],fitted['model_sha256'],weight,schema['features'])
            model_path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(bundle,model_path,compress=3)
            np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:65][schema['features']]),probability[:65],rtol=2e-6,atol=2e-7)
            predicted=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=probability.argmax(1),confidence=probability.max(1)))
            for i,c in enumerate(CLASSES):predicted['p_'+c]=probability[:,i]
            pred=ARTIFACTS/'predictions'/(identity+'.parquet');predicted.to_parquet(pred,index=False)
            row=dict(id=identity,model='tabm_numerical_embedding',study=core.STUDY,recovery_campaign=NAME,
                status='complete',seed=42,evaluation=role,variant=variant,neural_weight=weight,
                metrics=evaluate(truth,probability,CLASSES),train_rows=len(train),evaluation_rows=len(val),
                raw_feature_count=len(schema['features']),feature_count=len(schema['features']),params=core.PARAMS,
                train_seconds=fitted['train_seconds'],fit_record_path=str(FOLDER/role/variant/'fit.json'),
                model_path=str(model_path),model_sha256=sha256(model_path),prediction_path=str(pred),prediction_sha256=sha256(pred),
                plan_sha256=sha256(PLAN),parent_plan_sha256=plan['parent_plan_sha256'],
                official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,sota_status='not_verified',finished_at=now())
            write_json(path,row);records.append(row)
            progress('recipe_complete',outer=role,variant=variant,neural_weight=weight,completed_recipes=len(records),maximum_recipes=24,macro_f1=row['metrics']['macro_f1'])
    assert len(records)==24 and len({(r['evaluation'],r['variant'],r['neural_weight']) for r in records})==24
    result=core.summarize(records)
    statistical=result['eligible_candidates']
    eligible=[c for c in statistical if c['variant']!='quantile']
    result.update(recovery_campaign=NAME,recovery_plan_sha256=sha256(PLAN),new_scientific_model_fits=4,
        inherited_scientific_model_fits=2,lifetime_fit_attempts=7,statistical_gate_candidates=statistical,
        eligible_candidates=eligible,eligible_for_robustness_confirmation=bool(eligible),
        quantile_resource_deviation=plan['original_quantile_resource_deviation'],
        complete_campaign_requires_independent_replay=True)
    write_json(RESEARCH/(NAME+'_development.json'),result)
    write_json(RESEARCH/'tabm_embedding_focus_development.json',result)
    progress('complete',**{k:v for k,v in result.items() if k!='status'})
    return result


if __name__=='__main__':run()

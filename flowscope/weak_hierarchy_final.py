"""Final train-only OOF decision fitting and immutable four-model freeze."""
from pathlib import Path
from datetime import datetime,timezone
import types,hashlib,shutil,os
import joblib
import numpy as np
import pandas as pd
import psutil
from .paths import ROOT,DATA,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES
from .modeling import AdjustedBundle,VotingBundle
from .tabm_embedding_focus import prevent_test_files
from .weak_hierarchy_confirmation import build_oof

NAME='weak_hierarchy_final';STUDY='official-weak-hierarchy-v1'
PLAN=RESEARCH/(NAME+'_plan.json');FOLDER=ARTIFACTS/'benchmarks'/STUDY
FREEZE=RESEARCH/'freezes/official-weak-hierarchy-v1-20261108.json'
SEEDS=[42,2025,2026]


def now():return datetime.now(timezone.utc).isoformat()


def progress(status,**kw):
    if status=='training_confirmation_oof':status='full_training_oof'
    row={**kw,'status':status,'pid':os.getpid(),'process_created_at':psutil.Process().create_time(),'updated_at':now()}
    write_json(RESEARCH/(NAME+'_progress.json'),row);print(status,kw,flush=True)


def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for name,digest in plan['source_sha256'].items():assert sha256(ROOT/name)==digest
        return plan
    audit=read_json(RESEARCH/'weak_hierarchy_confirmation_validation.json');result=read_json(RESEARCH/'weak_hierarchy_confirmation_development.json')
    assert audit['passed'] and audit['eligible_for_full_training_review'] and result['eligible_for_full_training_review']
    assert read_json(RESEARCH/'portable_ordered_validation.json')['passed']
    confirmation=read_json(RESEARCH/'weak_hierarchy_confirmation_plan.json');assert audit['plan_sha256']==sha256(RESEARCH/'weak_hierarchy_confirmation_plan.json')
    parent=read_json(RESEARCH/'robust_hierarchy_final_plan.json');oldfreeze=read_json(RESEARCH/'freezes/official-robust-hierarchy-v1-20261108.json')
    assert read_json(RESEARCH/'robust_hierarchy_final_official_validation.json')['passed']
    prior=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')];prior=[r for r in prior if r.get('status')=='complete' and r.get('evaluation')=='official_test'];assert len(prior)==54
    base_ids={str(seed):f'robust_final-v1-hierarchy-{seed}' for seed in SEEDS}
    paths=[Path(__file__),ROOT/'flowscope/weak_hierarchy_final_eval.py',ROOT/'flowscope/weak_hierarchy_final_runner.py',ROOT/'scripts/run_weak_hierarchy_final_guard.py',
        ROOT/'flowscope/weak_hierarchy_confirmation.py',ROOT/'flowscope/weak_hierarchy_decoder_focus.py',ROOT/'flowscope/robust_hierarchy_focus.py',
        ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/ensembles.py',ROOT/'flowscope/hierarchical.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    plan=dict(study=STUDY,declared_at=now(),seeds=SEEDS,kind=confirmation['kind'],stress_weight=confirmation['stress_weight'],
        base_template_id=confirmation['base_template_id'],base_template_sha256=confirmation['base_template_sha256'],base_rounds=77,gate_attack_params=confirmation['gate_attack_params'],
        weight_power=.5,mix=.5,base_run_ids=base_ids,base_model_sha256={s:oldfreeze['models'][i]['model_sha256'] for s,i in base_ids.items()},
        new_tree_fit_attempts=27,new_decoder_fits=6,new_full_outer_fits=0,reused_full_outer_tree_fits=9,
        full_training_review='Three-trackseedmeansandprobabilitymeansmettheprospectiveMacro/weak4gatesandstabilitylimit;independent54foldfit/12modelauditpassed.Proceedwithonefixedrecipe.',
        inner_fold_policy='3foldStratifiedKFoldshuffle(seed)ontheentire175341officialtrainingrecords;all3headspreprocessingexcludeheldrows;decoderfitonlycompleteOOF.Noearlystoppingorouter/testselection.',
        fit_helper='Exactexistingbuild_oofbytecode;onlyPLAN,FOLDER,progressglobalsrebound;roleofficial_full_trainingselectsthepredeclaredstratifiedbranch.',
        helper_bytecode_sha256=hashlib.sha256(build_oof.__code__.co_code).hexdigest(),
        confirmation_plan_sha256=sha256(RESEARCH/'weak_hierarchy_confirmation_plan.json'),confirmation_audit_sha256=sha256(RESEARCH/'weak_hierarchy_confirmation_validation.json'),
        allowed_run_ids=[f'weak_final-v1-candidate-{s}' for s in SEEDS]+['weak_final-v1-candidate-mean'],primary_id='weak_final-v1-candidate-mean',
        prior_official_test_metric_records=54,prior_records={r['id']:sha256(ARTIFACTS/'runs'/r['id']/'run.json') for r in prior},
        matched_reference_id='robust_final-v1-hierarchy-mean',original_primary_id=parent['prior_primary_id'],previous_highest_secondary_id=parent['prior_highest_secondary_id'],
        exposure='Previous54officialmetricrecordsandaggregateclasserrorsalreadyreviewed.Thisisdisclosedround3;candidatechoicesandfitsuseonlydevelopment/training.',
        evaluation='Freezeall4modelsbeforetest;scoreall3seedsandfixedprobabilitymeanexactlyonce.Primaryremainsmean.Predeclaredpaired2000row/groupbootstrapsseed42versus3oldreferences;reuseoldpredictions,noadditionaloldforwards.',
        expected_processed_checksums=oldfreeze['expected_processed_checksums'],source_sha256=hashes,
        budget='1hourfromplan_timestamp,22GiBprocess-tree,4CPUthreads;27fixedfoldtreefits+6decoderfits;0newboostingparametersearchtrials;nohiddenretries.',sota_claim_allowed=False)
    snapshot=RESEARCH/'code_snapshots/weak-hierarchy-final-v1-20261108'
    for relative,digest in hashes.items():
        dest=snapshot/relative;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/relative,dest)
    write_json(snapshot/'manifest.json',dict(source_sha256=hashes,saved_at=now()));write_json(PLAN,plan);return plan


def train_and_freeze():
    prevent_test_files();plan=seal();assert not FREEZE.exists(),'Finalcohortalreadyfrozen;nohiddenrestart.'
    train_path=DATA/'processed/unsw-nb15/official_train.parquet';assert sha256(train_path)==plan['expected_processed_checksums']['train']
    train=pd.read_parquet(train_path);schema=read_json(DATA/'processed/unsw-nb15/manifest.json');assert len(train)==175341 and len(schema['features'])==42
    assert sha256(ARTIFACTS/'runs'/plan['base_template_id']/'run.json')==plan['base_template_sha256'];template=read_json(ARTIFACTS/'runs'/plan['base_template_id']/'run.json')
    clone=types.FunctionType(build_oof.__code__,{**build_oof.__globals__,'PLAN':PLAN,'FOLDER':FOLDER,'progress':progress},name='build_full_training_oof')
    assert hashlib.sha256(clone.__code__.co_code).hexdigest()==plan['helper_bytecode_sha256']
    from . import robust_hierarchy_focus as parent
    original=parent.PLAN;parent.PLAN=PLAN;models={};objects=[]
    try:
        for seed in SEEDS:
            biases,seconds=clone('official_full_training',seed,train,schema,template,plan)
            ref=read_json(ARTIFACTS/'runs'/plan['base_run_ids'][str(seed)]/'run.json');assert sha256(ref['model_path'])==plan['base_model_sha256'][str(seed)]
            base=joblib.load(ref['model_path']);weight=plan['stress_weight'];meta=dict(study=STUDY,pointwise_input_contract=True,plan_sha256=sha256(PLAN),seed=seed,train_rows=175341)
            if plan['kind']=='geometric':model=AdjustedBundle(base,(1-weight)*biases[0]+weight*biases[1],schema['features'],metadata=meta,engineered=True)
            else:model=VotingBundle([AdjustedBundle(base,biases[0],schema['features']),AdjustedBundle(base,biases[1],schema['features'])],schema['features'],weights=[1-weight,weight],metadata=meta,engineered=True)
            identity=f'weak_final-v1-candidate-{seed}';path=ARTIFACTS/'models'/(identity+'.joblib');assert not path.exists();joblib.dump(model,path,compress=3)
            raw=train[schema['features']].iloc[:131];p=model.predict_proba(raw);np.testing.assert_allclose(joblib.load(path).predict_proba(raw.iloc[::-1]),p[::-1],rtol=1e-10,atol=1e-12)
            models[identity]=dict(model_path=str(path),model_sha256=sha256(path),seed=seed,new_train_seconds=seconds,train_seconds=seconds+ref['train_seconds'],base_run_id=ref['id'],biases=[b.tolist() for b in biases]);objects.append(model)
            progress('full_training_seed_complete',seed=seed,completed_seeds=len(objects),official_test_opened=False)
    finally:parent.PLAN=original
    model=VotingBundle(objects,schema['features'],metadata=dict(study=STUDY,pointwise_input_contract=True,seeds=SEEDS,plan_sha256=sha256(PLAN)),engineered=True)
    identity=plan['primary_id'];path=ARTIFACTS/'models'/(identity+'.joblib');assert not path.exists();joblib.dump(model,path,compress=3)
    models[identity]=dict(model_path=str(path),model_sha256=sha256(path),seed=None,members=list(models),new_train_seconds=sum(v['new_train_seconds'] for v in models.values()),train_seconds=sum(v['train_seconds'] for v in models.values()))
    assert set(models)==set(plan['allowed_run_ids'])
    freeze=dict(study=STUDY,frozen_at=now(),plan_sha256=sha256(PLAN),models=models,primary_id=plan['primary_id'],raw_features=schema['features'],classes=CLASSES,
        expected_processed_checksums=plan['expected_processed_checksums'],new_fold_tree_fits=27,new_decoder_fits=6,official_test_opened_in_training=False,planned_metric_records=4,sota_claim_allowed=False)
    write_json(FREEZE,freeze);progress('frozen_awaiting_training_audit',models=4,freeze_sha256=sha256(FREEZE),official_test_opened=False)

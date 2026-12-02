"""One predeclared round3 official evaluation after full-training audit."""
from datetime import datetime,timezone
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from .weak_hierarchy_final import PLAN,FREEZE,FOLDER,NAME,STUDY,progress,seal
from .paths import ROOT,DATA,ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .data import CLASSES
from .metrics import evaluate,paired_bootstrap,paired_feature_group_bootstrap


def official_evaluate():
    plan=seal();freeze=read_json(FREEZE);audit=read_json(RESEARCH/(NAME+'_training_validation.json'))
    assert audit['passed'] and audit['freeze_sha256']==sha256(FREEZE) and freeze['plan_sha256']==sha256(PLAN)
    for relative,digest in plan['source_sha256'].items():assert sha256(ROOT/relative)==digest
    for identity,digest in plan['prior_records'].items():assert sha256(ARTIFACTS/'runs'/identity/'run.json')==digest
    for spec in freeze['models'].values():assert sha256(spec['model_path'])==spec['model_sha256']
    marker=FOLDER/'official_test_opened.json';assert not marker.exists(),'Priorofficialtestattemptcannotrestartsilently.'
    write_json(marker,dict(started_at=datetime.now(timezone.utc).isoformat(),freeze_sha256=sha256(FREEZE),allowed_ids=plan['allowed_run_ids'],official_round=3))
    test_path=DATA/'processed/unsw-nb15/official_test.parquet';assert sha256(test_path)==freeze['expected_processed_checksums']['test']
    test=pd.read_parquet(test_path);assert len(test)==82332;truth=test.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();raw=test[freeze['raw_features']]
    records={};probabilities={}
    for identity in plan['allowed_run_ids']:
        spec=freeze['models'][identity];progress('official_test_evaluation',run_id=identity,completed_metric_records=len(records),total=4)
        start=time.perf_counter();p=joblib.load(spec['model_path']).predict_proba(raw);seconds=time.perf_counter()-start
        pred=ARTIFACTS/'predictions'/(identity+'.parquet');assert not pred.exists()
        out=pd.DataFrame(dict(source_id=test.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
        for i,c in enumerate(CLASSES):out['p_'+c]=p[:,i]
        out.to_parquet(pred,index=False)
        row=dict(id=identity,study=STUDY,model='weak_hierarchy_official',status='complete',evaluation='official_test',seed=spec['seed'],metrics=evaluate(truth,p,CLASSES),
            train_rows=175341,evaluation_rows=82332,raw_feature_count=42,feature_count=55,engineered=True,train_seconds=spec['train_seconds'],new_train_seconds=spec['new_train_seconds'],
            train_seconds_scope='Completecomponentcostincludingreusedfullhierarchyfits;new_train_secondsseparatesthisroundOOF/decoderwork',
            model_path=spec['model_path'],model_sha256=spec['model_sha256'],model_bytes=Path(spec['model_path']).stat().st_size,prediction_path=str(pred),prediction_sha256=sha256(pred),
            inference_seconds=seconds,rows_per_second=len(test)/seconds,freeze_sha256=sha256(FREEZE),plan_sha256=sha256(PLAN),official_test_round=3,previous_metric_records=54,
            source_run_ids=spec.get('members',[spec.get('base_run_id')]),sota_status='not_verified',finished_at=datetime.now(timezone.utc).isoformat())
        dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();write_json(dest,row);records[identity]=row;probabilities[identity]=p
    primary=records[plan['primary_id']];np.testing.assert_allclose(probabilities[plan['primary_id']],np.mean([probabilities[f'weak_final-v1-candidate-{s}'] for s in [42,2025,2026]],axis=0),rtol=1e-10,atol=1e-12)
    comparisons=[];groups=pd.util.hash_pandas_object(raw,index=False).to_numpy()
    for identity in [plan['matched_reference_id'],plan['original_primary_id'],plan['previous_highest_secondary_id']]:
        ref=read_json(ARTIFACTS/'runs'/identity/'run.json');saved=pd.read_parquet(ref['prediction_path']);np.testing.assert_array_equal(saved.source_id,test.id);np.testing.assert_array_equal(saved.truth,truth)
        hard=probabilities[plan['primary_id']].argmax(1)
        comparisons.append(dict(reference_id=identity,delta_macro_f1=primary['metrics']['macro_f1']-ref['metrics']['macro_f1'],
            paired_rows=paired_bootstrap(truth,hard,saved.prediction,CLASSES),paired_feature_groups=paired_feature_group_bootstrap(truth,hard,saved.prediction,groups,CLASSES)))
    values=[records[f'weak_final-v1-candidate-{s}']['metrics']['macro_f1'] for s in [42,2025,2026]]
    result=dict(status='complete',study=STUDY,primary_id=plan['primary_id'],primary_macro_f1=primary['metrics']['macro_f1'],seed_values=values,seed_mean_macro_f1=float(np.mean(values)),seed_sample_std_macro_f1=float(np.std(values,ddof=1)),
        run_ids=list(records),comparisons=comparisons,new_metric_records=4,new_top_level_full_test_forwards=4,primitive_tree_full_test_forwards=18,total_unsw_official_metric_records=58,total_official_test_rounds=3,
        reviewed_meta_arm_reference=.5539,delta_to_reviewed_meta_arm_reference=primary['metrics']['macro_f1']-.5539,global_public_ceiling_verified=False,
        freeze_sha256=sha256(FREEZE),plan_sha256=sha256(PLAN),sota_claim_allowed=False,finished_at=datetime.now(timezone.utc).isoformat())
    write_json(RESEARCH/(NAME+'_official_confirmation.json'),result);progress('complete',primary_macro_f1=result['primary_macro_f1'],new_metric_records=4,total_official_metric_records=58)

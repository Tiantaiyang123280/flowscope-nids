"""Immutable first NF-v3 candidate freeze and test ledger; no test tuning."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,time,shutil
import numpy as np,pandas as pd,joblib,torch
from .nf_extension import PROCESSED,BENCHMARK,NAME,binary_metrics
from .nf_graphids_reference import load_reference,score_reference
from .paths import ROOT,RESEARCH
from .io import read_json,write_json,sha256

COHORT='nf-v1-20261101'
FREEZE=RESEARCH/'freezes'/f'{COHORT}.json'


def candidate_entries():
    rows=[]
    for seed in [42,2025,2026]:
        for role,family,path,item in [
            ('primary','normal_service_density',BENCHMARK/f'service_confirmation/seed-{seed}/validation.json',None),
            ('secondary','identity_invariant_graph_logistic',BENCHMARK/f'confirmation/seed-{seed}/validation.json','primary'),
            ('baseline','normal_pair_ttl_density',BENCHMARK/f'density_confirmation/seed-{seed}/validation.json',None),
            ('baseline','normal_graph_prototype',BENCHMARK/f'confirmation/seed-{seed}/validation.json','baseline')]:
            source=read_json(path)
            if not source or source.get('status')!='complete':raise ValueError(f'Incomplete pre-test validation: {path}')
            record=source['items'][item] if item else source
            weights=Path(record['model_path'])
            if sha256(weights)!=record['model_sha256']:raise ValueError('Candidate weights changed')
            rows.append({'id':f'{COHORT}-{family}-{seed}','model':family,'role':role,'seed':seed,
                         'model_path':str(weights),'model_sha256':sha256(weights),'threshold':float(record['threshold']),
                         'source_validation_record':str(path),'source_validation_sha256':sha256(path),
                         'validation_macro_f1':record['metrics']['macro_f1'],'validation_prediction_sha256':record['prediction_sha256']})
    path=BENCHMARK/'runs/normal_copula_extra_trees_50000-42/run.json';source=read_json(path)
    rows.append({'id':f'{COHORT}-numeric_copula-42','model':'numeric_copula','role':'baseline','seed':42,
                 **{k:source[k] for k in ['model_path','model_sha256','threshold']},'source_validation_record':str(path),'source_validation_sha256':sha256(path)})
    weights=RESEARCH/'sources/graphids_weights/GraphIDS_NF-UNSW-NB15-v3.ckpt';scaler=weights.with_name('scaler_NF-UNSW-NB15-v3.pkl')
    source=read_json(RESEARCH/'graphids_portable_plan.json')
    rows.append({'id':f'{COHORT}-graphids_portable-42','model':'graphids_portable','role':'public_checkpoint_reference','seed':42,
                 'checkpoint_path':str(weights),'checkpoint_sha256':sha256(weights),'scaler_path':str(scaler),'scaler_sha256':sha256(scaler),
                 'threshold':source['original_checkpoint_threshold'],'qualification':source['qualification']})
    assert len(rows)==14 and len({r['id'] for r in rows})==14
    return rows


def freeze():
    if FREEZE.exists():return read_json(FREEZE)
    if list((BENCHMARK/'official_runs').glob('*/run.json')):raise ValueError('An NF test ledger already exists; do not recreate the original pre-test declaration')
    entries=candidate_entries();source={p.relative_to(ROOT).as_posix():sha256(p) for p in sorted((ROOT/'flowscope').rglob('*.py'))}
    for name in ['requirements.lock.txt','scripts/confirm_nf_service.py','scripts/confirm_nf_density.py','scripts/prepare_nf_protocol.py']:
        source[name]=sha256(ROOT/name)
    snapshot=RESEARCH/'code_snapshots'/COHORT
    snapshot.mkdir(parents=True,exist_ok=False)
    for name,digest in source.items():
        dest=snapshot/name;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(ROOT/name,dest)
        if sha256(dest)!=digest:raise ValueError('Source snapshot mismatch')
    entry={'cohort_id':COHORT,'benchmark':NAME,'primary_family':'normal_service_density','primary_seeds':[42,2025,2026],
           'primary_metric':'binary_macro_f1','evaluation_count':14,'entries':entries,
           'fitting':'All model weights and thresholds fixed using normal training data and labeled validation only. No test refit or threshold optimization.',
           'test_eval_rule':'Exactly one test performance pass per listed candidate. Persist every result. Do not replace the predeclared primary with a higher secondary result.',
           'reference_qualification':'GraphIDS CPU algebraic checkpoint replay is not native DGL/CUDA; published original seed unresolved, scaler extrema agree with seed42.',
           'identity_scope':'Primary statistical model retains stable IP identities and protocol/service/TTL frequencies. Secondary graph model has no persistent IP lookup. Shared-identity and inductive claims must remain distinct.',
           'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'prepared_parquet_sha256':sha256(PROCESSED/'raw_rows.parquet'),
           'split_sha256':{str(s):sha256(PROCESSED/f'split-{s}.npz') for s in [42,2025,2026]},
           'source_sha256':source,'snapshot_path':str(snapshot),'frozen_at':datetime.now(timezone.utc).isoformat(),
           'test_performance_evaluated_before_freeze':False,'sota_claim_allowed':False,
           'public_comparison_unresolved':['GateNIDS .9998 F1/.9999 AP: metric averaging, split and GBAR label scope not released in inspected public data package','No verified global same-protocol maximum yet']}
    write_json(FREEZE,entry);print('FROZEN',FREEZE,sha256(FREEZE),flush=True);return entry


def validate_frozen_inputs(frozen):
    for name,digest in frozen['source_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError(f'Frozen source changed: {name}; replay the immutable source snapshot instead')
    if sha256(PROCESSED/'manifest.json')!=frozen['data_manifest_sha256']:raise ValueError('NF protocol manifest changed')
    if sha256(PROCESSED/'raw_rows.parquet')!=frozen['prepared_parquet_sha256']:raise ValueError('NF prepared data changed')
    for seed,digest in frozen['split_sha256'].items():
        if sha256(PROCESSED/f'split-{seed}.npz')!=digest:raise ValueError('NF partition changed')


def evaluate():
    if not FREEZE.exists():raise ValueError('Explicitly freeze complete NF candidates before any test evaluation')
    frozen=read_json(FREEZE);validate_frozen_inputs(frozen)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');records=[];digest=sha256(FREEZE)
    for candidate in frozen['entries']:
        dest=BENCHMARK/'official_runs'/candidate['id'];file=dest/'run.json';old=read_json(file)
        if old and old.get('status')=='complete':
            if old.get('freeze_sha256')!=digest:raise ValueError('Completed NF result belongs to a different freeze')
            if sha256(Path(old['prediction_path']))!=old['prediction_sha256']:raise ValueError('Completed test predictions changed')
            records.append(old);continue
        dest.mkdir(parents=True,exist_ok=True);ix=np.load(PROCESSED/f'split-{candidate["seed"]}.npz');test=frame.iloc[ix['test']]
        write_json(RESEARCH/'nf_final_progress.json',{'status':'evaluating_frozen_test','cohort_id':COHORT,'completed':len(records),'total':14,'candidate':candidate['id'],'freeze_sha256':digest})
        record={**candidate,'status':'running','evaluation':'test','benchmark':NAME,'evaluation_rows':len(test),'freeze_sha256':digest,'test_evaluation_round':1,'started_at':datetime.now(timezone.utc).isoformat()}
        write_json(file,record);start=time.perf_counter()
        try:
            if candidate['model']=='graphids_portable':
                if sha256(Path(candidate['checkpoint_path']))!=candidate['checkpoint_sha256'] or sha256(Path(candidate['scaler_path']))!=candidate['scaler_sha256']:raise ValueError('Reference weights changed')
                scaler,checkpoint,transformer=load_reference()
                if float(checkpoint['threshold'])!=candidate['threshold']:raise ValueError('Reference threshold changed')
                source,truth,score=score_reference(test,scaler,checkpoint,transformer,candidate['seed'])
            else:
                if sha256(Path(candidate['model_path']))!=candidate['model_sha256']:raise ValueError('Frozen candidate weights changed')
                model=joblib.load(candidate['model_path'])
                if model.threshold!=candidate['threshold']:raise ValueError('Frozen candidate threshold changed')
                score=model.anomaly_score(test);source=test.source_row.to_numpy();truth=test.Label.to_numpy()
            if len(score)!=len(test) or not np.isfinite(score).all():raise ValueError('Invalid frozen test score array')
            np.testing.assert_array_equal(np.sort(source),np.sort(ix['test']))
            metrics=binary_metrics(truth,score,candidate['threshold']);prediction=dest/'test_predictions.parquet'
            pd.DataFrame({'source_row':source,'truth':truth,'anomaly_score':score,'prediction':(score>candidate['threshold']).astype(np.int8)}).to_parquet(prediction,index=False)
            record.update(status='complete',metrics=metrics,inference_seconds=time.perf_counter()-start,
                          inference_seconds_scope='Model loading, whole-partition representation when applicable, scoring, metric calculation and prediction persistence; not isolated forward-pass latency',
                          prediction_path=str(prediction),prediction_sha256=sha256(prediction),finished_at=datetime.now(timezone.utc).isoformat(),sota_claim_allowed=False)
            write_json(file,record);records.append(record);print(candidate['id'],metrics['macro_f1'],metrics['pr_auc_average_precision'],flush=True)
        except Exception as exc:
            record.update(status='failed',error=str(exc),failed_at=datetime.now(timezone.utc).isoformat());write_json(file,record);raise
    primary=[r for r in records if r['role']=='primary'];values=[r['metrics']['macro_f1'] for r in primary]
    result={'status':'complete','cohort_id':COHORT,'benchmark':NAME,'freeze_path':str(FREEZE),'freeze_sha256':digest,
            'predeclared_primary_family':frozen['primary_family'],'primary_seeds':frozen['primary_seeds'],
            'primary_macro_f1_mean':float(np.mean(values)),'primary_macro_f1_std':float(np.std(values,ddof=1)),
            'primary_AP_mean':float(np.mean([r['metrics']['pr_auc_average_precision'] for r in primary])),
            'evaluations':len(records),'runs':records,'test_evaluation_round':1,'test_performance_evaluated':True,'sota_claim_allowed':False,
            'public_comparison_unresolved':frozen['public_comparison_unresolved'],'finished_at':datetime.now(timezone.utc).isoformat()}
    write_json(RESEARCH/'nf_official_confirmation.json',result);write_json(RESEARCH/'nf_final_progress.json',{k:v for k,v in result.items() if k!='runs'});return result


if __name__=='__main__':
    from flowscope.nf_final import freeze,evaluate
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','test']);args=parser.parse_args()
    result=freeze() if args.action=='freeze' else evaluate();print({k:v for k,v in result.items() if k not in ['entries','runs','source_sha256']})

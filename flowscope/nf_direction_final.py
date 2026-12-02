"""Second disclosed NF test cohort, one validation-selected graph family, three seeds."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,time,shutil
import joblib,numpy as np,pandas as pd
from .paths import ROOT,RESEARCH
from .io import read_json,write_json,sha256
from .nf_extension import NAME,PROCESSED,BENCHMARK,binary_metrics

COHORT='nf-v2-direction-20261102'
FREEZE=RESEARCH/'freezes'/f'{COHORT}.json'
SOURCES=['flowscope/nf_direction_final.py','flowscope/nf_direction_challenge.py','flowscope/nf_extension.py','flowscope/paths.py','flowscope/io.py','requirements.lock.txt']


def freeze():
    if FREEZE.exists():raise ValueError('This cohort was already frozen; never overwrite an existing test declaration')
    confirmation=read_json(RESEARCH/'nf_direction_confirmation_validation.json');assert confirmation['status']=='complete' and confirmation['seeds']==[42,2025,2026]
    records=sorted(confirmation['runs'],key=lambda r:r['seed']);candidates=[]
    for r in records:
        assert r['evaluation']=='validation' and not r['test_performance_evaluated']
        for pathkey,hashkey in [('model_path','model_sha256'),('prediction_path','prediction_sha256')]:assert sha256(Path(r[pathkey]))==r[hashkey]
        model=joblib.load(r['model_path']);assert model.direction=='both' and model.estimator.min_samples_leaf==1 and model.estimator.n_estimators==512
        candidates.append({'seed':r['seed'],'validation_run_id':r['id'],'model_path':r['model_path'],'model_sha256':r['model_sha256'],'threshold':model.threshold,'validation_metrics':r['metrics']})
    dest=RESEARCH/'code_snapshots'/COHORT;sources={}
    for relative in SOURCES:
        target=dest/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/relative,target);sources[relative]=sha256(target)
    declaration={'cohort_id':COHORT,'benchmark':NAME,'phase':'second_disclosed_test_cohort','frozen_at':datetime.now(timezone.utc).isoformat(),
                 'prior_test_evaluations':14,'new_predeclared_evaluations':3,'candidates':candidates,'primary_for_this_cohort':'One fixed bidirectional normal graph ExtraTrees family, mean Macro-F1 over seeds42/2025/2026',
                 'prior_primary_unchanged':'nf-v1-20261101 service-density primary remains unchanged; do not relabel the new model as selected before first test',
                 'selection':'15 direction/estimator development recipes on validation42, then same selected family confirmed on validation2025/2026. No test sample-level errors were used to fit/select this candidate.',
                 'qualification':'Original test labels and first-cohort aggregate results were previously opened. This is not a new blind holdout; all test rounds disclosed. Cross-seed repeated row reuse remains.',
                 'source_sha256':sources,'prepared_manifest_sha256':sha256(PROCESSED/'manifest.json'),
                 'confirmation_sha256':sha256(RESEARCH/'nf_direction_confirmation_validation.json'),'test_performance_evaluated_at_freeze':False,'sota_claim_allowed':False}
    write_json(FREEZE,declaration);print('Frozen',COHORT,sha256(FREEZE),flush=True);return declaration


def test():
    declaration=read_json(FREEZE)
    if not declaration:raise ValueError('Freeze before evaluating any test predictions')
    for relative,digest in declaration['source_sha256'].items():
        assert sha256(ROOT/relative)==digest and sha256(RESEARCH/'code_snapshots'/COHORT/relative)==digest,relative
    assert sha256(PROCESSED/'manifest.json')==declaration['prepared_manifest_sha256']
    assert sha256(RESEARCH/'nf_direction_confirmation_validation.json')==declaration['confirmation_sha256']
    frame=None;rows=[]
    for candidate in declaration['candidates']:
        seed=candidate['seed'];id=f'{COHORT}-bidirectional-extra-trees-{seed}';dest=BENCHMARK/'official_runs'/id;dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
        if old and old['status']=='complete':
            assert old['freeze_sha256']==sha256(FREEZE) and sha256(Path(old['prediction_path']))==old['prediction_sha256'];rows.append(old);continue
        started=time.perf_counter();assert sha256(Path(candidate['model_path']))==candidate['model_sha256'];model=joblib.load(candidate['model_path']);assert model.threshold==candidate['threshold']
        ix=np.load(PROCESSED/f'split-{seed}.npz');assert not np.intersect1d(ix['validation'],ix['test']).size
        if frame is None:frame=pd.read_parquet(PROCESSED/'raw_rows.parquet')
        evaluation=frame.iloc[ix['test']];score=model.anomaly_score(evaluation);metrics=binary_metrics(evaluation.Label,score,model.threshold)
        prediction=dest/'test_predictions.parquet';pd.DataFrame({'source_row':evaluation.source_row.to_numpy(),'truth':evaluation.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
        record={'id':id,'cohort_id':COHORT,'benchmark':NAME,'seed':seed,'model':'bidirectional_graph_extra_trees','role':'second_cohort_primary','evaluation':'test','status':'complete','metrics':metrics,
                'threshold':model.threshold,'model_path':candidate['model_path'],'model_sha256':candidate['model_sha256'],'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'freeze_sha256':sha256(FREEZE),
                'elapsed_seconds':time.perf_counter()-started,'host_id_lookup':False,'requires_whole_graph':True,'test_round':2,'test_performance_evaluated':True,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'run.json',record);rows.append(record);print(seed,metrics['macro_f1'],metrics['pr_auc_average_precision'],metrics['confusion_matrix'],flush=True)
    values=[r['metrics']['macro_f1'] for r in rows];summary={'cohort_id':COHORT,'status':'complete','runs':rows,'seeds':[42,2025,2026],
        'primary_macro_f1_mean':float(np.mean(values)),'primary_macro_f1_std':float(np.std(values,ddof=1)),
        'all_nf_test_evaluations_to_date':17,'test_performance_evaluated':True,'sota_claim_allowed':False,'qualification':declaration['qualification'],'freeze_sha256':sha256(FREEZE),'finished_at':datetime.now(timezone.utc).isoformat()}
    write_json(RESEARCH/'nf_direction_official_confirmation.json',summary);print({k:v for k,v in summary.items() if k!='runs'});return summary


if __name__=='__main__':
    from flowscope.nf_direction_final import freeze,test
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','test']);args=parser.parse_args();freeze() if args.action=='freeze' else test()

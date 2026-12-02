"""Predeclared multi-seed validation and separately frozen NF-v3 test evaluation."""
from datetime import datetime, timezone
from pathlib import Path
import argparse, time
import joblib, numpy as np, pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .nf_extension import PROCESSED, BENCHMARK, NAME, numeric_frame, threshold_500, binary_metrics, IPS
from .nf_graph import graph_context, GraphSupportBundle
from .nf_link import synthetic_training_graph, LinkGraphBundle
from .paths import RESEARCH
from .io import read_json, write_json, sha256


def now(): return datetime.now(timezone.utc).isoformat()


def validate():
    source=read_json(RESEARCH/'nf_link_development.json')
    if source['selected_development_run_id']!='graph_link_logistic_aug0-42':
        raise ValueError('Selected development recipe differs; create a new study')
    manifest=read_json(PROCESSED/'manifest.json')
    plan={'benchmark':NAME,'phase':'multi_seed_validation_before_any_test',
          'primary':'graph_role_logistic','seeds':[42,2025,2026], 'additional_reference_checkpoint_seed':24,
          'classifier':{'C':1.,'max_iter':1500,'solver':'lbfgs'},
          'training':'Benign training only; full normal graph, no augmented replicas. Normal pair weights sqrt(frequency); synthetic nonedges uniform, equal class mass.',
          'representation':'98 numeric incoming-mean source/destination node attributes; no persistent host identities',
          'baseline':'Identity-invariant nearest raw normal graph prototype, independently thresholded on the same validation partition',
          'threshold':'500 float32 evenly spaced validation score min/max, first maximum binary Macro-F1, score>threshold',
          'test_rule':'No test scoring in this command. Separate immutable candidate/model/prediction/data/code freeze required.',
          'source_development_sha256':sha256(RESEARCH/'nf_link_development.json'),
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),
          'source_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ['nf_confirmation.py','nf_link.py','nf_graph.py','nf_extension.py']},
          'declared_at':now(), 'test_performance_evaluated':False,'sota_claim_allowed':False}
    path=RESEARCH/'nf_confirmation_plan.json'
    if path.exists():
        old=read_json(path)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Confirmation plan changed')
    else:write_json(path,plan)
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');rows=[]
    for seed in plan['seeds']+[24]:
        record=BENCHMARK/'confirmation'/f'seed-{seed}'/'validation.json'
        old=read_json(record)
        if old and old.get('status')=='complete' and old['plan_sha256']==sha256(path):rows.append(old);continue
        start=time.perf_counter();ix=np.load(PROCESSED/f'split-{seed}.npz')
        fit=frame.iloc[ix['train_benign']];evaluation=frame.iloc[ix['validation']]
        scaler=MinMaxScaler().fit(numeric_frame(fit,manifest['edge_numeric_features']))
        # folds=1 produces two identical replicas; only the full graph is used.
        replica,info=synthetic_training_graph(fit,manifest['edge_numeric_features'],scaler,folds=1,seed=seed)
        x,y,w=replica[0];w=w/w.mean()
        estimator=Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression(**plan['classifier'],random_state=seed))])
        with threadpool_limits(limits=4):estimator.fit(x,y,classifier__sample_weight=w)
        primary=LinkGraphBundle(estimator,manifest['edge_numeric_features'],scaler)
        prototypes,_,_,_=graph_context(fit,manifest['edge_numeric_features'],scaler)
        baseline=GraphSupportBundle('prototype_raw',manifest['edge_numeric_features'],scaler,prototypes,np.zeros(98),np.ones(98))
        items={}
        for name,model in [('primary',primary),('baseline',baseline)]:
            score=model.anomaly_score(evaluation);model.threshold,_=threshold_500(evaluation.Label,score)
            metrics=binary_metrics(evaluation.Label,score,model.threshold)
            renamed=evaluation.copy();hosts=np.unique(np.concatenate([renamed[c].astype(str).to_numpy() for c in IPS]))
            permutation=np.random.default_rng(2026).permutation(len(hosts));mapping={v:f'independent_{permutation[i]}' for i,v in enumerate(hosts)}
            for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
            rename_score=model.anomaly_score(renamed)
            np.testing.assert_allclose(rename_score,score,rtol=0,atol=1e-7)
            np.testing.assert_array_equal(rename_score>model.threshold,score>model.threshold)
            model.metadata={'protocol':NAME,'seed':seed,'role':name,'confirmation_plan_sha256':sha256(path),'whole_partition_context_required':True}
            dest=record.parent;dest.mkdir(parents=True,exist_ok=True);weights=dest/f'{name}.joblib';joblib.dump(model,weights,compress=3)
            reload=joblib.load(weights).anomaly_score(evaluation);np.testing.assert_array_equal(reload,score)
            prediction=dest/f'{name}_validation.parquet'
            pd.DataFrame({'source_row':evaluation.source_row.to_numpy(),'truth':evaluation.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
            items[name]={'metrics':metrics,'threshold':model.threshold,'model_path':str(weights),'model_sha256':sha256(weights),
                         'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'host_rename_max_difference':float(np.max(abs(score-rename_score))),
                         'full_graph_reload_max_difference':float(np.max(abs(reload-score)))}
        r={'status':'complete','seed':seed,'benchmark':NAME,'evaluation':'validation','plan_sha256':sha256(path),'items':items,
           'normal_training_rows':len(fit),'evaluation_rows':len(evaluation),'training_graph':info,'elapsed_seconds':time.perf_counter()-start,
           'finished_at':now(),'test_performance_evaluated':False,'sota_claim_allowed':False}
        write_json(record,r);rows.append(r)
        write_json(RESEARCH/'nf_confirmation_progress.json',{'status':'running','completed':len(rows),'total':4,'latest_seed':seed,'test_performance_evaluated':False})
        print({'seed':seed,'primary':items['primary']['metrics']['macro_f1'],'baseline':items['baseline']['metrics']['macro_f1']},flush=True)
    summary={'benchmark':NAME,'status':'complete','evaluation':'validation','plan_sha256':sha256(path),'seeds':plan['seeds'],
             'primary_macro_f1_mean':float(np.mean([r['items']['primary']['metrics']['macro_f1'] for r in rows if r['seed'] in plan['seeds']])),
             'primary_macro_f1_std':float(np.std([r['items']['primary']['metrics']['macro_f1'] for r in rows if r['seed'] in plan['seeds']],ddof=1)),
             'runs':rows,'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':now()}
    write_json(RESEARCH/'nf_confirmation_validation.json',summary);write_json(RESEARCH/'nf_confirmation_progress.json',summary)
    return summary


if __name__=='__main__':
    from flowscope.nf_confirmation import validate
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['validate']);args=parser.parse_args()
    result=validate();print({k:v for k,v in result.items() if k!='runs'})

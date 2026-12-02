"""Confirm the validation-selected bidirectional numeric graph challenger only."""
from pathlib import Path
from datetime import datetime,timezone
import time
import numpy as np,pandas as pd,joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_direction_challenge import contexts,DirectionBundle
from .nf_extension import NAME,PROCESSED,BENCHMARK,IPS,numeric_frame,threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def validate():
    development=read_json(RESEARCH/'nf_direction_challenge_validation.json');chosen=next(r for r in development['runs'] if r['id']==development['selected_development_id'])
    assert chosen['direction']=='both' and chosen['model']=='extra_trees' and chosen['recipe_parameter']==1
    seeds=[42,2025,2026];params={'n_estimators':512,'max_features':.7,'min_samples_leaf':1,'n_jobs':4}
    plan={'benchmark':NAME,'phase':'post_first_test_validation_confirmation','seeds':seeds,'selected_development_id':chosen['id'],
          'development_plan_sha256':chosen['plan_sha256'],'development_result_sha256':sha256(RESEARCH/'nf_direction_challenge_validation.json'),
          'fixed_direction':'both','fixed_estimator':params,'seed42':'Reuse immutable selected development model and validation predictions, no refit',
          'threshold':'Validation500float32 first maximum Macro-F1; no test scoring, no new recipe selection',
          'first_test_already_opened':True,'source_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ['nf_direction_confirm.py','nf_direction_challenge.py','nf_extension.py']},
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    file=RESEARCH/'nf_direction_confirmation_plan.json'
    if not file.exists():write_json(file,plan)
    elif any(read_json(file).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Direction confirmation plan changed')
    for key,hashkey in [('model_path','model_sha256'),('prediction_path','prediction_sha256')]:assert sha256(Path(chosen[key]))==chosen[hashkey]
    rows=[chosen];frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');numeric=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    for seed in seeds[1:]:
        dest=BENCHMARK/'direction_confirmation'/f'seed-{seed}';dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
        if old and old['plan_sha256']==sha256(file):rows.append(old);continue
        started=time.perf_counter();ix=np.load(PROCESSED/f'split-{seed}.npz');train=frame.iloc[ix['train_benign']];val=frame.iloc[ix['validation']];scaler=MinMaxScaler().fit(numeric_frame(train,numeric))
        profiles,pairs,_,frequency,normal=contexts(train,numeric,scaler,'both');known={tuple(p) for p in pairs}
        absent=np.asarray([(i,j) for i in range(len(profiles)) for j in range(len(profiles)) if (i,j) not in known])
        synthetic=np.column_stack([profiles[absent[:,0]],profiles[absent[:,1]]]).astype(np.float32)
        encoded=lambda a:np.ascontiguousarray(a).view(np.dtype((np.void,a.shape[1]*a.dtype.itemsize))).ravel()
        synthetic=synthetic[~np.isin(encoded(synthetic),encoded(normal))];x=np.r_[normal,synthetic];y=np.r_[np.zeros(len(normal),dtype=np.int8),np.ones(len(synthetic),dtype=np.int8)]
        w=np.r_[np.sqrt(frequency)/np.sqrt(frequency).sum(),np.full(len(synthetic),1/len(synthetic))];w/=w.mean()
        estimator=ExtraTreesClassifier(**params,random_state=seed)
        with threadpool_limits(limits=4):estimator.fit(x,y,sample_weight=w)
        model=DirectionBundle(estimator,scaler,numeric,'both');score=model.anomaly_score(val);model.threshold,_=threshold_500(val.Label,score);metrics=binary_metrics(val.Label,score,model.threshold)
        model.metadata={'protocol':NAME,'seed':seed,'plan_sha256':sha256(file),'host_id_lookup':False,'first_test_already_opened':True,'synthetic_targets':'normal-pair-vs-absent-pair, not real attack classification'}
        weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);np.testing.assert_array_equal(joblib.load(weights).anomaly_score(val),score)
        renamed=val.copy();mapping={v:'new-network-'+str(i) for i,v in enumerate(pd.unique(pd.concat([val[c].astype(str) for c in IPS])))}
        for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
        np.testing.assert_array_equal(model.anomaly_score(renamed),score)
        prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':val.source_row.to_numpy(),'truth':val.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
        record={'id':f'direction-confirmation-{seed}','model':'bidirectional_graph_extra_trees','benchmark':NAME,'seed':seed,'status':'complete','evaluation':'validation','metrics':metrics,'threshold':model.threshold,
                'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(file),
                'elapsed_seconds':time.perf_counter()-started,'host_renaming_scores_bitwise_equal':True,'full_graph_reload_bitwise_equal':True,
                'first_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'run.json',record);rows.append(record);print(seed,metrics['macro_f1'],metrics['pr_auc_average_precision'],flush=True)
    result={'status':'complete','seeds':seeds,'validation_macro_f1_mean':float(np.mean([r['metrics']['macro_f1'] for r in rows])),'validation_macro_f1_std':float(np.std([r['metrics']['macro_f1'] for r in rows],ddof=1)),
            'runs':rows,'plan_sha256':sha256(file),'first_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_direction_confirmation_validation.json',result);print({k:v for k,v in result.items() if k!='runs'});return result


if __name__=='__main__':
    from flowscope.nf_direction_confirm import validate
    validate()

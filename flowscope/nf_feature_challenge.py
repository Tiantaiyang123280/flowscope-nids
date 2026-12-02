"""Training-importance feature reduction for the inductive NF graph family."""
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


def develop():
    confirmation=read_json(RESEARCH/'nf_direction_confirmation_validation.json');base=next(r for r in confirmation['runs'] if r['seed']==42)
    assert sha256(Path(base['model_path']))==base['model_sha256'];original=joblib.load(base['model_path']);numeric=original.numeric_features
    importance=original.estimator.feature_importances_.reshape(4,len(numeric)).sum(axis=0);ranking=np.argsort(-importance,kind='stable');sizes=[2,4,8,16,24,32]
    selected={str(size):[numeric[i] for i in sorted(ranking[:size])] for size in sizes}
    plan={'benchmark':NAME,'phase':'post_second_test_validation_development','seed':42,'second_test_already_opened':True,
          'training_importance_source_model_sha256':base['model_sha256'],'importance':'Sum four train-fitted ExtraTrees source/destination incoming/outgoing importance channels for each raw edge field',
          'ranked_training_features':[{'feature':numeric[i],'importance':float(importance[i])} for i in ranking],'feature_sizes':sizes,'selected_features':selected,
          'family':'Same fixed bidirectional graph ExtraTrees512, max_features.7, min_samples_leaf1, random_state42; normal observed pairs vs synthetic non-edges only',
          'threshold':'500float32 validation min/max thresholds, first maximum binary Macro-F1, strict score>threshold',
          'selection':'Validation Macro-F1, then AP, then smaller feature count; compare49-field reference. Do not open new tests in this command.',
          'source_sha256':sha256(Path(__file__)),'direction_source_sha256':sha256(Path(__file__).with_name('nf_direction_challenge.py')),
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    file=RESEARCH/'nf_feature_challenge_plan.json'
    if not file.exists():write_json(file,plan)
    elif any(read_json(file).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Feature challenge changed')
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');train=frame.iloc[ix['train_benign']];val=frame.iloc[ix['validation']];rows=[]
    for size in sizes:
        id=f'graph_training_importance_top{size}-42';dest=BENCHMARK/'feature_challenge'/id;dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
        if old and old['plan_sha256']==sha256(file):rows.append(old);continue
        started=time.perf_counter();features=selected[str(size)];scaler=MinMaxScaler().fit(numeric_frame(train,features));profiles,pairs,_,frequency,normal=contexts(train,features,scaler,'both')
        known={tuple(p) for p in pairs};absent=np.asarray([(i,j) for i in range(len(profiles)) for j in range(len(profiles)) if (i,j) not in known]);synthetic=np.column_stack([profiles[absent[:,0]],profiles[absent[:,1]]]).astype(np.float32)
        encoded=lambda a:np.ascontiguousarray(a).view(np.dtype((np.void,a.shape[1]*a.dtype.itemsize))).ravel()
        synthetic=synthetic[~np.isin(encoded(synthetic),encoded(normal))];x=np.r_[normal,synthetic];y=np.r_[np.zeros(len(normal),dtype=np.int8),np.ones(len(synthetic),dtype=np.int8)]
        w=np.r_[np.sqrt(frequency)/np.sqrt(frequency).sum(),np.full(len(synthetic),1/len(synthetic))];w/=w.mean()
        estimator=ExtraTreesClassifier(n_estimators=512,max_features=.7,min_samples_leaf=1,n_jobs=4,random_state=42)
        with threadpool_limits(limits=4):estimator.fit(x,y,sample_weight=w)
        fit_seconds=time.perf_counter()-started;model=DirectionBundle(estimator,scaler,features,'both');before=time.perf_counter();score=model.anomaly_score(val);inference_seconds=time.perf_counter()-before
        model.threshold,_=threshold_500(val.Label,score);metrics=binary_metrics(val.Label,score,model.threshold);model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(file),'host_id_lookup':False,'second_test_already_opened':True,'training_only_feature_importance':True}
        weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);np.testing.assert_array_equal(joblib.load(weights).anomaly_score(val),score)
        renamed=val.copy();mapping={v:'renamed-host-'+str(i) for i,v in enumerate(pd.unique(pd.concat([val[c].astype(str) for c in IPS])))}
        for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
        np.testing.assert_array_equal(model.anomaly_score(renamed),score)
        prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':val.source_row.to_numpy(),'truth':val.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
        record={'id':id,'benchmark':NAME,'model':'training_importance_graph_extra_trees','seed':42,'evaluation':'validation','status':'complete','raw_edge_feature_count':size,'graph_representation_feature_count':4*size,'numeric_features':features,
                'metrics':metrics,'threshold':model.threshold,'train_and_graph_seconds':fit_seconds,'validation_full_graph_inference_seconds':inference_seconds,'model_bytes':weights.stat().st_size,
                'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(file),
                'host_renaming_scores_bitwise_equal':True,'whole_graph_reload_bitwise_equal':True,'second_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'run.json',record);rows.append(record);print(size,metrics['macro_f1'],metrics['pr_auc_average_precision'],features,flush=True)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision'],-r['raw_edge_feature_count']),reverse=True)
    write_json(RESEARCH/'nf_feature_challenge_validation.json',{'status':'complete','selected_development_id':ranking[0]['id'],'reference49_validation_metrics':base['metrics'],'runs':rows,'test_performance_evaluated':False,'sota_claim_allowed':False});return rows


if __name__=='__main__':
    from flowscope.nf_feature_challenge import develop
    develop()

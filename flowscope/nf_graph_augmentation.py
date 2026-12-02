"""Finite validation-only training graph subsampling study, after two disclosed test rounds."""
from pathlib import Path
from datetime import datetime,timezone
import time,gc
import numpy as np,pandas as pd,joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_direction_challenge import contexts,DirectionBundle
from .nf_extension import NAME,PROCESSED,BENCHMARK,IPS,numeric_frame,threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def training_replica(frame,numeric,scaler,full_pairs):
    profiles,pairs,_,frequency,normal=contexts(frame,numeric,scaler,'both')
    hosts=np.unique(np.concatenate([frame[c].astype(str).to_numpy() for c in IPS]))
    # Full-training known normal pairs cannot be mislabeled negative merely because a fold omitted them.
    absent=np.asarray([(i,j) for i in range(len(profiles)) for j in range(len(profiles)) if (hosts[i],hosts[j]) not in full_pairs])
    synthetic=np.column_stack([profiles[absent[:,0]],profiles[absent[:,1]]]).astype(np.float32)
    encoded=lambda a:np.ascontiguousarray(a).view(np.dtype((np.void,a.shape[1]*a.dtype.itemsize))).ravel()
    synthetic=synthetic[~np.isin(encoded(synthetic),encoded(normal))]
    x=np.r_[normal,synthetic];y=np.r_[np.zeros(len(normal),dtype=np.int8),np.ones(len(synthetic),dtype=np.int8)]
    w=np.r_[np.sqrt(frequency)/np.sqrt(frequency).sum(),np.full(len(synthetic),1/len(synthetic))]
    return x,y,w


def develop():
    seed=42;folds=[4,8,16];feature_fractions=[.7,1.];reference=next(r for r in read_json(RESEARCH/'nf_direction_confirmation_validation.json')['runs'] if r['seed']==42)
    plan={'benchmark':NAME,'phase':'post_second_test_validation_development','seed':seed,'fold_counts':folds,'max_features':feature_fractions,
          'hypothesis':'Normal graph means vary when evaluation graphs contain fewer edges. Learn stable role compatibility from full normal training graph plus balanced disjoint normal training graph partitions.',
          'fitting':'Benign training only. Each replica has its actually observed normal pairs target0; synthetic pairs exclude every normal pair observed in full training. Exact numeric representation conflicts removed. Each replica has normal and synthetic total mass1 each.',
          'partitioning':'For each fold count, independently seeded default_rng(seed).permutation(arange(n)%folds), balanced edge counts; no validation edges used in augmentation.',
          'fixed_family':'Bidirectional196 numeric mean features, ExtraTrees512, minleaf1, random_state42,4threads; train-fitted MinMax49 and eval clip[-10,10]',
          'threshold':'500float32 validation min/max candidates, first maximum Macro-F1, strict greater',
          'selection':'Validation Macro-F1 then AP. Screen for >=0.00002 Macro-F1 gain or tied Macro-F1 with >=0.0001 AP gain over fixed reference. Any new test promotion requires separate three-seed validation mean improvement>=0.00002 and no seed loss>0.0001.',
          'reference_validation_run_id':reference['id'],'reference_model_sha256':reference['model_sha256'],'reference_validation_metrics':reference['metrics'],
          'first_and_second_test_already_opened':True,'source_sha256':sha256(Path(__file__)),'direction_source_sha256':sha256(Path(__file__).with_name('nf_direction_challenge.py')),
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    file=RESEARCH/'nf_graph_augmentation_plan.json'
    if not file.exists():write_json(file,plan)
    elif any(read_json(file).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Graph augmentation plan changed')
    numeric=read_json(PROCESSED/'manifest.json')['edge_numeric_features'];frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');train=frame.iloc[ix['train_benign']];val=frame.iloc[ix['validation']]
    scaler=MinMaxScaler().fit(numeric_frame(train,numeric));full_pairs=set(zip(train[IPS[0]].astype(str),train[IPS[1]].astype(str)))
    full=training_replica(train,numeric,scaler,full_pairs);*_,inverse,_,validation=contexts(val,numeric,scaler,'both');rows=[]
    for count in folds:
        started=time.perf_counter();rng=np.random.default_rng(seed);partition=rng.permutation(np.arange(len(train))%count);replicas=[full]
        for fold in range(count):replicas.append(training_replica(train.iloc[np.flatnonzero(partition==fold)],numeric,scaler,full_pairs))
        x=np.concatenate([r[0] for r in replicas]);y=np.concatenate([r[1] for r in replicas]);w=np.concatenate([r[2] for r in replicas]);w/=w.mean();graph_seconds=time.perf_counter()-started
        print('Training replicas',count,'examples',len(x),flush=True)
        for fraction in feature_fractions:
            id=f'bidirectional_aug{count}_features{fraction}-42';dest=BENCHMARK/'augmentation_challenge'/id;dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
            if old and old['plan_sha256']==sha256(file):rows.append(old);continue
            started=time.perf_counter();estimator=ExtraTreesClassifier(n_estimators=512,min_samples_leaf=1,max_features=fraction,n_jobs=4,random_state=seed)
            with threadpool_limits(limits=4):estimator.fit(x,y,sample_weight=w)
            model=DirectionBundle(estimator,scaler,numeric,'both');score=np.asarray(estimator.predict_proba(validation)[:,1],dtype=np.float32)[inverse]
            model.threshold,_=threshold_500(val.Label,score);metrics=binary_metrics(val.Label,score,model.threshold);model.metadata={'protocol':NAME,'seed':seed,'plan_sha256':sha256(file),'host_id_lookup':False,'augmentation_folds':count,'first_and_second_test_already_opened':True}
            weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);np.testing.assert_array_equal(joblib.load(weights).anomaly_score(val),score)
            renamed=val.copy();mapping={v:'new-host-'+str(i) for i,v in enumerate(pd.unique(pd.concat([val[c].astype(str) for c in IPS])))}
            for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
            np.testing.assert_array_equal(model.anomaly_score(renamed),score)
            prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':val.source_row.to_numpy(),'truth':val.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
            r={'id':id,'benchmark':NAME,'model':'augmented_bidirectional_graph_extra_trees','seed':seed,'status':'complete','evaluation':'validation','augmentation_folds':count,'max_features':fraction,'auxiliary_training_examples':len(x),
               'metrics':metrics,'threshold':model.threshold,'shared_graph_seconds':graph_seconds,'train_and_verify_seconds':time.perf_counter()-started,
               'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(file),
               'host_renaming_scores_bitwise_equal':True,'whole_graph_reload_bitwise_equal':True,'first_and_second_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
            write_json(dest/'run.json',r);rows.append(r);print(id,metrics['macro_f1'],metrics['pr_auc_average_precision'],flush=True)
        del replicas,x,y,w;gc.collect()
    best=max(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']));gain=best['metrics']['macro_f1']-reference['metrics']['macro_f1'];apgain=best['metrics']['pr_auc_average_precision']-reference['metrics']['pr_auc_average_precision']
    qualified=gain>=.00002 or (abs(gain)<1e-12 and apgain>=.0001)
    result={'status':'complete','selected_development_id':best['id'],'screening_qualified':qualified,'macro_f1_gain':gain,'average_precision_gain':apgain,'runs':rows,'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_graph_augmentation_validation.json',result);return result


if __name__=='__main__':
    from flowscope.nf_graph_augmentation import develop
    develop()

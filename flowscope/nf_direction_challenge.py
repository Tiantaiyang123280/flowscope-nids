"""Post-first-test development: numeric incoming/outgoing graph roles, no IP lookup."""
from pathlib import Path
from dataclasses import dataclass,field
from datetime import datetime,timezone
import time
import numpy as np,pandas as pd,joblib
from sklearn.preprocessing import MinMaxScaler,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_extension import NAME,PROCESSED,BENCHMARK,IPS,numeric_frame,threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def contexts(frame,numeric,scaler,direction):
    n=len(frame);nodes,codes=np.unique(np.concatenate([frame[c].astype(str).to_numpy() for c in IPS]),return_inverse=True)
    src,dst=codes[:n],codes[n:];x=np.clip(scaler.transform(numeric_frame(frame,numeric)),-10,10).astype(np.float32)
    roles=[]
    for which in (['incoming','outgoing'] if direction=='both' else [direction]):
        targets=dst if which=='incoming' else src;count=np.bincount(targets,minlength=len(nodes));h=np.zeros((len(nodes),len(numeric)))
        for col in range(len(numeric)):
            total=np.bincount(targets,weights=x[:,col],minlength=len(nodes));h[:,col]=np.divide(total,count,out=np.zeros(len(nodes)),where=count>0)
        roles.append(h)
    profiles=np.column_stack(roles);pairs,inverse,frequency=np.unique(np.column_stack([src,dst]),axis=0,return_inverse=True,return_counts=True)
    representation=np.column_stack([profiles[pairs[:,0]],profiles[pairs[:,1]]]).astype(np.float32)
    return profiles,pairs,inverse,frequency,representation


@dataclass
class DirectionBundle:
    estimator:object
    scaler:object
    numeric_features:list
    direction:str
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True
    def anomaly_score(self,frame):
        *_,inverse,frequency,x=contexts(frame,self.numeric_features,self.scaler,self.direction)
        return np.asarray(self.estimator.predict_proba(x)[:,1],dtype=np.float32)[inverse]


def develop():
    seed=42;directions=['incoming','outgoing','both'];recipes=[('logistic',c) for c in [.1,1.,10.]]+[('extra_trees',m) for m in [1,4]]
    plan={'benchmark':NAME,'phase':'post_first_test_validation_development','first_test_already_opened':True,'seed':seed,
          'directions':directions,'recipes':recipes,'normalization':'49 numeric benign-training MinMax only; evaluation clip[-10,10]',
          'graph':'Numeric incoming and/or outgoing edge means per node, concatenate source/destination roles; per-partition unlabeled graph context, no IP string/ID lookup in package.',
          'auxiliary_targets':'Observed normal training pairs0, absent normal-node pairs1, exact duplicate numeric negative representations matching positive representations removed. No actual attack training examples.',
          'weights':'Normal pairs sqrtfrequency normalized mass1, synthetic negative representations uniform mass1',
          'logistic':'StandardScaler train-only, C per recipe, max_iter2000; ExtraTrees512trees max_features.7 minleaf per recipe,4threads',
          'threshold':'500float32 validation min/max thresholds, first maximum Macro-F1; strict score>threshold',
          'selection':'Validation Macro-F1 then AP; frozen first cohort remains unchanged; no new test invocation in this command.',
          'source_sha256':sha256(Path(__file__)),'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    file=RESEARCH/'nf_direction_challenge_plan.json'
    if not file.exists():write_json(file,plan)
    elif any(read_json(file).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Directional graph plan changed')
    numeric=read_json(PROCESSED/'manifest.json')['edge_numeric_features'];frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');train=frame.iloc[ix['train_benign']];val=frame.iloc[ix['validation']]
    scaler=MinMaxScaler().fit(numeric_frame(train,numeric));rows=[]
    for direction in directions:
        profiles,pairs,_,frequency,normal=contexts(train,numeric,scaler,direction)
        if len(profiles)>1000:raise ValueError('Exhaustive synthetic pairing is restricted to small NF-UNSW graphs')
        pairs_present={tuple(p) for p in pairs};absent=np.asarray([(i,j) for i in range(len(profiles)) for j in range(len(profiles)) if (i,j) not in pairs_present])
        synthetic=np.column_stack([profiles[absent[:,0]],profiles[absent[:,1]]]).astype(np.float32)
        encoded=lambda a:np.ascontiguousarray(a).view(np.dtype((np.void,a.shape[1]*a.dtype.itemsize))).ravel()
        synthetic=synthetic[~np.isin(encoded(synthetic),encoded(normal))]
        x=np.r_[normal,synthetic];y=np.r_[np.zeros(len(normal),dtype=np.int8),np.ones(len(synthetic),dtype=np.int8)]
        w=np.r_[np.sqrt(frequency)/np.sqrt(frequency).sum(),np.full(len(synthetic),1/len(synthetic))];w/=w.mean()
        *_,inverse,_,validation=contexts(val,numeric,scaler,direction)
        for family,param in recipes:
            id=f'direction_{direction}_{family}_{param}-42';dest=BENCHMARK/'direction_challenge'/id;dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
            if old and old['plan_sha256']==sha256(file):rows.append(old);continue
            before=time.perf_counter()
            if family=='logistic':estimator=Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression(C=param,max_iter=2000,random_state=seed))]);kwargs={'classifier__sample_weight':w}
            else:estimator=ExtraTreesClassifier(n_estimators=512,max_features=.7,min_samples_leaf=param,n_jobs=4,random_state=seed);kwargs={'sample_weight':w}
            with threadpool_limits(limits=4):estimator.fit(x,y,**kwargs)
            model=DirectionBundle(estimator,scaler,numeric,direction);score=np.asarray(estimator.predict_proba(validation)[:,1],dtype=np.float32)[inverse]
            model.threshold,_=threshold_500(val.Label,score);metrics=binary_metrics(val.Label,score,model.threshold)
            model.metadata={'protocol':NAME,'seed':seed,'plan_sha256':sha256(file),'host_id_lookup':False,'first_test_already_opened':True}
            weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);reload=joblib.load(weights).anomaly_score(val);np.testing.assert_array_equal(reload,score)
            renamed=val.copy();mapping={v:'independent-'+str(i) for i,v in enumerate(pd.unique(pd.concat([val[c].astype(str) for c in IPS])))}
            for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
            np.testing.assert_array_equal(model.anomaly_score(renamed),score)
            prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':val.source_row.to_numpy(),'truth':val.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
            record={'id':id,'model':family,'recipe_parameter':param,'direction':direction,'benchmark':NAME,'seed':seed,'evaluation':'validation','status':'complete','metrics':metrics,'threshold':model.threshold,
                    'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(file),'train_and_verify_seconds':time.perf_counter()-before,
                    'host_renaming_scores_bitwise_equal':True,'whole_graph_reload_bitwise_equal':True,'first_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
            write_json(dest/'run.json',record);rows.append(record);print(id,metrics['macro_f1'],metrics['pr_auc_average_precision'],flush=True)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']),reverse=True)
    write_json(RESEARCH/'nf_direction_challenge_validation.json',{'status':'complete','selected_development_id':ranking[0]['id'],'runs':rows,'first_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False});return rows


if __name__=='__main__':
    from flowscope.nf_direction_challenge import develop
    develop()

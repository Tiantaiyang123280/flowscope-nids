"""Training-only OOF calibration, soft voting and stacking with a held-out outer validation set."""
import argparse
from .modeling import load_bundle
import time
import uuid
from datetime import datetime,timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .data import load_development,CLASSES,CATEGORICAL
from .modeling import features,make_preprocessor,make_estimator,ModelBundle,VotingBundle,AdjustedBundle,StackingBundle
from .metrics import evaluate
from .io import write_json,read_json,sha256
from .paths import ARTIFACTS,RESEARCH,ensure_dirs


def macro_fast(y,pred):
    cm=np.bincount(y*len(CLASSES)+pred,minlength=len(CLASSES)**2).reshape(len(CLASSES),len(CLASSES))
    denom=cm.sum(axis=0)+cm.sum(axis=1)
    return float(np.divide(2*np.diag(cm),denom,out=np.zeros(len(CLASSES)),where=denom>0).mean())


def fit_bias(y,proba):
    logits=np.log(np.clip(proba,1e-10,1));bias=np.zeros(len(CLASSES))
    initial=macro_fast(y,logits.argmax(axis=1));best=initial
    for _ in range(3):
        changed=False
        for c in range(1,len(CLASSES)):
            old=bias[c];best_value=old
            for candidate in [-2,-1.5,-1,-.6,-.3,0,.3,.6,1,1.5,2]:
                bias[c]=candidate
                value=macro_fast(y,(logits+bias).argmax(axis=1))-.0001*np.square(bias).sum()
                if value>best+1e-7:best=value;best_value=candidate
            bias[c]=best_value
            changed|=old!=best_value
        if not changed:break
    return bias,{'training_oof_macro_f1_before':initial,'training_oof_macro_f1_after':macro_fast(y,(logits+bias).argmax(axis=1)),
                 'fitted_on':'OOF predictions for development TRAIN only; outer validation labels never used for decision biases'}


def fixed_fold_fit(record,frame,y,raw):
    built=features(frame,raw,record.get('engineered',False))
    selected=record.get('selected_features')
    if selected:built=built[selected]
    native=record['model']=='catboost'
    if native:
        numeric=[c for c in built if c not in CATEGORICAL];prep=built[numeric].median().fillna(0)
        x=built.copy();x[numeric]=x[numeric].fillna(prep)
    else:
        prep=make_preprocessor(built,record['model'] in ['logistic','mlp']);x=prep.fit_transform(built).astype(np.float32)
    params=dict(record.get('params') or {})
    # OOF research can coexist with one eight-thread tuning job on this host.
    if not native:params['n_jobs']=4
    if record.get('best_iteration'):
        params['iterations' if native else 'n_estimators']=record['best_iteration']
    estimator=make_estimator(record['model'],record['seed'],params)
    kwargs={}
    if native:kwargs['cat_features']=[i for i,c in enumerate(built) if c in CATEGORICAL]
    power=record.get('weight_power',0)
    if power:
        counts=np.bincount(y,minlength=len(CLASSES));weights=(len(y)/(len(CLASSES)*np.maximum(counts,1)))**power
        weights/=weights[y].mean();kwargs['sample_weight']=weights[y]
    with threadpool_limits(limits=4):estimator.fit(x,y,**kwargs)
    return ModelBundle(estimator,prep,raw,engineered=record.get('engineered',False),native_categorical=native,selected=selected)


def publish(model,name,val,source_records,metadata,fit_seconds,evaluation='validation'):
    id=name+'-42-'+uuid.uuid4().hex[:7];dest=ARTIFACTS/'runs'/id;dest.mkdir(parents=True,exist_ok=True)
    y=np.array([CLASSES.index(c) for c in val.attack_cat]);start=time.perf_counter();proba=model.predict_proba(val);seconds=time.perf_counter()-start
    metrics=evaluate(y,proba,CLASSES)
    model.metadata={'run_id':id,'evaluation':evaluation,'schema_version':1,**metadata}
    m=ARTIFACTS/'models'/(id+'.joblib');joblib.dump(model,m,compress=3)
    p=ARTIFACTS/'predictions'/(id+'.parquet')
    df=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':y,'prediction':proba.argmax(axis=1),'confidence':proba.max(axis=1)})
    for i,c in enumerate(CLASSES):df['p_'+c]=proba[:,i]
    df.to_parquet(p,index=False)
    base_times=[r.get('train_seconds') for r in source_records]
    total_train=fit_seconds+sum(base_times) if all(x is not None for x in base_times) else None
    stamp=datetime.now(timezone.utc).isoformat()
    r={'id':id,'model':name,'seed':42,'evaluation':evaluation,'status':'complete','started_at':stamp,'finished_at':stamp,
       'engineered':any(r.get('engineered') for r in source_records),'feature_count':max((r.get('feature_count',len(model.raw_features)) for r in source_records),default=len(model.raw_features)),
       'raw_feature_count':len(model.raw_features),'feature_count_scope':'Selected raw/engineered columns before encoding; ensembles report maximum across components',
       'train_rows':source_records[0].get('train_rows') if source_records else None,'evaluation_rows':len(y),
       'metrics':metrics,'importance':[],'model_path':str(m),'prediction_path':str(p),'model_bytes':m.stat().st_size,
       'train_seconds':total_train,'additional_fit_seconds':fit_seconds,'base_training_seconds':base_times,'inference_seconds':seconds,'rows_per_second':len(y)/max(seconds,1e-9),
       'sota_status':'not_verified','protocol':'UNSW-NB15 official partitions / development split v1','source_run_ids':[r['id'] for r in source_records],
       'reproduction':'python -m flowscope.ensembles --source-ids '+','.join(r['id'] for r in source_records),'ensemble_metadata':metadata}
    write_json(dest/'run.json',r);print(name,metrics['macro_f1'],flush=True)
    return r


def develop(source_ids=None):
    ensure_dirs();train,val,schema=load_development();raw=schema['features']
    records=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
    if source_ids:
        sources=[next(r for r in records if r['id']==id) for id in source_ids]
    else:
        sources=[]
        for name in ['lightgbm','xgboost','random_forest']:
            eligible=[r for r in records if r['status']=='complete' and r['evaluation']=='validation' and r['model']==name]
            if eligible:sources.append(max(eligible,key=lambda r:r['metrics']['macro_f1']))
    if len(sources)<2:raise ValueError('At least two completed base-model families are required')
    key='-'.join(r['id'] for r in sources)
    path=ARTIFACTS/'predictions'/('oof-'+__import__('hashlib').sha256(key.encode()).hexdigest()[:12]+'.npz')
    y=np.array([CLASSES.index(c) for c in train.attack_cat]);models=[load_bundle(r['model_path']) for r in sources]
    oof=np.zeros((len(train),len(CLASSES)*len(sources)),dtype=np.float32)
    start=time.perf_counter()
    if path.exists():
        saved=np.load(path);assert np.array_equal(saved['source_id'],train.id.to_numpy());oof=saved['probabilities']
        oof_seconds=float(saved['fit_seconds'])
    else:
        splits=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(train,y))
        for m,r in enumerate(sources):
            for fold,(fit_idx,hold_idx) in enumerate(splits):
                print('OOF',r['model'],fold+1,flush=True)
                bundle=fixed_fold_fit(r,train.iloc[fit_idx],y[fit_idx],raw)
                oof[hold_idx,m*len(CLASSES):(m+1)*len(CLASSES)]=bundle.predict_proba(train.iloc[hold_idx])
        oof_seconds=time.perf_counter()-start
        np.savez_compressed(path,source_id=train.id.to_numpy(),truth=y,probabilities=oof,fit_seconds=oof_seconds)
    meta={'base_run_ids':[r['id'] for r in sources],'oof_sha256':sha256(path),'oof_folds':3,'oof_fit_seconds':oof_seconds,'decision_tuning_uses_outer_validation_labels':False}
    vote=VotingBundle(models,raw)
    published=[publish(vote,'soft_voting',val,sources,meta,0)]
    mean_oof=oof.reshape(len(train),len(sources),len(CLASSES)).mean(axis=1)
    start=time.perf_counter();bias,details=fit_bias(y,mean_oof);fit_seconds=time.perf_counter()-start
    adjusted=AdjustedBundle(vote,bias,raw)
    published.append(publish(adjusted,'decision_adjusted',val,sources,{**meta,**details,'bias':bias.tolist(),'probability_semantics':'Class-adjusted normalized decision scores; calibration must be separately evaluated'},oof_seconds+fit_seconds))
    start=time.perf_counter();classifier=LogisticRegression(C=.1,max_iter=500,class_weight='balanced')
    with threadpool_limits(limits=8):classifier.fit(oof,y)
    stack=StackingBundle(models,classifier,raw)
    published.append(publish(stack,'stacking',val,sources,meta,oof_seconds+time.perf_counter()-start))
    write_json(RESEARCH/'ensemble_development.json',{'source_run_ids':[r['id'] for r in sources],'runs':[r['id'] for r in published],**meta,'official_test_used':False})
    return published


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-ids');a=p.parse_args();develop(a.source_ids.split(',') if a.source_ids else None)

import argparse
import json
import os
import time
import uuid
import platform
import threading
import traceback
import warnings
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from .paths import DATA,ARTIFACTS,ensure_dirs
from .io import write_json,read_json,sha256
from .data import CLASSES,CATEGORICAL,load_development
from .modeling import ModelBundle,features,make_preprocessor,make_estimator
from .metrics import evaluate


def utcnow(): return datetime.now(timezone.utc).isoformat()


LOADED_SOURCE_CHECKSUMS={p.name:sha256(p) for p in Path(__file__).resolve().parent.glob('*.py')}


def evaluation_data(name,seed,engineered,params,run_id,evaluation,frozen,selected,weight_power):
    train_df,val_df,schema=load_development(evaluation);freeze_sha=None
    if evaluation=='official_test':
        freeze=read_json(frozen) if frozen else None
        if not freeze or not freeze.get('frozen_at'):raise ValueError('Official-test evaluation requires a frozen candidate manifest')
        if run_id not in freeze.get('allowed_run_ids',[]):raise ValueError('Run not listed in frozen manifest')
        expected=freeze.get('configs',{}).get(run_id)
        actual={'name':name,'seed':seed,'engineered':engineered,'params':params or {},'selected':selected,'weight_power':weight_power}
        if not expected or any(expected.get(k)!=v for k,v in actual.items()):raise ValueError('Training configuration does not match the frozen candidate')
        if freeze.get('classes')!=CLASSES or freeze.get('raw_features')!=schema.get('features'):raise ValueError('Frozen class or feature mapping differs')
        if not freeze.get('processed_checksums'):raise ValueError('Frozen processed-data checksums are required')
        for role in ['train','test']:
            if sha256(DATA/'processed/unsw-nb15'/f'official_{role}.parquet')!=freeze['processed_checksums'].get(role):raise ValueError('Data changed after candidate freeze')
        train_df=pd.read_parquet(DATA/'processed/unsw-nb15/official_train.parquet');val_df=pd.read_parquet(DATA/'processed/unsw-nb15/official_test.parquet');freeze_sha=sha256(frozen)
    return train_df,val_df,schema,freeze_sha


def train(name="lightgbm",seed=42,engineered=False,params=None,run_id=None,evaluation="validation",frozen=None,selected=None,weight_power=0.0):
    ensure_dirs()
    if evaluation not in ["validation","group_validation","order_validation","official_test"]: raise ValueError("Unknown evaluation role")
    if name=='tabm':
        from .neural import train_tabm
        return train_tabm(seed,engineered,params,run_id,evaluation,frozen,selected,weight_power)
    run_id=run_id or f"{name}-{'fe-' if engineered else ''}{seed}-{uuid.uuid4().hex[:7]}"
    dest=ARTIFACTS/"runs"/run_id
    dest.mkdir(parents=True,exist_ok=True)
    record={"id":run_id,"model":name,"seed":seed,"engineered":engineered,"evaluation":evaluation,
            "status":"running","started_at":utcnow(),"sota_status":"not_verified","params":params or {},"loaded_source_checksums":LOADED_SOURCE_CHECKSUMS,
            "weight_power":weight_power,"selected_features":selected,"protocol":"UNSW-NB15 official partitions / "+{"group_validation":"grouped development v1","order_validation":"within-class record-order development v1","validation":"development split v1","official_test":"frozen official 10-class test v1"}[evaluation],"pid":os.getpid()}
    write_json(dest/"run.json",record)
    proc=psutil.Process();peak=[proc.memory_info().rss];stop=threading.Event()
    def sample():
        while not stop.wait(.25): peak[0]=max(peak[0],proc.memory_info().rss)
    monitor=threading.Thread(target=sample,daemon=True);monitor.start()
    try:
        train_df,val_df,schema,freeze_sha=evaluation_data(name,seed,engineered,params,run_id,evaluation,frozen,selected,weight_power)
        overrides=dict(params or {})
        if freeze_sha:record['freeze_sha256']=freeze_sha
        ytrain=np.array([CLASSES.index(x) for x in train_df.attack_cat]); yval=np.array([CLASSES.index(x) for x in val_df.attack_cat])
        frame=features(train_df,schema["features"],engineered)
        if selected: frame=frame[selected]
        native=name=="catboost"
        neural=name in ["logistic","mlp"]
        if native:
            numeric=[c for c in frame if c not in CATEGORICAL]
            prep=frame[numeric].median().fillna(0)
            xtrain=frame.copy();xtrain[numeric]=xtrain[numeric].fillna(prep)
        else:
            prep=make_preprocessor(frame,neural)
            xtrain=prep.fit_transform(frame).astype(np.float32)
        estimator=make_estimator(name,seed,overrides)
        bundle=ModelBundle(estimator,prep,schema["features"],engineered=engineered,native_categorical=native,selected=selected)
        xval=bundle.transform(val_df)
        fitkw={}
        if weight_power:
            counts=np.bincount(ytrain,minlength=len(CLASSES));weights=(len(ytrain)/(len(CLASSES)*np.maximum(counts,1)))**weight_power
            weights/=np.mean(weights[ytrain]);fitkw["sample_weight"]=weights[ytrain]
        if native:
            fitkw["cat_features"]=[i for i,c in enumerate(frame.columns) if c in CATEGORICAL]
            if evaluation!="official_test": fitkw.update(eval_set=(xval,yval),early_stopping_rounds=100)
        elif name=="lightgbm" and evaluation!="official_test":
            import lightgbm as lgb
            fitkw.update(eval_set=[(xval,yval)],callbacks=[lgb.early_stopping(70,verbose=False)])
            if overrides.get('_early_stopping_metric')=='macro_f1':
                from sklearn.metrics import f1_score
                estimator.set_params(metric='None')
                def macro_metric(truth,probability):
                    return 'macro_f1',f1_score(truth,np.asarray(probability).argmax(axis=1),labels=np.arange(len(CLASSES)),average='macro',zero_division=0),True
                fitkw['eval_metric']=macro_metric
        elif name=="xgboost" and evaluation!="official_test":
            estimator.set_params(early_stopping_rounds=70);fitkw.update(eval_set=[(xval,yval)],verbose=False)
        start=time.perf_counter()
        with warnings.catch_warnings(record=True) as fit_warnings:
            warnings.simplefilter('always')
            with threadpool_limits(limits=8): estimator.fit(xtrain,ytrain,**fitkw)
        train_s=time.perf_counter()-start
        start=time.perf_counter(); proba=bundle.predict_proba(val_df);infer_s=time.perf_counter()-start
        metrics=evaluate(yval,proba,CLASSES)
        # Save raw prediction evidence before publishing the run record.
        pred=pd.DataFrame({"source_id":val_df.id.to_numpy(),"truth":yval,"prediction":proba.argmax(axis=1),"confidence":proba.max(axis=1)})
        for i,c in enumerate(CLASSES):pred[f"p_{c}"]=proba[:,i]
        pred_path=ARTIFACTS/"predictions"/f"{run_id}.parquet";pred.to_parquet(pred_path,index=False)
        importance=[]
        if hasattr(estimator,"feature_importances_"):
            importance=sorted([{"feature":str(c),"importance":float(v)} for c,v in zip(bundle.feature_names(),estimator.feature_importances_)],key=lambda x:x["importance"],reverse=True)
        best=getattr(estimator,"best_iteration_",None)
        if name=="xgboost":best=int(getattr(estimator,"best_iteration",overrides.get("n_estimators",650)-1))+1
        if native:best=int(estimator.tree_count_)
        if not best:best=int(estimator.get_params().get("n_estimators",0))
        bundle.metadata={"run_id":run_id,"dataset":"unsw-nb15","evaluation":evaluation,"created_at":utcnow(),"best_iteration":best,"schema_version":1}
        model_path=ARTIFACTS/"models"/f"{run_id}.joblib";joblib.dump(bundle,model_path,compress=3)
        record.update(status="complete",finished_at=utcnow(),train_rows=len(ytrain),evaluation_rows=len(yval),
                      feature_count=len(frame.columns),train_seconds=train_s,inference_seconds=infer_s,
                      rows_per_second=len(yval)/max(infer_s,1e-9),peak_rss_mb=peak[0]/1024**2,
                      metrics=metrics,importance=importance,model_path=str(model_path),prediction_path=str(pred_path),
                      model_bytes=model_path.stat().st_size,best_iteration=best,
                      resolved_params={k:v for k,v in estimator.get_params().items() if isinstance(v,(str,int,float,bool,type(None)))},
                      warnings=[{"category":w.category.__name__,"message":str(w.message)} for w in fit_warnings],
                      environment={"python":platform.python_version(),"platform":platform.platform(),"sklearn":__import__("sklearn").__version__},
                      reproduction=f"python -m flowscope.experiments reproduce --source-run {run_id}")
        write_json(dest/"run.json",record)
        print(json.dumps({"run":run_id,"macro_f1":metrics["macro_f1"],"accuracy":metrics["accuracy"],"training_seconds":train_s}),flush=True)
        return record
    except Exception as exc:
        record.update(status="failed",finished_at=utcnow(),error=str(exc),traceback=traceback.format_exc())
        write_json(dest/"run.json",record)
        raise
    finally:
        stop.set();monitor.join(timeout=1)


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="action",required=True)
    t=sub.add_parser("train");t.add_argument("--model",default="lightgbm");t.add_argument("--seed",type=int,default=42)
    t.add_argument("--engineered",action="store_true");t.add_argument("--params",default="{}");t.add_argument("--run-id")
    t.add_argument("--evaluation",default="validation");t.add_argument("--frozen");t.add_argument("--weight-power",type=float,default=0)
    t.add_argument("--models",help="Comma-separated sequential models");t.add_argument("--selected-json")
    replay=sub.add_parser('reproduce');replay.add_argument('--source-run',required=True)
    a=p.parse_args()
    if a.action=='reproduce':
        source=read_json(ARTIFACTS/'runs'/a.source_run/'run.json')
        if not source or source.get('status')!='complete':raise ValueError('A completed source run is required')
        if source['evaluation']=='official_test':
            raise ValueError('Replay the frozen cohort with python -m flowscope.finalize --replay <freeze.json>; a new test round must be disclosed')
        train(source['model'],source['seed'],source.get('engineered',False),source.get('params'),evaluation=source['evaluation'],selected=source.get('selected_features'),weight_power=source.get('weight_power',0))
        return
    for model in (a.models or a.model).split(","):
        train(model,a.seed,a.engineered,json.loads(a.params),a.run_id,a.evaluation,a.frozen,selected=json.loads(a.selected_json) if a.selected_json else None,weight_power=a.weight_power)


if __name__=="__main__": main()

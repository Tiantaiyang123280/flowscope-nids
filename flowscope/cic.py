"""Explicitly separate CNS2022 corrected CIC exploration; not the 0.955 paper protocol."""
import argparse
import json
import time
import zipfile
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psutil
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from .paths import ROOT,DATA,ARTIFACTS,RESEARCH,ensure_dirs
from .io import write_json,read_json,sha256
from .metrics import evaluate

PROTOCOL='CICIDS2017 CNS2022 corrected CSV native-16 exploration v1'
EXPECTED_SHA='97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883'
LOCATION=DATA/'processed/cic-cns2022-native16-v1'
OUTPUT=ARTIFACTS/'benchmarks/cic-cns2022-native16-v1'
EXCLUDED=['id','Flow ID','Src IP','Src Port','Dst IP','Dst Port','Timestamp','Label','Attempted Category']

def now():return datetime.now(timezone.utc).isoformat()


def download():
    import requests
    ensure_dirs();folder=RESEARCH/'sources';folder.mkdir(parents=True,exist_ok=True)
    target=folder/'cicids2017_cns2022_improved.zip'
    if target.exists() and sha256(target)==EXPECTED_SHA:return target
    url='https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip'
    partial=target.with_suffix('.zip.partial')
    with requests.get(url,stream=True,timeout=(20,60)) as response:
        response.raise_for_status()
        with partial.open('wb') as f:
            for chunk in response.iter_content(1024*1024):
                if chunk:f.write(chunk)
    if sha256(partial)!=EXPECTED_SHA:raise ValueError('Downloaded CIC archive checksum differs; partial file retained for inspection')
    partial.replace(target)
    write_json(folder/'cic_download_receipt.json',{'url':url,'path':str(target),'sha256':EXPECTED_SHA,'bytes':target.stat().st_size,'downloaded_at':now(),
               'protocol':'Public CNS2022 corrected CSV, not the custom-PCAP paper dataset'})
    return target

def prepare():
    ensure_dirs();LOCATION.mkdir(parents=True,exist_ok=True)
    existing=read_json(LOCATION/'manifest.json')
    if existing and (LOCATION/'rows.parquet').exists():return existing
    source=RESEARCH/'sources/cicids2017_cns2022_improved.zip'
    if sha256(source)!=EXPECTED_SHA:raise ValueError('CIC source ZIP checksum differs from the audited archive')
    writer=None;offset=0;counts={};feature_names=None
    try:
        with zipfile.ZipFile(source) as archive:
            if archive.testzip() is not None:raise ValueError('CIC ZIP CRC verification failed')
            files=sorted(n for n in archive.namelist() if n.lower().endswith('.csv'))
            for file in files:
                write_json(RESEARCH/'cic_progress.json',{'status':'preparing','source_file':file,'rows_written':offset,'protocol':PROTOCOL,'sota_claim_allowed':False})
                with archive.open(file) as stream:
                    for frame in pd.read_csv(stream,chunksize=100000):
                        frame.columns=frame.columns.str.strip()
                        if feature_names is None:feature_names=[c for c in frame if c not in EXCLUDED]
                        if set(feature_names)-set(frame):raise ValueError('CIC schema changed between daily files')
                        # Failed/attempted attacks are benign under the source's explicit rule.
                        labels=frame['Label'].astype(str).str.strip()
                        labels=labels.mask(pd.to_numeric(frame['Attempted Category'],errors='raise')!=-1,'BENIGN')
                        output=frame[feature_names].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).astype('float32')
                        output['target']=labels;output['source_id']=np.arange(offset,offset+len(frame));output['source_file']=file
                        for k,v in labels.value_counts().items():counts[k]=counts.get(k,0)+int(v)
                        table=pa.Table.from_pandas(output,preserve_index=False)
                        if writer is None:writer=pq.ParquetWriter(LOCATION/'rows.parquet',table.schema,compression='zstd')
                        writer.write_table(table);offset+=len(frame)
    finally:
        if writer:writer.close()
    if offset!=2099976 or len(counts)!=16:raise ValueError('CIC row or native-class count differs from source audit')
    frame=pd.read_parquet(LOCATION/'rows.parquet',columns=['target'])
    index=np.arange(offset)
    fit,remaining=train_test_split(index,test_size=.30,stratify=frame.target,random_state=42)
    validation,test=train_test_split(remaining,test_size=.5,stratify=frame.target.iloc[remaining],random_state=42)
    np.savez_compressed(LOCATION/'split.npz',train=fit,validation=validation,test=test)
    classes=['BENIGN']+sorted(c for c in counts if c!='BENIGN')
    manifest={'protocol':PROTOCOL,'dataset_source':'https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip',
              'source_zip_sha256':EXPECTED_SHA,'row_count':offset,'classes':classes,'class_counts':counts,'features':feature_names,
              'prepared_parquet_sha256':sha256(LOCATION/'rows.parquet'),'prepared_numeric_dtype':'float32',
              'duplicate_hash_scope':'All prepared model-input numeric features at float32 precision; not original CSV bytes or float64 precision',
              'excluded_fields':EXCLUDED,'label_rule':'Attempted Category != -1 becomes BENIGN; native 16 classes retained without merging',
              'split':'stratified 70/15/15, fixed random_state 42 at each split','split_sha256':sha256(LOCATION/'split.npz'),
              'supports':{role:frame.target.iloc[indices].value_counts().to_dict() for role,indices in [('train',fit),('validation',validation),('test',test)]},
              'sota_claim_allowed':False,'not_comparable_to_paper_macro_f1_0955':True,'created_at':now()}
    write_json(LOCATION/'manifest.json',manifest)
    return manifest

def train(seed=42):
    from lightgbm import LGBMClassifier,early_stopping
    schema=prepare();OUTPUT.mkdir(parents=True,exist_ok=True)
    id=f'lightgbm-seed{seed}';dest=OUTPUT/'runs'/id;dest.mkdir(parents=True,exist_ok=True)
    if read_json(dest/'run.json',{}).get('status')=='complete':return read_json(dest/'run.json')
    record={'id':id,'dataset':'CICIDS2017 CNS2022','protocol':PROTOCOL,'model':'lightgbm','seed':seed,'evaluation':'exploration_validation',
            'status':'running','started_at':now(),'sota_claim_allowed':False,'official_test_used':False,'pid':__import__('os').getpid()}
    write_json(dest/'run.json',record);write_json(RESEARCH/'cic_progress.json',record)
    start=time.perf_counter();proc=psutil.Process()
    try:
        data=pd.read_parquet(LOCATION/'rows.parquet');idx=np.load(LOCATION/'split.npz')
        # The held-out exploration test indices are never evaluated in this command.
        fit=data.iloc[idx['train']];val=data.iloc[idx['validation']]
        active=[c for c in schema['features'] if fit[c].nunique(dropna=True)>1]
        median=fit[active].median().fillna(0)
        x=fit[active].fillna(median);xval=val[active].fillna(median)
        classes=schema['classes'];mapping={c:i for i,c in enumerate(classes)}
        y=fit.target.map(mapping).to_numpy();yv=val.target.map(mapping).to_numpy()
        counts=np.bincount(y,minlength=len(classes));weight=(len(y)/(len(classes)*np.maximum(counts,1)))**.25;weight/=weight[y].mean()
        parameters={'n_estimators':600,'learning_rate':.06,'num_leaves':63,'max_bin':127,'min_child_samples':10,'reg_lambda':2,
                    'colsample_bytree':.85,'subsample':.9,'subsample_freq':1,'n_jobs':4,'verbosity':-1,'random_state':seed,'metric':'None'}
        estimator=LGBMClassifier(**parameters)
        def macro_metric(truth,proba):return 'macro_f1',f1_score(truth,proba.argmax(axis=1),labels=np.arange(len(classes)),average='macro',zero_division=0),True
        fit_start=time.perf_counter()
        with threadpool_limits(limits=4):estimator.fit(x,y,sample_weight=weight[y],eval_set=[(xval,yv)],eval_metric=macro_metric,callbacks=[early_stopping(60,verbose=False)])
        fit_seconds=time.perf_counter()-fit_start;infer_start=time.perf_counter();prob=estimator.predict_proba(xval);infer_seconds=time.perf_counter()-infer_start
        model={'estimator':estimator,'preprocessor':median,'raw_feature_order':schema['features'],'selected_features':active,'classes':classes,
               'protocol':PROTOCOL,'label_rule':schema['label_rule'],'metadata':{**record,'status':'fitted'}}
        m=OUTPUT/(id+'.joblib');joblib.dump(model,m,compress=3)
        pred=pd.DataFrame({'source_id':val.source_id.to_numpy(),'truth':yv,'prediction':prob.argmax(axis=1)})
        for i,c in enumerate(classes):pred['p_'+c]=prob[:,i]
        p=OUTPUT/(id+'.parquet');pred.to_parquet(p,index=False)
        # Audit identical-feature overlap within the exploration split, separately from scores.
        groups=pd.util.hash_pandas_object(data[schema['features']],index=False).to_numpy()
        train_groups=np.unique(groups[idx['train']]);overlap=int(np.isin(groups[idx['validation']],train_groups).sum())
        record.update(status='complete',finished_at=now(),train_rows=len(fit),evaluation_rows=len(val),feature_count=len(active),
                      dropped_constant_features=[c for c in schema['features'] if c not in active],parameters=parameters,best_iteration=int(estimator.best_iteration_),
                      metrics=evaluate(yv,prob,classes),train_seconds=fit_seconds,inference_seconds=infer_seconds,elapsed_seconds=time.perf_counter()-start,
                      peak_rss_mb=proc.memory_info().peak_wset/1024**2 if hasattr(proc.memory_info(),'peak_wset') else None,
                      validation_rows_with_train_feature_overlap=overlap,model_path=str(m),prediction_path=str(p),model_sha256=sha256(m),
                      reproduction=f'python -m flowscope.cic train --seed {seed}',limitations=['Random row split may contain duplicate-feature overlap','Rare class scores have very small validation support','Not the paper custom-PCAP protocol; no SOTA comparison'])
        write_json(dest/'run.json',record);write_json(RESEARCH/'cic_progress.json',record)
        print(json.dumps({'run':id,'macro_f1':record['metrics']['macro_f1'],'protocol':PROTOCOL,'sota_claim_allowed':False}))
        return record
    except Exception as e:
        record.update(status='failed',finished_at=now(),error=str(e));write_json(dest/'run.json',record);write_json(RESEARCH/'cic_progress.json',record);raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['download','prepare','train']);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.action=='download':print(download())
    elif a.action=='prepare':print(json.dumps(prepare(),ensure_ascii=False))
    else:train(a.seed)

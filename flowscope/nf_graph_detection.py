"""Whole-upload graph inference and exact TreeSHAP for frozen second-cohort models."""
from pathlib import Path
import re,time
import numpy as np,pandas as pd,pyarrow.parquet as pq
from fastapi import HTTPException
from threadpoolctl import threadpool_limits
from .nf_platform import BENCH,test_records
from .nf_detection import verified,_model,input_batches,truth_values,input_aliases,canonical_table,read_page
from .nf_direction_challenge import contexts
from .paths import ROOT,DATA,RESEARCH,resolve_record_path
from .io import read_json,write_json,sha256
from . import storage

UPLOADS=DATA/'uploads/nf-graph';OUTPUT=BENCH/'graph_user_predictions';IPS=['IPV4_SRC_ADDR','IPV4_DST_ADDR'];MAX_ROWS=1000000


def detectors():
    numeric=read_json(RESEARCH/'nf_protocol_preparation.json')['edge_numeric_features']
    return [{k:r[k] for k in ['id','seed','model','model_path','model_sha256','threshold','metrics','freeze_sha256']}
            | {'required_fields':IPS+numeric,'requires_whole_graph':True,'max_upload_rows':MAX_ROWS,'score_is_attack_probability':False,
               'full_development_example_available':(ROOT/'output/examples/NF完整验证图_无标签.parquet').is_file()}
            for r in test_records() if r.get('cohort_id')=='nf-v2-direction-20261102']


def detector(id):
    r=next((r for r in detectors() if r['id']==id),None)
    if not r:raise HTTPException(404,'冻结图模型不存在')
    path=resolve_record_path(r['model_path']);r={**r,'model_path':str(path)}
    if not path.is_file() or not path.resolve().is_relative_to(BENCH.resolve()):raise HTTPException(404,'冻结图模型文件不存在')
    verified(path,r['model_sha256']);return r


def normalize(frame,fields):
    missing=[c for c in fields if c not in frame]
    if missing:raise ValueError('缺少完整图检测字段：'+', '.join(missing))
    out=frame[fields].copy()
    for c in IPS:out[c]=out[c].astype('string').fillna('0').astype(str).replace({'':'0'})
    for c in fields[2:]:
        raw=out[c];number=pd.to_numeric(raw,errors='coerce');allowed=raw.isna()|raw.astype(str).str.strip().str.lower().isin(['','nan','none','null','na','n/a'])
        if (number.isna()&~allowed).any():raise ValueError(c+'包含无法解析的数值')
        out[c]=number.replace([np.inf,-np.inf],np.nan).fillna(0).astype(float)
    return out


def validate_header(path,info):
    iterator=input_batches(path)
    try:first=next(iterator,None)
    finally:
        if hasattr(iterator,'close'):iterator.close()
    if first is None or first.empty:raise ValueError('文件没有数据记录')
    normalize(first.iloc[:2],info['required_fields']);truth_values(first.iloc[:2])


def full_development_payload(run_id,id):
    import shutil
    info=detector(run_id);source=ROOT/'output/examples/NF完整验证图_无标签.parquet';receipt=read_json(RESEARCH/'nf_graph_detection_validation.json',{})
    if not source.is_file() or not receipt.get('full_graph_api_equals_existing_validation'):raise HTTPException(404,'完整开发图示例尚未准备')
    verified(source,receipt['full_unlabeled_fixture_sha256']);folder=UPLOADS/id;folder.mkdir(parents=True,exist_ok=True);target=folder/'source.parquet';shutil.copyfile(source,target);validate_header(target,info)
    return {'run_id':run_id,'source_path':str(target),'source_sha256':sha256(target),'original_filename':'内置完整开发验证图_236542条_无标签.parquet','data_role':'Previously used development graph, demonstration only; no new test score'}


def predict_file(id,payload):
    info=detector(payload['run_id']);source=Path(payload['source_path'])
    if not source.resolve().is_relative_to(UPLOADS.resolve()):raise ValueError('图上传路径不属于工作空间')
    verified(source,payload['source_sha256']);start=time.perf_counter();parts=[];n=0
    for batch in input_batches(source):
        n+=len(batch)
        if n>MAX_ROWS:raise ValueError('当前完整图检测最多100万条。不能将一张图独立分块评分后冒充同一图结果。')
        normalize(batch.iloc[:2],info['required_fields']);truth_values(batch);parts.append(batch)
        storage.update_job(id,'running',{'rows_read':n,'phase':'reading_whole_graph'})
    if not n:raise ValueError('文件没有数据记录')
    raw=pd.concat(parts,ignore_index=True);normalized=normalize(raw,info['required_fields']);model=_model(info['model_path'],info['model_sha256'])
    storage.update_job(id,'running',{'rows_read':n,'phase':'aggregating_whole_graph'})
    profiles,pairs,inverse,frequency,features=contexts(normalized,model.numeric_features,model.scaler,model.direction)
    with threadpool_limits(limits=4):score=np.asarray(model.estimator.predict_proba(features)[:,1],dtype=np.float32)[inverse]
    prediction=(score>model.threshold).astype(np.int8);truth=truth_values(raw)
    output=pd.DataFrame({'row_number':np.arange(1,n+1,dtype=np.int64),'prediction':prediction,'predicted_class':np.where(prediction==1,'Attack','Benign'),'anomaly_score':score,'threshold':model.threshold,'graph_pair_index':inverse,'truth':truth})
    aliases=input_aliases(raw.columns,output.columns);combined=pd.concat([raw.rename(columns=aliases).reset_index(drop=True),output],axis=1)
    feature_names=[f'{endpoint}_{direction}_{feature}' for endpoint in ['source','destination'] for direction in ['incoming','outgoing'] for feature in model.numeric_features]
    graph_features=pd.DataFrame(features,columns=feature_names);dest=OUTPUT/id;dest.mkdir(parents=True,exist_ok=True);artifacts={}
    for name,frame in [('input',raw),('predictions',output),('with_input',combined),('graph_features',graph_features)]:
        path=dest/(name+'.parquet');temporary=path.with_suffix('.parquet.partial');pq.write_table(canonical_table(frame),temporary,compression='zstd',row_group_size=50000);temporary.replace(path);artifacts[name]={'path':str(path),'sha256':sha256(path)}
    matrix=np.zeros((2,2),dtype=np.int64);known=~pd.isna(truth)
    if known.any():np.add.at(matrix,(np.asarray(truth[known],dtype=np.int64),prediction[known]),1)
    metrics=None;count=int(matrix.sum())
    if count:
        tn,fp,fn,tp=matrix.ravel();safe=lambda a,b:float(a/b) if b else 0.
        metrics={'macro_f1_fixed_two_classes':.5*(safe(2*tn,2*tn+fp+fn)+safe(2*tp,2*tp+fp+fn)),'accuracy':float((tn+tp)/count),'confusion_matrix':matrix.tolist(),'labeled_rows':count}
    result={'id':id,'status':'complete','run_id':info['id'],'seed':info['seed'],'model_sha256':info['model_sha256'],'freeze_sha256':info['freeze_sha256'],
            'source_path':str(source),'source_sha256':payload['source_sha256'],'original_filename':payload['original_filename'],'artifacts':artifacts,'input_column_aliases':aliases,'graph_feature_names':feature_names,
            'rows':n,'graph_nodes':len(profiles),'graph_pairs':len(pairs),'predicted_attack':int(prediction.sum()),'predicted_benign':int(n-prediction.sum()),'labeled_rows':count,'optional_uploaded_label_metrics':metrics,
            'threshold':model.threshold,'elapsed_seconds':time.perf_counter()-start,'evaluation':'user_upload_whole_graph','requires_whole_graph':True,
            'score_semantics':'Synthetic normal-pair/non-edge classifier score; not calibrated attack probability','scope':'Entire uploaded file defines one unlabeled graph; tiny demonstration files do not reproduce benchmark graph context. No IP-name lookup is retained by the model.','sota_claim_allowed':False}
    write_json(dest/'result.json',result);return result


def perform(id,payload):
    storage.update_job(id,'running')
    try:storage.update_job(id,'complete',predict_file(id,payload))
    except Exception as exc:
        write_json(OUTPUT/id/'failure.json',{'id':id,'error':str(exc),'source_path':payload['source_path'],'run_id':payload['run_id']});storage.update_job(id,'failed',error=str(exc))


def result(id):
    if not re.fullmatch(r'nf-graph-[a-f0-9]{12}',id):raise HTTPException(404,'图检测记录不存在')
    r=read_json(OUTPUT/id/'result.json')
    if not r or r.get('status')!='complete':raise HTTPException(404,'图检测尚未完成')
    return r


def artifact(r,key):
    item=r['artifacts'][key];path=resolve_record_path(item['path'])
    if not path.resolve().is_relative_to((OUTPUT/r['id']).resolve()):raise HTTPException(404,'图检测文件路径异常')
    verified(path,item['sha256']);return path


def page(id,offset=0,limit=20):
    r=result(id);return {'metadata':r,'total':r['rows'],'rows':read_page(artifact(r,'with_input'),offset,limit)}


def explain(id,row_number):
    r=result(id)
    if not 1<=row_number<=r['rows']:raise HTTPException(422,'样本位置超出范围')
    info=detector(r['run_id']);model=_model(info['model_path'],info['model_sha256']);saved=read_page(artifact(r,'predictions'),row_number-1,1)[0]
    raw=read_page(artifact(r,'input'),row_number-1,1)[0];values=read_page(artifact(r,'graph_features'),int(saved['graph_pair_index']),1)[0];names=r['graph_feature_names'];x=np.asarray([[values[n] for n in names]],dtype=np.float32)
    import shap
    with threadpool_limits(limits=4):
        explainer=shap.TreeExplainer(model.estimator);contributions=np.asarray(explainer.shap_values(x))[0,:,1];base=float(np.asarray(explainer.expected_value)[1]);score=float(model.estimator.predict_proba(x)[0,1])
    residual=float(saved['anomaly_score'])-(base+float(contributions.sum()))
    if abs(score-float(saved['anomaly_score']))>1e-7 or abs(base+float(contributions.sum())-score)>1e-6:raise HTTPException(409,'图特征解释未通过预测加和核验')
    order=np.argsort(-np.abs(contributions),kind='stable')
    return {'row_number':row_number,'input':raw,'prediction':saved,'base_value':base,'model_score':score,'saved_score':saved['anomaly_score'],'sum_residual':residual,
            'features':[{'name':names[i],'value':float(x[0,i]),'contribution':float(contributions[i])} for i in order],
            'method':'Exact TreeSHAP of saved whole-upload graph role features; graph summaries are features, not raw-row causal effects','score_semantics':r['score_semantics'],'graph_nodes':r['graph_nodes'],'graph_pairs':r['graph_pairs']}


def export(id,format):
    r=result(id);source=artifact(r,'with_input')
    if format=='parquet':return source
    if format!='csv':raise HTTPException(422,'导出格式仅支持CSV或Parquet')
    dest=source.with_suffix('.csv');receipt=dest.with_suffix('.csv.json');old=read_json(receipt)
    if dest.exists() and old and old.get('source_sha256')==r['artifacts']['with_input']['sha256']:verified(dest,old['sha256']);return dest
    temporary=dest.with_suffix('.csv.partial');first=True
    for batch in pq.ParquetFile(source).iter_batches(batch_size=100000):
        batch.to_pandas(ignore_metadata=True).to_csv(temporary,index=False,mode='w' if first else 'a',header=first,encoding='utf-8-sig' if first else 'utf-8');first=False
    temporary.replace(dest);write_json(receipt,{'source_sha256':r['artifacts']['with_input']['sha256'],'sha256':sha256(dest)});return dest

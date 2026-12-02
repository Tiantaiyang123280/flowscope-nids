"""Real streamed upload inference for the frozen six-field statistical detectors."""
from pathlib import Path
from functools import lru_cache
import re,time
import joblib,numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from fastapi import HTTPException
from .paths import DATA,ARTIFACTS,resolve_record_path
from .io import read_json,write_json,sha256,json_safe
from .nf_platform import test_records,BENCH
from .nf_service_density import feature_keys
from .nf_density import pair_keys
from . import storage

REQUIRED=['IPV4_SRC_ADDR','IPV4_DST_ADDR','PROTOCOL','L4_DST_PORT','MIN_TTL','MAX_TTL']
UPLOADS=DATA/'uploads/nf-v3'
OUTPUT=BENCH/'user_predictions'


def detectors():
    return [{k:r[k] for k in ['id','seed','model','model_path','model_sha256','threshold','metrics','freeze_sha256']}
            | {'required_fields':REQUIRED,'scope':'NF-UNSW-v3 stable-network normal communication statistics'}
            for r in test_records() if r['role']=='primary' and r['model']=='normal_service_density']


def detector(id):
    r=next((r for r in detectors() if r['id']==id),None)
    if not r:raise HTTPException(404,'请选择已经冻结的统计检测模型')
    p=resolve_record_path(r['model_path']);r={**r,'model_path':str(p)}
    if not p.is_file() or not p.resolve().is_relative_to(BENCH.resolve()):raise HTTPException(404,'模型包不存在')
    verified(p,r['model_sha256']);return r


@lru_cache(maxsize=64)
def _verified(path,mtime,size,digest):
    if sha256(Path(path))!=digest:raise HTTPException(409,'文件校验失败，不能继续使用该记录')
    return True


def verified(path,digest):
    p=Path(path);stat=p.stat();return _verified(str(p.resolve()),stat.st_mtime_ns,stat.st_size,digest)


@lru_cache(maxsize=2)
def _model(path,digest):return joblib.load(path)


def normalize(frame):
    missing=[c for c in REQUIRED if c not in frame]
    if missing:raise ValueError('缺少NF统计检测字段：'+', '.join(missing))
    out=frame[REQUIRED].copy()
    for c in REQUIRED[:2]:out[c]=out[c].astype('string').fillna('0').astype(str).replace({'':'0'})
    for c in REQUIRED[2:]:
        raw=out[c];number=pd.to_numeric(raw,errors='coerce');allowed=raw.isna()|raw.astype(str).str.strip().str.lower().isin(['','nan','none','null','na','n/a'])
        if (number.isna()&~allowed).any():raise ValueError(f'{c} 包含无法解析的数值')
        out[c]=number.replace([np.inf,-np.inf],np.nan).fillna(0).astype(float)
    return out


def truth_values(frame):
    if 'Label' not in frame:return pd.array([pd.NA]*len(frame),dtype='Int8')
    raw=frame.Label;number=pd.to_numeric(raw,errors='coerce');missing=raw.isna()|raw.astype(str).str.strip().str.lower().isin(['','nan','none','null','na','n/a'])
    if ((number.isna()&~missing)|(~number.isin([0,1])&~missing)).any():raise ValueError('可选Label列仅接受0、1或缺失；不需要标签也能执行检测')
    return pd.array(number.where(~missing,np.nan),dtype='Int8')


def input_batches(path):
    p=Path(path)
    if p.suffix.lower()=='.csv':yield from pd.read_csv(p,encoding='utf-8-sig',dtype=str,keep_default_na=False,chunksize=100000)
    else:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=100000):yield batch.to_pandas(types_mapper=pd.ArrowDtype)


def validate_header(path):
    iterator=input_batches(path)
    try:first=next(iterator,None)
    finally:
        if hasattr(iterator,'close'):iterator.close()
    if first is None or len(first)==0:raise ValueError('文件没有数据记录')
    normalize(first.iloc[:2]);truth_values(first.iloc[:2]);return first.columns.tolist()


def score_components(model,frame):
    normalized=normalize(frame);score=model.anomaly_score(normalized)
    pair=pair_keys(normalized).map(model.pair_counts).fillna(0).to_numpy(dtype=np.int64)
    joint=feature_keys(normalized,model.feature_names).map(model.feature_counts).fillna(0).to_numpy(dtype=np.int64)
    novelty=(pair==0).astype(float);z=model.normal_rows+len(model.feature_counts)+1
    theoretical=.05*(-np.log((joint+1)/z)/np.log(z))
    return score,pair,joint,novelty,theoretical


def input_aliases(columns,reserved):
    used=set(reserved);aliases={}
    for column in columns:
        name=column
        while name in used:name='input_'+name
        aliases[column]=name;used.add(name)
    return aliases


def canonical_table(frame):
    # Arrow dictionary extension dtype strings are not portable pandas metadata.
    # Keep logical Arrow field types/values and omit pandas-specific reconstruction hints.
    return pa.Table.from_pandas(frame,preserve_index=False).replace_schema_metadata(None)


def predict_file(id,payload):
    info=detector(payload['run_id']);source=Path(payload['source_path'])
    if not source.resolve().is_relative_to(UPLOADS.resolve()):raise ValueError('上传来源路径不属于NF工作空间')
    verified(source,payload['source_sha256']);model=_model(info['model_path'],info['model_sha256'])
    dest=OUTPUT/id;dest.mkdir(parents=True,exist_ok=True);names=['input','predictions','with_input'];writers={};temporary={k:dest/(k+'.parquet.partial') for k in names}
    rows=0;attacks=0;matrix=np.zeros((2,2),dtype=np.int64);start=time.perf_counter();aliases=None
    try:
        for frame in input_batches(source):
            if frame.empty:continue
            score,pair,joint,novelty,joint_score=score_components(model,frame);prediction=(score>model.threshold).astype(np.int8);truth=truth_values(frame)
            output=pd.DataFrame({'row_number':np.arange(rows+1,rows+len(frame)+1,dtype=np.int64),'prediction':prediction,'predicted_class':np.where(prediction==1,'Attack','Benign'),
                                 'anomaly_score':score,'threshold':model.threshold,'normal_pair_count':pair,'normal_service_count':joint,'pair_novelty_component':novelty,
                                 'service_surprisal_component':joint_score,'rounding_residual':score.astype(float)-novelty-joint_score,'truth':truth})
            if aliases is None:aliases=input_aliases(frame.columns,output.columns)
            combined=pd.concat([frame.rename(columns=aliases).reset_index(drop=True),output],axis=1)
            for name,data in [('input',frame),('predictions',output),('with_input',combined)]:
                table=canonical_table(data)
                if name not in writers:writers[name]=pq.ParquetWriter(temporary[name],table.schema,compression='zstd')
                writers[name].write_table(table)
            known=~pd.isna(truth)
            if known.any():np.add.at(matrix,(np.asarray(truth[known],dtype=np.int64),prediction[known]),1)
            rows+=len(frame);attacks+=int(prediction.sum());storage.update_job(id,'running',{'rows_completed':rows,'attack_predictions':attacks})
    finally:
        for writer in writers.values():writer.close()
    if rows==0:raise ValueError('文件没有数据记录')
    paths={}
    for name in names:
        final=dest/(name+'.parquet');temporary[name].replace(final);paths[name]={'path':str(final),'sha256':sha256(final)}
    metrics=None;count=int(matrix.sum())
    if count:
        tn,fp,fn,tp=matrix.ravel();safe=lambda x,y:float(x/y) if y else 0.
        metrics={'macro_f1_fixed_two_classes':.5*(safe(2*tn,2*tn+fp+fn)+safe(2*tp,2*tp+fp+fn)),
                 'accuracy':float((tn+tp)/count),'confusion_matrix':matrix.tolist(),'labeled_rows':count,
                 'present_truth_classes':[name for k,name in enumerate(['Benign','Attack']) if matrix[k].sum()]}
    result={'id':id,'run_id':info['id'],'seed':info['seed'],'model_sha256':info['model_sha256'],'freeze_sha256':info['freeze_sha256'],
            'original_filename':payload['original_filename'],'source_path':str(source),'source_sha256':payload['source_sha256'],'artifacts':paths,
            'rows':rows,'predicted_attack':attacks,'predicted_benign':rows-attacks,'labeled_rows':count,'optional_uploaded_label_metrics':metrics,'input_column_aliases':aliases,
            'threshold':model.threshold,'elapsed_seconds':time.perf_counter()-start,'evaluation':'user_upload','score_semantics':'Normal-support anomaly score, not an attack probability',
            'scope':'Frozen normal communication/service statistics of the NF-UNSW training network; new entity alerts require review','sota_claim_allowed':False,'status':'complete'}
    write_json(dest/'result.json',result);return result


def perform(id,payload):
    storage.update_job(id,'running')
    try:storage.update_job(id,'complete',predict_file(id,payload))
    except Exception as exc:
        write_json(OUTPUT/id/'failure.json',{'id':id,'error':str(exc),'source_path':payload['source_path'],'run_id':payload['run_id']})
        storage.update_job(id,'failed',error=str(exc))


def result(id):
    if not re.fullmatch(r'nf-predict-[a-f0-9]{12}',id):raise HTTPException(404,'检测记录不存在')
    r=read_json(OUTPUT/id/'result.json')
    if not r or r.get('status')!='complete':raise HTTPException(404,'检测结果尚未完成')
    return r


def artifact(r,key):
    item=r['artifacts'][key];p=resolve_record_path(item['path'])
    if not p.resolve().is_relative_to((OUTPUT/r['id']).resolve()):raise HTTPException(404,'检测文件路径异常')
    verified(p,item['sha256']);return p


def read_page(path,offset,limit):
    if offset<0 or not 1<=limit<=200:raise HTTPException(422,'分页参数超出范围')
    source=pq.ParquetFile(path);parts=[];position=0
    for group in range(source.num_row_groups):
        n=source.metadata.row_group(group).num_rows
        if position+n<=offset:position+=n;continue
        if position>=offset+limit:break
        left=max(0,offset-position);right=min(n,offset+limit-position)
        parts.append(source.read_row_group(group).slice(left,right-left).to_pandas(ignore_metadata=True));position+=n
    frame=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
    return json_safe(frame.astype(object).where(pd.notna(frame),None).to_dict('records'))


def page(id,offset=0,limit=20):
    r=result(id);return {'metadata':r,'total':r['rows'],'rows':read_page(artifact(r,'with_input'),offset,limit)}


def explain(id,row_number):
    r=result(id)
    if not 1<=row_number<=r['rows']:raise HTTPException(422,'样本位置超出范围')
    info=detector(r['run_id']);raw=read_page(artifact(r,'input'),row_number-1,1)[0];saved=read_page(artifact(r,'predictions'),row_number-1,1)[0]
    model=_model(info['model_path'],info['model_sha256']);score,pair,joint,novelty,conditional=score_components(model,pd.DataFrame([raw]))
    if abs(float(score[0])-saved['anomaly_score'])>1e-7:raise HTTPException(409,'解释与已保存预测不一致')
    return {'row_number':row_number,'input':raw,'prediction':saved,'normal_training_rows':model.normal_rows,
            'components':[{'name':'正常通信对缺失','value':float(novelty[0])},{'name':'服务条件稀有程度','value':float(conditional[0])},{'name':'浮点舍入残差','value':float(score[0])-float(novelty[0])-float(conditional[0])}],
            'normal_pair_count':int(pair[0]),'normal_service_count':int(joint[0]),'feature_names':model.feature_names,
            'method':'Exact score decomposition from the saved input position and frozen training counts; not SHAP or a causal explanation','score_semantics':r['score_semantics']}


def export(id,format='parquet'):
    r=result(id);source=artifact(r,'with_input')
    if format=='parquet':
        if not pq.ParquetFile(source).schema_arrow.metadata:return source
        portable=source.with_name('with_input.portable.parquet');receipt=portable.with_suffix('.parquet.json');old=read_json(receipt)
        if portable.exists() and old and old.get('source_sha256')==r['artifacts']['with_input']['sha256']:
            verified(portable,old['sha256']);return portable
        temporary=portable.with_suffix('.parquet.partial');writer=None
        try:
            for batch in pq.ParquetFile(source).iter_batches(batch_size=100000):
                table=pa.Table.from_batches([batch]).replace_schema_metadata(None)
                if writer is None:writer=pq.ParquetWriter(temporary,table.schema,compression='zstd')
                writer.write_table(table)
        finally:
            if writer:writer.close()
        temporary.replace(portable);write_json(receipt,{'source_sha256':r['artifacts']['with_input']['sha256'],'sha256':sha256(portable)});return portable
    if format!='csv':raise HTTPException(422,'导出格式仅支持CSV或Parquet')
    dest=source.with_suffix('.csv');receipt=dest.with_suffix('.csv.json');old=read_json(receipt)
    if dest.exists() and old and old.get('source_sha256')==r['artifacts']['with_input']['sha256']:
        verified(dest,old['sha256']);return dest
    temporary=dest.with_suffix('.csv.partial');first=True
    for batch in pq.ParquetFile(source).iter_batches(batch_size=100000):
        batch.to_pandas(ignore_metadata=True).to_csv(temporary,index=False,mode='w' if first else 'a',header=first,encoding='utf-8-sig' if first else 'utf-8');first=False
    temporary.replace(dest);write_json(receipt,{'source_sha256':r['artifacts']['with_input']['sha256'],'sha256':sha256(dest)});return dest

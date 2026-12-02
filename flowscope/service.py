"""Application services shared by HTTP routes and integration tests."""
import time
import uuid
import re
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .paths import DATA,ARTIFACTS,RESEARCH,resolve_record_path
from .modeling import load_bundle
from .data import CLASSES,load_development
from .io import read_json,write_json,sha256
from . import storage
from .ordered_inference import predict_batches,context_window,input_window
from .fixed_context_adapter import fixed_context_model as FixedCausalContext


def confirmed_official_result():
    """Show the latest audited predeclared primary, retaining the original cohort."""
    original=read_json(RESEARCH/'official_confirmation.json',{})
    result={k:original[k] for k in ['cohort_id','primary_run_id','primary_macro_f1','finished_at'] if k in original}
    for stem in ['robust_hierarchy_final','weak_hierarchy_final']:
        candidate=read_json(RESEARCH/(stem+'_official_confirmation.json'),{})
        audit=read_json(RESEARCH/(stem+'_official_validation.json'),{})
        if candidate.get('status')!='complete' or not audit.get('passed'):continue
        if not candidate.get('freeze_sha256') or audit.get('freeze_sha256')!=candidate['freeze_sha256']:continue
        identity=candidate.get('primary_id')
        verified=next((row for row in audit.get('checks',[]) if row.get('id')==identity),{})
        if verified.get('macro_f1')!=candidate.get('primary_macro_f1'):continue
        result={'cohort_id':candidate['study'],'primary_run_id':identity,'primary_macro_f1':candidate['primary_macro_f1'],
                'finished_at':candidate['finished_at'],'total_metric_records':candidate['total_unsw_official_metric_records'],
                'total_rounds':candidate['total_official_test_rounds'],'independently_verified':True}
    return result


def _reported_run_costs(record):
    if record and record.get('study')=='sequence-unsw-markov-v1':
        # Frozen records timed filtering of reused scores, not transition fitting.
        return {**record,'recorded_filter_seconds':record.get('train_seconds'),'train_seconds':None,
                'training_cost_status':'not_recorded','training_cost_note':'本轮仅记录分数过滤耗时；转移统计训练耗时和峰值内存未记录。'}
    return record


def runs():
    indexed=storage.indexed_runs();out=[]
    for path in (ARTIFACTS/"runs").glob("*/run.json"):
        try:
            id=path.parent.name;mtime=path.stat().st_mtime_ns
            if id in indexed and indexed[id]['mtime_ns']==mtime:
                r=indexed[id]['metadata']
            else:
                full=read_json(path)
                r={**full,'metrics':{k:v for k,v in full.get('metrics',{}).items() if k not in ['curves','calibration']}}
                storage.index_run(id,path,mtime,r)
            out.append(_reported_run_costs(r))
        except (ValueError,OSError): pass
    return sorted(out,key=lambda x:(x.get("started_at") or x.get("finished_at") or '',x['id']),reverse=True)


def run(id):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',id):return None
    return _reported_run_costs(read_json(ARTIFACTS/'runs'/id/'run.json'))


@lru_cache(maxsize=2)
def model(path,checksum=None):
    if checksum and sha256(resolve_record_path(path))!=checksum:raise ValueError('模型包校验值与实验记录不一致')
    return load_bundle(path)


def register_builtin():
    p=DATA/"processed"/"unsw-nb15"
    if not (p/"manifest.json").exists(): return
    manifest=read_json(p/"manifest.json")
    for role,name in [("train","官方训练数据"),("test","官方测试数据")]:
        file=p/f"official_{role}.parquet"
        storage.put_dataset(f"unsw-{role}",name,file,{"rows":pq.ParquetFile(file).metadata.num_rows,"columns":manifest["features"],"role":f"official_{role}","class_counts":manifest["class_counts"]["training" if role=="train" else "testing"],"builtin":True})
    _,val,_=load_development()
    val.to_parquet(p/"development_validation.parquet",index=False)
    # Stratified sample from unseen development validation records for UI demo.
    from sklearn.model_selection import train_test_split
    sample,_=train_test_split(val,train_size=min(2000,len(val)-10),stratify=val.attack_cat,random_state=2026)
    sample=sample.reset_index(drop=True)
    sample.to_parquet(p/"demo.parquet",index=False)
    sample.to_csv(p/"demo_flows.csv",index=False,encoding="utf-8-sig")
    storage.put_dataset("unsw-demo","示例流量 · 验证集 2,000 条",p/"demo.parquet",{"rows":len(sample),"columns":manifest["features"],"role":"development_validation_sample","builtin":True,"class_counts":sample.attack_cat.value_counts().to_dict()})


def dataset_summary(id):
    d=storage.dataset(id)
    if not d: raise ValueError("数据集不存在")
    path=resolve_record_path(d["path"]); pf=pq.ParquetFile(path)
    count={};protocol={};service={};trend=[];preview=[];offset=0
    for batch in pf.iter_batches(batch_size=20000):
        df=batch.to_pandas()
        for column,target in [("attack_cat",count),("proto",protocol),("service",service)]:
            if column in df:
                for k,v in df[column].astype(str).value_counts().items():target[k]=target.get(k,0)+int(v)
        for j in range(0,len(df),1000):
            part=df.iloc[j:j+1000]
            entry={"index":offset+j,"rows":len(part)}
            if "attack_cat" in part:entry["attacks"]=int((part.attack_cat!="Normal").sum())
            for c in ["sbytes","dbytes","spkts","dpkts"]:
                if c in part:entry[c]=float(pd.to_numeric(part[c],errors="coerce").fillna(0).sum())
            trend.append(entry)
        if len(preview)<12:
            sample=df.head(12-len(preview)).replace([np.inf,-np.inf],np.nan).astype(object)
            preview.extend(sample.where(pd.notna(sample),None).to_dict("records"))
        offset+=len(df)
    return {**d,"rows":pf.metadata.num_rows,"class_counts":count,"protocol_counts":protocol,"service_counts":service,"trend":trend[:500],"preview":preview,"trend_axis":"sample_index"}


def page_parquet(path,offset=0,limit=100,error_only=False,class_name=None):
    path=resolve_record_path(path)
    offset=max(0,offset); limit=min(max(1,limit),500)
    result=[];matched=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=20000):
        df=batch.to_pandas()
        if error_only and "truth" in df:df=df[(df.truth>=0)&(df.truth!=df.prediction)]
        if class_name and "prediction" in df:df=df[df.prediction==CLASSES.index(class_name)]
        if matched+len(df)<=offset:matched+=len(df);continue
        start=max(0,offset-matched)
        part=df.iloc[start:start+limit-len(result)].astype(object)
        result.extend(part.where(pd.notna(part),None).to_dict("records"))
        matched+=len(df)
        if len(result)>=limit:break
    for row in result:
        if "prediction" in row:row["predicted_class"]=CLASSES[int(row["prediction"])]
        if "truth" in row:row["true_class"]=CLASSES[int(row["truth"])] if int(row["truth"])>=0 else None
    return result


def compare_runs(first_id,second_id,offset=0,limit=20):
    first=run(first_id);second=run(second_id)
    if not first or not second or any(r.get('status')!='complete' for r in [first,second]):raise ValueError('请选择两个已完成实验')
    if first.get('evaluation')!=second.get('evaluation'):raise ValueError('仅能比较同一评估集合的模型分歧')
    columns=['source_id','truth','prediction','confidence']
    a=pd.read_parquet(resolve_record_path(first['prediction_path']),columns=columns)
    b=pd.read_parquet(resolve_record_path(second['prediction_path']),columns=columns)
    joined=a.merge(b,on='source_id',suffixes=('_first','_second'),validate='one_to_one',sort=False)
    if not (joined.truth_first==joined.truth_second).all():raise ValueError('相同行的真实标签不同，无法进行配对比较')
    disagreements=joined[joined.prediction_first!=joined.prediction_second]
    offset=max(0,int(offset));limit=min(max(1,int(limit)),100)
    rows=[]
    for r in disagreements.iloc[offset:offset+limit].to_dict('records'):
        rows.append({'source_id':r['source_id'],'true_class':CLASSES[int(r['truth_first'])],
                     'first_class':CLASSES[int(r['prediction_first'])],'second_class':CLASSES[int(r['prediction_second'])],
                     'first_confidence':r['confidence_first'],'second_confidence':r['confidence_second']})
    matrix=np.bincount(joined.prediction_first.to_numpy()*len(CLASSES)+joined.prediction_second.to_numpy(),minlength=len(CLASSES)**2).reshape(len(CLASSES),len(CLASSES))
    return {'first_run_id':first_id,'second_run_id':second_id,'evaluation':first['evaluation'],'shared_rows':len(joined),
            'total_disagreements':len(disagreements),'agreement_rate':1-len(disagreements)/len(joined) if len(joined) else None,
            'first_correct_on_disagreements':int((disagreements.prediction_first==disagreements.truth_first).sum()),
            'second_correct_on_disagreements':int((disagreements.prediction_second==disagreements.truth_second).sum()),
            'prediction_pair_matrix':matrix.tolist(),'classes':CLASSES,'offset':offset,'limit':limit,'samples':rows}


def predict_dataset(job_id,dataset_id,run_id):
    d=storage.dataset(dataset_id);r=run(run_id)
    if not d or not r or r["status"]!="complete":raise ValueError("数据或已训练模型不存在")
    if d['metadata'].get('role')=='official_test' and (r.get('evaluation')!='official_test' or not r.get('freeze_sha256')):
        raise ValueError('官方测试推理仅对完成冻结评估的模型开放，请先使用开发验证示例。')
    bundle=model(r["model_path"],r.get('model_sha256'))
    input_path=resolve_record_path(d['path']);input_sha256=sha256(input_path)
    path=ARTIFACTS/"predictions"/f"prediction-{job_id}.parquet"
    counts={c:0 for c in CLASSES};offset=0;writer=None;truths=[];probabilities=[]
    start=time.perf_counter()
    try:
        batches=(batch.to_pandas() for batch in pq.ParquetFile(resolve_record_path(d["path"])).iter_batches(batch_size=10000))
        for frame,proba in predict_batches(bundle,batches):
            pred=proba.argmax(axis=1)
            truth=frame.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).fillna(-1).astype(int).to_numpy() if "attack_cat" in frame else np.full(len(frame),-1)
            out=pd.DataFrame({"row_index":np.arange(offset,offset+len(frame)),"source_id":frame["id"].to_numpy() if "id" in frame else np.arange(offset,offset+len(frame)),"truth":truth,"prediction":pred,"confidence":proba.max(axis=1)})
            for i,c in enumerate(CLASSES):out[f"p_{c}"]=proba[:,i];counts[c]+=int((pred==i).sum())
            table=pa.Table.from_pandas(out,preserve_index=False)
            if writer is None:writer=pq.ParquetWriter(path,table.schema,compression="zstd")
            writer.write_table(table)
            # Metrics on up to 1M labeled rows; never imply partial metrics cover larger files.
            if sum(len(x) for x in truths)<1000000:
                eligible=np.flatnonzero(truth>=0)[:1000000-sum(len(x) for x in truths)]
                truths.append(truth[eligible]);probabilities.append(proba[eligible])
            offset+=len(frame)
        if not offset:raise ValueError("数据文件没有记录")
    finally:
        if writer:writer.close()
    seconds=time.perf_counter()-start
    result={"id":job_id,"dataset_id":dataset_id,"run_id":run_id,"rows":offset,"seconds":seconds,"rows_per_second":offset/max(seconds,1e-9),"class_counts":counts,"path":str(path),"metrics":None,
            'input_sha256':input_sha256,'model_sha256':r.get('model_sha256') or sha256(resolve_record_path(r['model_path'])),
            'inference_context':{'preceding_rows':context_window(bundle),'order_sensitive':bool(context_window(bundle)),'ordering':'submitted file record order'}}
    if truths and sum(len(x) for x in truths):
        from .metrics import evaluate
        result["metrics"]=evaluate(np.concatenate(truths),np.concatenate(probabilities),CLASSES)
        result["metrics_rows"]=sum(len(x) for x in truths)
    write_json(ARTIFACTS/"predictions"/f"prediction-{job_id}.json",result)
    return result


def explain_sample(run_id,source_id):
    r=run(run_id)
    if not r or r.get("status")!="complete":raise ValueError("模型不存在")
    if r["evaluation"]=="official_test":val=pd.read_parquet(DATA/"processed"/"unsw-nb15"/"official_test.parquet")
    else:_,val,_=load_development(r.get('development_role',r.get("evaluation","validation")))
    frame=val[val.id==source_id].head(1)
    if frame.empty:raise ValueError("样本不在该评估集合内")
    from .explanations import explain_frame
    bundle=model(r['model_path'],r.get('model_sha256'));window=context_window(bundle)
    if window:
        ordered=val.sort_index(kind='stable');position=int(np.flatnonzero(ordered.id.to_numpy()==source_id)[0])
        context=ordered.iloc[max(0,position-window):position]
        conditional=FixedCausalContext(bundle,context)
        explanation=explain_frame(r,conditional,frame,source_id)
        explanation.update(context_rows=len(context),context_scope='Preceding original-file-order flows held fixed; attributions explain current-row fields only')
        return explanation
    return explain_frame(r,bundle,frame,source_id)


def prediction_input(result):
    dataset=storage.dataset(result['dataset_id'])
    if not dataset:raise ValueError('原检测输入记录不存在')
    path=resolve_record_path(dataset['path'])
    if result.get('input_sha256') and sha256(path)!=result['input_sha256']:raise ValueError('原检测输入已经更改，请重新检测后再解释或导出原始字段')
    return path


def explain_prediction(id,row_number):
    result=read_json(ARTIFACTS/'predictions'/f'prediction-{id}.json')
    if not result:raise ValueError('检测结果不存在')
    if row_number<1 or row_number>result['rows']:raise ValueError('检测记录行号超出范围')
    record=run(result['run_id'])
    if not record or record.get('status')!='complete':raise ValueError('原检测模型不可用')
    current_sha=record.get('model_sha256') or sha256(resolve_record_path(record['model_path']))
    if result.get('model_sha256') and result['model_sha256']!=current_sha:raise ValueError('模型包已经更改，请重新检测后再解释')
    source=prediction_input(result);bundle=model(record['model_path'],record.get('model_sha256'));window=context_window(bundle)
    selected=input_window(source,row_number-1,window);frame=selected.tail(1).copy()
    explained_bundle=FixedCausalContext(bundle,selected.iloc[:-1]) if window else bundle
    probability=explained_bundle.predict_proba(frame)[0]
    saved=page_parquet(result['path'],row_number-1,1)[0]
    expected=np.array([saved['p_'+c] for c in CLASSES])
    if not np.allclose(probability,expected,rtol=1e-5,atol=1e-7):raise ValueError('原输入重算概率与已保存的检测结果不一致，不能提供该记录的解释')
    from .explanations import explain_frame
    explanation=explain_frame(record,explained_bundle,frame,saved.get('source_id'))
    explanation.update(prediction_job_id=id,row_number=row_number,input_sha256=result.get('input_sha256'),
                       source_scope='Exact row position of the stored detection input, rechecked against its saved prediction; not a lookup in benchmark evaluation rows')
    if window:explanation.update(context_rows=len(selected)-1,context_scope='Exact preceding input records held fixed; attributions explain current-row fields only')
    return explanation


def prediction_export_batches(result,include_input=True):
    predictions=pq.ParquetFile(resolve_record_path(result['path'])).iter_batches(batch_size=10000)
    if not include_input:
        for batch in predictions:yield batch.to_pandas()
        return
    source=pq.ParquetFile(prediction_input(result)).iter_batches(batch_size=10000);offset=0
    for incoming,predicted in zip(source,predictions,strict=True):
        raw=incoming.to_pandas().reset_index(drop=True);out=predicted.to_pandas().reset_index(drop=True)
        if len(raw)!=len(out) or not np.array_equal(out.row_index,np.arange(offset,offset+len(out))):raise ValueError('原输入与预测行序号不一致，不能合并导出')
        occupied=set(out.columns);rename={}
        for column in raw.columns:
            candidate=column
            while candidate in occupied:candidate='input_'+candidate
            occupied.add(candidate);rename[column]=candidate
        yield pd.concat([raw.rename(columns=rename),out],axis=1)
        offset+=len(out)
    if offset!=result['rows']:raise ValueError('输入和预测行数与检测记录不符')

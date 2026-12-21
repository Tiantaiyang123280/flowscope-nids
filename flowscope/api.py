import asyncio
import json
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import FastAPI,UploadFile,File,HTTPException,Query
from fastapi.responses import FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from .paths import ROOT,DATA,ARTIFACTS,RUNTIME,RESEARCH,ensure_dirs,resolve_record_path
from .io import read_json,write_json,sha256
from .data import CLASSES
from .flow_schema import UNSW_UPLOAD_SCHEMA
from . import storage,service

pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix="flowscope")


@asynccontextmanager
async def lifespan(app):
    ensure_dirs();storage.initialize();storage.recover_jobs();service.register_builtin()
    yield


from .lecture import router as lecture_router
app=FastAPI(title="FlowScope 网络入侵检测研究平台",version="3.0.0",lifespan=lifespan)
app.include_router(lecture_router)


@app.exception_handler(ValueError)
async def value_error(request,exc):return JSONResponse(status_code=422,content={"detail":str(exc)})


@app.get("/api/health")
def health():return {"status":"ok","version":"3.0.0"}


@app.get("/api/overview")
def overview():
    manifest=read_json(DATA/"processed"/"unsw-nb15"/"manifest.json",{})
    allruns=service.runs();complete=[r for r in allruns if r.get("status")=="complete"]
    validation=[r for r in complete if r["evaluation"]=="validation"]
    tested=[r for r in complete if r["evaluation"]=="official_test"]
    best=max(validation,key=lambda r:r["metrics"]["macro_f1"],default=None)
    confirmation=service.confirmed_official_result()
    return {"dataset":"UNSW-NB15","classes":CLASSES,"manifest":manifest,"run_count":len(complete),"validation_run_count":len(validation),"test_run_count":len(tested),
            "best_validation":best,'official_result':confirmation,
            "jobs":storage.jobs()[:8],"evidence":read_json(RESEARCH/"evidence.json",{"sota_status":"not_verified","decision_summary":"公开对标审计进行中。"}),
            "hardware":{"cpu":"Intel Core Ultra 7 155H","memory_gb":31.5,"training_threads":8,"accelerator":"CPU"}}


@app.get("/api/datasets")
def list_datasets():return storage.datasets()


@app.get("/api/datasets/sample")
def download_sample():
    p=DATA/"processed"/"unsw-nb15"/"demo_flows.csv"
    if not p.is_file():
        p=ROOT/"demo"/"sample_flows.csv"
    if not p.is_file():raise HTTPException(404,"示例数据尚未生成")
    return FileResponse(p,filename="flowscope_demo_flows.csv",media_type="text/csv")


@app.get("/api/datasets/{id}")
def dataset_summary(id:str):return service.dataset_summary(id)


@app.post("/api/datasets")
async def upload_dataset(file:UploadFile=File(...)):
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in [".csv",".parquet"]:raise HTTPException(422,"请上传 CSV 或 Parquet 文件")
    id="upload-"+uuid.uuid4().hex[:12];raw=DATA/"uploads"/(id+suffix);out=DATA/"uploads"/(id+".processed.parquet")
    size=0
    try:
        with raw.open("wb") as f:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>1024**3:raise ValueError("文件超过 1 GB，请分批上传")
                f.write(chunk)
        if not size:raise ValueError("文件为空")
        schema=read_json(DATA/"processed"/"unsw-nb15"/"manifest.json", UNSW_UPLOAD_SCHEMA)
        writer=None;rows=0;columns=[];class_counts={};missing=0
        batches=pd.read_csv(raw,encoding="utf-8-sig",chunksize=20000) if suffix==".csv" else (b.to_pandas() for b in pq.ParquetFile(raw).iter_batches(batch_size=20000))
        try:
            for frame in batches:
                if not columns:
                    columns=frame.columns.tolist()
                    absent=[x for x in schema["features"] if x not in columns]
                    if absent:raise ValueError("缺少特征列："+", ".join(absent))
                for c in schema["categorical"]:frame[c]=frame[c].fillna("__MISSING__").astype(str)
                for c in schema["numeric"]:frame[c]=pd.to_numeric(frame[c],errors="coerce").replace([np.inf,-np.inf],np.nan).astype(float)
                missing+=int(frame[schema["features"]].isna().sum().sum())
                if "attack_cat" in frame:
                    frame["attack_cat"]=frame.attack_cat.fillna("Unknown").astype(str).str.strip().replace({"Backdoors":"Backdoor"})
                    for c,n in frame.attack_cat.value_counts().items():class_counts[c]=class_counts.get(c,0)+int(n)
                table=pa.Table.from_pandas(frame,preserve_index=False)
                if writer is None:writer=pq.ParquetWriter(out,table.schema,compression="zstd")
                writer.write_table(table);rows+=len(frame)
        finally:
            if writer:writer.close()
            if hasattr(batches,"close"):batches.close()
        if rows==0:raise ValueError("文件没有数据行")
        meta={"rows":rows,"columns":columns,"role":"user_upload","builtin":False,"class_counts":class_counts,"missing_cells":missing,"sha256":sha256(out),"upload_bytes":size}
        storage.put_dataset(id,file.filename or id,out,meta)
        # Preserve CSV input separately; Parquet input is already canonical.
        return storage.dataset(id)
    except Exception:
        # Only files created for this failed upload are removed.
        raw.unlink(missing_ok=True)
        if out!=raw:out.unlink(missing_ok=True)
        raise


@app.get("/api/runs")
def list_runs():return service.runs()


@app.get("/api/runs/{id}")
def get_run(id:str):
    r=service.run(id)
    if not r:raise HTTPException(404,"实验不存在")
    return r


@app.get("/api/runs/{id}/samples")
def samples(id:str,offset:int=0,limit:int=50,error_only:bool=False,class_name:str|None=None):
    r=service.run(id)
    if not r or not r.get("prediction_path"):raise HTTPException(404,"预测记录尚未生成")
    return {"rows":service.page_parquet(r["prediction_path"],offset,limit,error_only,class_name),"offset":offset,"limit":limit}


@app.get("/api/runs/{id}/explain/{source_id}")
def explain(id:str,source_id:int):return service.explain_sample(id,source_id)


@app.get('/api/runs/{id}/disagreements')
def disagreements(id:str,other_id:str,offset:int=0,limit:int=20):return service.compare_runs(id,other_id,offset,limit)


@app.get("/api/runs/{id}/export")
def export_run(id:str,format:str="json"):
    r=service.run(id)
    if not r:raise HTTPException(404,"实验不存在")
    if format=="predictions":
        if r.get('status')!='complete' or not r.get('prediction_path'):raise HTTPException(404,'预测结果尚未生成')
        path=resolve_record_path(r['prediction_path'])
        if not path.exists():raise HTTPException(404,'预测文件不可用')
        return FileResponse(path,filename=id+".parquet")
    return FileResponse(ARTIFACTS/"runs"/id/"run.json",filename=id+".json",media_type="application/json")


@app.get('/api/runs/{id}/model')
def download_model(id:str):
    r=service.run(id)
    if not r or r.get('status')!='complete' or not r.get('model_path'):raise HTTPException(404,'模型包尚未生成')
    path=resolve_record_path(r['model_path'])
    if not path.is_file() or not path.resolve().is_relative_to((ARTIFACTS/'models').resolve()):raise HTTPException(404,'模型包不可用')
    if r.get('model_sha256') and sha256(path)!=r['model_sha256']:raise HTTPException(409,'模型包校验值与实验记录不一致')
    return FileResponse(path,filename=id+'.joblib',media_type='application/octet-stream')


@app.get('/api/runs/{id}/package')
def download_complete_package(id:str):
    record=service.run(id)
    if not record or record.get('status')!='complete':raise HTTPException(404,'模型尚未完成')
    validation=read_json(RESEARCH/'portable_ordered_validation.json',{})
    if not validation.get('passed') or validation.get('adapter_sha256')!=sha256(ROOT/'flowscope/portable_ordered.py'):
        raise HTTPException(409,'完整推理包尚未完成核验')
    selected=next((v for v in validation.get('checks',[]) if v['run_id']==id),None)
    if not selected:raise HTTPException(404,'该模型的完整推理包尚未生成')
    if selected['contract']['original_model_sha256']!=record.get('model_sha256'):raise HTTPException(409,'模型版本已经更改')
    path=resolve_record_path(selected['archive'])
    if not path.is_file() or not path.resolve().is_relative_to((ARTIFACTS/'deployments/complete').resolve()):raise HTTPException(404,'完整推理包不可用')
    if sha256(path)!=selected['archive_sha256']:raise HTTPException(409,'完整推理包校验失败')
    return FileResponse(path,filename=id+'-complete.zip',media_type='application/zip')


class PredictionRequest(BaseModel):
    dataset_id:str
    run_id:str


def perform_prediction(id,payload):
    storage.update_job(id,"running")
    try:storage.update_job(id,"complete",service.predict_dataset(id,payload["dataset_id"],payload["run_id"]))
    except Exception as e:storage.update_job(id,"failed",error=str(e))


@app.post("/api/predictions")
def predict(payload:PredictionRequest):
    if not storage.dataset(payload.dataset_id):raise HTTPException(404,"数据不存在")
    if not service.run(payload.run_id):raise HTTPException(404,"模型不存在")
    d=storage.dataset(payload.dataset_id);r=service.run(payload.run_id)
    if d['metadata'].get('role')=='official_test' and (r.get('evaluation')!='official_test' or not r.get('freeze_sha256')):
        raise HTTPException(409,'官方测试性能仅供冻结候选最终评估。请选择开发验证示例，或在最终评估后使用对应模型。')
    id="predict-"+uuid.uuid4().hex[:12];data=payload.model_dump()
    storage.create_job(id,"predict",data);pool.submit(perform_prediction,id,data)
    return {"job_id":id}


@app.get("/api/predictions/{id}")
def get_prediction(id:str,offset:int=0,limit:int=100):
    result=read_json(ARTIFACTS/"predictions"/f"prediction-{id}.json")
    if not result:raise HTTPException(404,"检测结果尚未生成")
    return {**result,"samples":service.page_parquet(result["path"],offset,limit)}


@app.get("/api/predictions/{id}/export")
def export_predictions(id:str,format:str="parquet",include_input:bool=True):
    r=read_json(ARTIFACTS/"predictions"/f"prediction-{id}.json")
    if not r:raise HTTPException(404,"结果不存在")
    if format not in ['csv','parquet']:raise HTTPException(422,'导出格式仅支持 CSV 或 Parquet')
    suffix='with-input' if include_input else 'predictions-only'
    if format=="csv":
        p=ARTIFACTS/"predictions"/f"prediction-{id}-{suffix}.csv"
        if include_input:service.prediction_input(r)
        if not p.exists():
            temporary=p.with_name(p.name+'.'+uuid.uuid4().hex[:8]+'.partial')
            first=True
            for frame in service.prediction_export_batches(r,include_input):
                frame.to_csv(temporary,index=False,mode="w" if first else "a",header=first,encoding="utf-8-sig" if first else "utf-8")
                first=False
            temporary.replace(p)
        return FileResponse(p,filename=f"detection-{id}.csv")
    if include_input:
        service.prediction_input(r);p=ARTIFACTS/'predictions'/f'prediction-{id}-with-input.parquet'
        if not p.exists():
            temporary=p.with_name(p.name+'.'+uuid.uuid4().hex[:8]+'.partial')
            writer=None
            try:
                for frame in service.prediction_export_batches(r,True):
                    table=pa.Table.from_pandas(frame,preserve_index=False)
                    if writer is None:writer=pq.ParquetWriter(temporary,table.schema,compression='zstd')
                    writer.write_table(table)
            finally:
                if writer:writer.close()
            temporary.replace(p)
        return FileResponse(p,filename=f'detection-{id}.parquet')
    return FileResponse(resolve_record_path(r["path"]),filename=f"detection-{id}.parquet")


@app.get('/api/predictions/{id}/explain/{row_number}')
def explain_prediction(id:str,row_number:int):return service.explain_prediction(id,row_number)


class TrainingRequest(BaseModel):
    model:str="lightgbm"
    seed:int=42
    engineered:bool=False
    weight_power:float=Field(default=0,ge=0,le=1)


def perform_training(id,payload):
    storage.update_job(id,"running")
    try:
        args=[sys.executable,"-m","flowscope.experiments","train","--model",payload["model"],"--seed",str(payload["seed"]),"--run-id",id,"--weight-power",str(payload["weight_power"])]
        if payload["engineered"]:args.append("--engineered")
        log=RUNTIME/(id+".log")
        with log.open("w",encoding="utf-8") as f:
            result=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:raise ValueError(log.read_text(encoding="utf-8",errors="replace")[-3000:])
        storage.update_job(id,"complete",{"run_id":id})
    except Exception as e:storage.update_job(id,"failed",error=str(e))


@app.post("/api/jobs")
def train_job(payload:TrainingRequest):
    if payload.model not in ["lightgbm","xgboost","catboost","random_forest","extra_trees","logistic","mlp","tabm"]:raise HTTPException(422,"不支持的模型")
    if any(r["status"]=="running" for r in service.runs()) or any(j["kind"]=="train" and j["status"] in ["queued","running"] for j in storage.jobs()):raise HTTPException(409,"已有训练任务运行，请等待完成")
    id=payload.model+"-"+uuid.uuid4().hex[:10];data=payload.model_dump()
    storage.create_job(id,"train",data);pool.submit(perform_training,id,data)
    return {"job_id":id}


@app.get("/api/jobs")
def jobs(limit:int=100,offset:int=0):return storage.jobs(limit,offset)


@app.get("/api/jobs/{id}")
def job(id:str):
    r=storage.job(id)
    if not r:raise HTTPException(404,"任务不存在")
    return r


@app.get("/api/evidence")
def evidence():
    evidence_record = read_json(RESEARCH / 'evidence.json', {
        'sota_status': 'not_verified', 'sources': [], 'decision_summary': '文献与协议审计进行中',
    })
    rank = read_json(RESEARCH / 'cic_conn5tuple_public_best_20261202.json', {})
    result = RESEARCH / 'cic_conn5tuple_full_refit_20261202_confirmation.json'
    proof = RESEARCH / 'cic_conn5tuple_full_refit_20261202_validation.json'
    if (rank.get('scoped_public_best_verified') and result.is_file() and proof.is_file()
            and rank.get('result_sha256') == sha256(result) and rank.get('verification_sha256') == sha256(proof)):
        score, reference = rank['model_macro_f1'], rank['published_best']
        evidence_record['sota_status'] = 'verified_public_best_on_cic2017_published_conn5tuple_five_class_protocol'
        evidence_record['verified_public_best'] = {
            'benchmark': '修正 CIC-IDS2017 公开连接分组五分类', 'macro_f1': score, 'reference': reference,
            'paired_ci95': rank['paired_split_ci95'], 'partitions': len(rank['full_sklearn_1_5_2_partition_replays']),
        }
        evidence_record['decision_summary'] = f'修正 CIC-IDS2017 公开连接分组五分类的十组平均 Macro-F1 为 {score:.5f}，公开对照为 {reference:.5f}。'
        evidence_record.setdefault('sources', []).append(dict(
            title='修正 CIC-IDS2017 连接分组五分类', url=rank['source_paper'],
            protocol='DistriNet 修订版 · 方向五元组 · 划分种子 42–51',
            reported_metrics=f'公开 Macro-F1 {reference:.5f} · 项目 {score:.5f}',
            limitations='配对区间按相互重叠的十组划分估计。', status='同协议已核验',
        ))
    return evidence_record


@app.get("/api/features")
def feature_stats():
    cached=read_json(DATA/"processed"/"unsw-nb15"/"feature_statistics.json")
    if cached:return cached
    p=DATA/"processed"/"unsw-nb15"
    schema=read_json(p/"manifest.json")
    if not schema:raise HTTPException(404,"数据尚未准备")
    frame=pd.read_parquet(p/"official_train.parquet")
    numeric=frame[schema["numeric"]].replace([np.inf,-np.inf],np.nan)
    corr=numeric.corr().fillna(0)
    result={"columns":corr.columns.tolist(),"correlation":corr.round(4).to_numpy().tolist(),
            "describe":numeric.describe(percentiles=[.05,.5,.95]).replace([np.inf,-np.inf],np.nan).fillna(0).to_dict(),"source":"official_train"}
    write_json(p/"feature_statistics.json",result)
    return result


@app.get('/api/research-progress')
def research_progress():
    return {'research':read_json(RESEARCH/'research_progress.json',{}),'confirmation':read_json(RESEARCH/'confirmation_progress.json',{}),
            'feature_selection':read_json(RESEARCH/'feature_selection.json',{}),
            'additional':read_json(RESEARCH/'additional_research.json',{}),
            'tabm':read_json(RESEARCH/'tabm_progress.json',{}),
            'generalization':read_json(RESEARCH/'generalization_progress.json',{}),
            'ovr':read_json(RESEARCH/'ovr_progress.json',{}),'hard_samples':read_json(RESEARCH/'hard_samples_progress.json',{}),
            'kernel':read_json(RESEARCH/'kernel_progress.json',{}),
            'cross_family':read_json(RESEARCH/'cross_family_progress.json',{}),
            'hierarchical':read_json(RESEARCH/'hierarchical_progress.json',{}),
            'duplicate_weighting':read_json(RESEARCH/'duplicate_weighting_progress.json',{}),
            'forest_generalization':read_json(RESEARCH/'forest_generalization_progress.json',{}),
            'tabr':read_json(RESEARCH/'tabr_progress.json',{}),
            'retrieval_fusion':read_json(RESEARCH/'retrieval_fusion_development.json',{}),
            'confusion_focus':read_json(RESEARCH/'confusion_focus_progress.json',{}),
            'pairwise_focus':read_json(RESEARCH/'pairwise_focus_progress.json',{}),
            'cic':{k:v for k,v in read_json(RESEARCH/'cic_progress.json',{}).items() if k in ['status','seed','protocol','train_rows','evaluation_rows','source_file','rows_written']}}


@app.get('/api/studies/unsw-focus')
def unsw_focus_summary():
    from .focus_platform import summary
    return summary()


@app.get('/api/studies/cic-rebuild')
def cic_rebuild_summary():
    from .cic_rebuild_platform import summary
    return summary()


@app.get('/api/studies/cic-rebuild/detectors')
def cic_rebuild_detectors():
    from .cic_vote_inference import available_variants, verified_scope
    frozen, plan = verified_scope()
    return {'seeds': [entry['seed'] for entry in frozen['seeds']], 'fields': plan['features'],
            'classes': plan['classes'], 'variants': available_variants()}


@app.get('/api/studies/cic-rebuild/detection-sample')
def cic_rebuild_detection_sample():
    sample = ROOT/'output/examples/cic2017-reconstructed-development-64.csv'
    if not sample.is_file():
        raise HTTPException(404, '示例文件尚未准备。')
    return FileResponse(sample, filename=sample.name, media_type='text/csv')


def perform_cic_rebuild_detection(identity, source, seed, variant):
    from .cic_vote_inference import predict
    output = ARTIFACTS/'predictions'/(identity+'.parquet')
    storage.update_job(identity, 'running')
    try:
        rows = predict(source, output, seed, variant)
        storage.update_job(identity, 'complete', {'rows': rows, 'seed': seed, 'variant': variant, 'sha256': sha256(output)})
    except (ValueError, OSError, pa.ArrowException) as error:
        storage.update_job(identity, 'failed', error=str(error))
    except Exception:
        storage.update_job(identity, 'failed', error='模型校验或推理失败。请检查模型文件。')
        raise


@app.post('/api/studies/cic-rebuild/detections', status_code=202)
async def upload_cic_rebuild_detection(seed: int = 42, variant: str = 'equal_vote', file: UploadFile = File(...)):
    from .cic_vote_inference import available_variants, validate_header, verified_scope
    frozen, plan = await asyncio.to_thread(verified_scope)
    if seed not in [entry['seed'] for entry in frozen['seeds']]:
        raise HTTPException(422, '请选择已核验的模型种子。')
    if variant not in [entry['id'] for entry in await asyncio.to_thread(available_variants)]:
        raise HTTPException(422, '请选择已核验的检测模型。')
    suffix = Path(file.filename or '').suffix.lower()
    if suffix not in {'.csv', '.parquet'}:
        raise HTTPException(422, '请使用 CSV 或 Parquet 文件。')
    identity = 'cic-rebuild-predict-'+uuid.uuid4().hex[:12]
    folder = DATA/'uploads'/identity
    folder.mkdir(parents=True)
    source = folder/('source'+suffix)
    accepted = False
    try:
        size = 0
        with source.open('wb') as stream:
            while block := await file.read(1024*1024):
                size += len(block)
                if size > 1024**3:
                    raise HTTPException(413, '上传文件超过 1 GB。')
                stream.write(block)
        await asyncio.to_thread(validate_header, source, plan['features'])
        storage.create_job(identity, 'cic_rebuild_predict', {'seed': seed, 'variant': variant, 'name': Path(file.filename or '').name})
        accepted = True
        pool.submit(perform_cic_rebuild_detection, identity, source, seed, variant)
        return {'job_id': identity}
    except pa.ArrowException as error:
        raise HTTPException(422, '无法读取 Parquet 文件。') from error
    finally:
        await file.close()
        if not accepted:
            source.unlink(missing_ok=True)
            folder.rmdir()


def cic_rebuild_detection_result(identity):
    job = storage.job(identity)
    if not job or job['kind'] != 'cic_rebuild_predict' or job['status'] != 'complete':
        raise HTTPException(404, '检测结果尚未生成。')
    path = ARTIFACTS/'predictions'/(job['id']+'.parquet')
    if not path.is_file():
        raise HTTPException(404, '检测结果文件不存在。')
    return job['result'], path


@app.get('/api/studies/cic-rebuild/detections/{identity}')
def cic_rebuild_detection_page(identity: str, offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
    result, path = cic_rebuild_detection_result(identity)
    return {**result, 'samples': service.page_parquet(path, offset, limit)}


@app.get('/api/studies/cic-rebuild/detections/{identity}/export')
def export_cic_rebuild_detection(identity: str):
    result, path = cic_rebuild_detection_result(identity)
    if sha256(path) != result['sha256']:
        raise HTTPException(409, '检测结果校验失败。')
    return FileResponse(path, filename=path.name, media_type='application/vnd.apache.parquet')


@app.get('/api/studies/unsw-focus/model-package')
def unsw_focus_model_package():
    from .focus_platform import summary
    from .portable_unsw import package
    path=package(summary()['best_development_id'])
    return FileResponse(path,filename=path.name,media_type='application/zip')


@app.get('/api/features/ambiguity')
def feature_ambiguity():
    return read_json(RESEARCH/'exact_feature_ambiguity_train.json',{})


@app.get('/api/benchmarks')
def benchmarks():
    schema=read_json(DATA/'processed/cic-cns2022-native16-v1/manifest.json',{})
    rows=[]
    for p in (ARTIFACTS/'benchmarks/cic-cns2022-native16-v1/runs').glob('*/run.json'):
        r=read_json(p)
        rows.append({k:v for k,v in r.items() if k in ['id','status','seed','protocol','evaluation','feature_count','train_rows','evaluation_rows','train_seconds','validation_rows_with_train_feature_overlap','limitations','sota_claim_allowed']}
                    | {'macro_f1':r.get('metrics',{}).get('macro_f1'),'accuracy':r.get('metrics',{}).get('accuracy')})
    complete=[r['macro_f1'] for r in rows if r['status']=='complete']
    return {'cic':{'protocol':schema.get('protocol'),'source':schema.get('dataset_source'),'class_count':len(schema.get('classes',[])),
                   'rows':schema.get('row_count'),'split':schema.get('split'),'validation_supports':schema.get('supports',{}).get('validation',{}),
                   'sota_claim_allowed':False,'runs':rows,'macro_f1_mean':float(np.mean(complete)) if complete else None,
                   'macro_f1_sample_std':float(np.std(complete,ddof=1)) if len(complete)>1 else None,
                   'scope':'Independent native-16 exploration; not the custom-PCAP paper protocol and not an official CIC test partition'}}


@app.get('/api/deliverables')
def deliverables():
    return [{'id':id,'name':name,'bytes':p.stat().st_size,'status':'verified','url':'/api/deliverables/'+id} for id,name,p in verified_deliverables()]


@app.get('/api/benchmarks/nf-v3')
def nf_benchmark():
    from .nf_platform import summary
    return summary()


@app.get('/api/benchmarks/nf-v3/runs/{id}/predictions')
def nf_predictions(id:str,offset:int=0,limit:int=20):
    from .nf_platform import prediction_rows
    return prediction_rows(id,offset,limit)


@app.get('/api/benchmarks/nf-v3/runs/{id}/export')
def nf_prediction_export(id:str):
    from .nf_platform import prediction_file
    return FileResponse(prediction_file(id),filename=id+'-predictions.parquet')


@app.get('/api/benchmarks/nf-v3/detectors')
def nf_detectors():
    from .nf_detection import detectors
    return detectors()


@app.get('/api/benchmarks/nf-v3/detection-sample')
def nf_detection_sample():
    path=ROOT/'output/examples/NF统计检测_重复ID无标签.csv'
    if not path.exists():raise HTTPException(404,'NF开发验证示例尚未生成')
    return FileResponse(path,filename='NF统计检测示例.csv',media_type='text/csv')


@app.get('/api/benchmarks/nf-v3/detectors/{id}/package')
def nf_detector_package(id:str):
    from .nf_deployment import package
    return FileResponse(package(id),filename=id+'-model-package.zip',media_type='application/zip')


@app.get('/api/benchmarks/nf-cic2018-v3')
def nf_cic_summary():
    from .nf_cic2018_platform import summary
    return summary()


@app.get('/api/benchmarks/nf-cic2018-paper20')
def nf_cic_paper20_summary():
    from .nf_cic2018_paper20_platform import summary
    return summary()


@app.get('/api/benchmarks/nf-cic2018-paper20/runs/{id}/predictions')
def nf_cic_paper20_predictions(id:str,offset:int=0,limit:int=20):
    from .nf_cic2018_paper20_platform import predictions
    return predictions(id,offset,limit)


@app.get('/api/benchmarks/nf-cic2018-paper20/runs/{id}/export')
def nf_cic_paper20_export(id:str):
    from .nf_cic2018_paper20_platform import prediction_file
    path,_=prediction_file(id)
    return FileResponse(path,filename=id+'-validation.parquet',media_type='application/octet-stream')


@app.get('/api/benchmarks/nf-cic2018-paper20/ordered-alerts/{seed}/export')
def nf_cic_paper20_ordered_alert_export(seed: int):
    from .nf_cic2018_paper20_platform import ordered_alert_export
    path = ordered_alert_export(seed)
    return FileResponse(path, filename=f'graphids-ordered-alerts-seed-{seed}.parquet', media_type='application/octet-stream')


@app.get('/api/studies/tabicl')
def tabicl_summary():
    from .tabicl_platform import summary
    return summary()


@app.get('/api/studies/tabicl/runs/{id}/predictions')
def tabicl_predictions(id:str,offset:int=0,limit:int=20):
    from .tabicl_platform import page
    return page(id,offset,limit)


@app.get('/api/studies/tabicl/runs/{id}/export')
def tabicl_export(id:str):
    from .tabicl_platform import prediction_file
    return FileResponse(prediction_file(id),filename=id+'-validation.parquet')


@app.get('/api/benchmarks/nf-cic2018-v3/runs/{id}/predictions')
def nf_cic_predictions(id:str,offset:int=0,limit:int=20):
    from .nf_cic2018_platform import predictions
    return predictions(id,offset,limit)


@app.get('/api/benchmarks/nf-cic2018-v3/runs/{id}/export')
def nf_cic_export(id:str):
    from .nf_cic2018_platform import prediction_file
    path,_=prediction_file(id)
    return FileResponse(path,filename=id+'-validation.parquet',media_type='application/octet-stream')


@app.post('/api/benchmarks/nf-v3/detections')
async def nf_detection_upload(run_id:str,file:UploadFile=File(...)):
    from . import nf_detection as detection
    detection.detector(run_id)
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in ['.csv','.parquet']:raise HTTPException(422,'请上传CSV或Parquet')
    id='nf-predict-'+uuid.uuid4().hex[:12];folder=detection.UPLOADS/id;folder.mkdir(parents=True,exist_ok=True);raw=folder/('source'+suffix);size=0
    with raw.open('wb') as output:
        while chunk:=await file.read(1024*1024):
            size+=len(chunk)
            if size>1024**3:raise HTTPException(413,'文件超过1GB，请分批上传')
            output.write(chunk)
    if not size:raise HTTPException(422,'文件为空')
    try:detection.validate_header(raw)
    except Exception as exc:raise HTTPException(422,str(exc)) from exc
    payload={'run_id':run_id,'source_path':str(raw),'source_sha256':sha256(raw),'original_filename':file.filename or raw.name}
    storage.create_job(id,'nf_predict',payload);pool.submit(detection.perform,id,payload);return {'job_id':id}


@app.get('/api/benchmarks/nf-v3/detections/{id}')
def nf_detection_result(id:str,offset:int=0,limit:int=20):
    from .nf_detection import page
    return page(id,offset,limit)


@app.get('/api/benchmarks/nf-v3/detections/{id}/explain/{row_number}')
def nf_detection_explain(id:str,row_number:int):
    from .nf_detection import explain
    return explain(id,row_number)


@app.get('/api/benchmarks/nf-v3/detections/{id}/export')
def nf_detection_export(id:str,format:str='parquet'):
    from .nf_detection import export
    return FileResponse(export(id,format),filename=f'nf-detection-{id}.{format}')


@app.get('/api/benchmarks/nf-v3/graph-detectors')
def graph_detectors():
    from .nf_graph_detection import detectors
    return detectors()


@app.get('/api/benchmarks/nf-v3/graph-detection-sample')
def graph_detection_sample():
    path=ROOT/'output/examples/NF完整图检测_重复ID无标签.csv'
    if not path.exists():raise HTTPException(404,'完整图调用示例尚未生成')
    return FileResponse(path,filename=path.name,media_type='text/csv')


@app.get('/api/benchmarks/nf-v3/graph-detectors/{id}/package')
def graph_detector_package(id:str):
    from .nf_graph_deployment import package
    return FileResponse(package(id),filename=id+'-model-package.zip',media_type='application/zip')


@app.post('/api/benchmarks/nf-v3/graph-detections')
async def graph_detection_upload(run_id:str,file:UploadFile=File(...)):
    from . import nf_graph_detection as detection
    info=detection.detector(run_id);suffix=Path(file.filename or '').suffix.lower()
    if suffix not in ['.csv','.parquet']:raise HTTPException(422,'请上传CSV或Parquet')
    id='nf-graph-'+uuid.uuid4().hex[:12];folder=detection.UPLOADS/id;folder.mkdir(parents=True,exist_ok=True);raw=folder/('source'+suffix);size=0
    with raw.open('wb') as output:
        while chunk:=await file.read(1024*1024):
            size+=len(chunk)
            if size>1024**3:raise HTTPException(413,'文件超过1GB，请选择规模更小的完整评估图')
            output.write(chunk)
    if not size:raise HTTPException(422,'文件为空')
    try:detection.validate_header(raw,info)
    except Exception as exc:raise HTTPException(422,str(exc)) from exc
    payload={'run_id':run_id,'source_path':str(raw),'source_sha256':sha256(raw),'original_filename':file.filename or raw.name}
    storage.create_job(id,'nf_graph_predict',payload);pool.submit(detection.perform,id,payload);return {'job_id':id}


@app.get('/api/benchmarks/nf-v3/graph-detections/{id}')
def graph_detection_page(id:str,offset:int=0,limit:int=20):
    from .nf_graph_detection import page
    return page(id,offset,limit)


@app.post('/api/benchmarks/nf-v3/graph-detections/full-development')
def graph_full_development(run_id:str):
    from . import nf_graph_detection as detection
    id='nf-graph-'+uuid.uuid4().hex[:12];payload=detection.full_development_payload(run_id,id)
    storage.create_job(id,'nf_graph_predict',payload);pool.submit(detection.perform,id,payload);return {'job_id':id}


@app.get('/api/benchmarks/nf-v3/graph-detections/{id}/explain/{row_number}')
def graph_detection_explain(id:str,row_number:int):
    from .nf_graph_detection import explain
    return explain(id,row_number)


@app.get('/api/benchmarks/nf-v3/graph-detections/{id}/export')
def graph_detection_export(id:str,format:str='parquet'):
    from .nf_graph_detection import export
    return FileResponse(export(id,format),filename=f'nf-graph-{id}.{format}')


@app.get('/api/benchmarks/nf-cic2018-paper20/detectors')
def cic20_detectors():
    from .nf_cic2018_detection import detectors
    return detectors()


@app.post('/api/benchmarks/nf-cic2018-paper20/detections')
async def cic20_upload(run_id:str,file:UploadFile=File(...)):
    from . import nf_cic2018_detection as detection
    info=detection.detector(run_id);suffix=Path(file.filename or '').suffix.lower()
    if suffix not in ['.csv','.parquet']:raise HTTPException(422,'请上传CSV或Parquet')
    identity='cic20-predict-'+uuid.uuid4().hex[:12];folder=detection.UPLOADS/identity;folder.mkdir(parents=True,exist_ok=True);raw=folder/('source'+suffix);size=0
    with raw.open('wb') as output:
        while chunk:=await file.read(1024*1024):
            size+=len(chunk)
            if size>1024**3:raise HTTPException(413,'上传文件超过1GB')
            output.write(chunk)
    try:detection.validate_header(raw,info)
    except Exception as exc:raise HTTPException(422,str(exc)) from exc
    payload={'run_id':run_id,'source_path':str(raw),'source_sha256':sha256(raw),'original_filename':file.filename or raw.name}
    storage.create_job(identity,'cic20_predict',payload);pool.submit(detection.perform,identity,payload);return {'job_id':identity}


@app.get('/api/benchmarks/nf-cic2018-paper20/detection-sample')
def cic20_detection_sample():
    path=ROOT/'output/examples/CIC2018完整图检测_无标签重复ID.csv'
    if not path.is_file():raise HTTPException(404,'调用示例尚未准备')
    return FileResponse(path,filename=path.name,media_type='text/csv')


@app.get('/api/benchmarks/nf-cic2018-paper20/detectors/{identity}/package')
def cic20_model_package(identity:str):
    from .nf_cic2018_deployment import package
    return FileResponse(package(identity),filename=identity+'-package.zip',media_type='application/zip')


@app.post('/api/benchmarks/nf-cic2018-paper20/detections/full-development')
def cic20_development_detection(run_id:str):
    from . import nf_cic2018_detection as detection
    identity='cic20-predict-'+uuid.uuid4().hex[:12];payload=detection.full_development_payload(run_id,identity)
    storage.create_job(identity,'cic20_predict',payload);pool.submit(detection.perform,identity,payload);return {'job_id':identity}


@app.get('/api/benchmarks/nf-cic2018-paper20/detections/{identity}')
def cic20_prediction_page(identity:str,offset:int=0,limit:int=20):
    from .nf_cic2018_detection import page
    return page(identity,offset,limit)


@app.get('/api/benchmarks/nf-cic2018-paper20/detections/{identity}/explain/{row_number}')
def cic20_prediction_explain(identity:str,row_number:int):
    from .nf_cic2018_detection import explain
    return explain(identity,row_number)


@app.get('/api/benchmarks/nf-cic2018-paper20/detections/{identity}/export')
def cic20_prediction_export(identity:str,format:str='parquet'):
    from .nf_cic2018_detection import export
    return FileResponse(export(identity,format),filename=f'{identity}.{format}')


def verified_deliverables():
    report=read_json(ROOT/'output/report/report_manifest.json',{});deck=read_json(ROOT/'output/presentation/deck_manifest.json',{});video=read_json(ROOT/'output/video/video_manifest.json',{})
    source=read_json(ROOT/'output/source/source_manifest.json',{})
    candidates=[('report-pdf','研究报告 PDF',resolve_record_path(report['pdf']) if report.get('pdf') else ROOT/'output/report/项目报告_阶段稿.pdf',report,report.get('pdf_sha256')),
                ('report-docx','可编辑报告源稿',resolve_record_path(report['docx']) if report.get('docx') else ROOT/'output/report/项目报告_阶段稿.docx',report,report.get('docx_sha256')),
                ('slides','答辩 PPT',resolve_record_path(deck['path']) if deck.get('path') else ROOT/'output/presentation/missing.pptx',deck,deck.get('validation',{}).get('finalSha256')),
                ('video','实际运行演示视频',ROOT/'output/video/FlowScope演示.mp4',video,video.get('sha256')),
                ('source','源码与锁定依赖',resolve_record_path(source['archive']) if source.get('archive') else ROOT/'output/source/missing.zip',source,source.get('archive_sha256'))]
    bundle = read_json(RESEARCH / 'cic_conn5tuple_bundle_20261202_validation.json', {})
    if bundle.get('passed') and bundle.get('archive'):
        candidates.append(('cic-conn5tuple-models','CIC2017 五分类模型包',resolve_record_path(bundle['archive']),
                           {'archive_verified':True},bundle.get('archive_sha256')))
    return [(id,name,p) for id,name,p,receipt,checksum in candidates
            if (receipt.get('archive_verified') is True or receipt.get('visual_qa_passed') is True)
            and p.is_file() and p.resolve().is_relative_to((ROOT/'output').resolve()) and checksum==sha256(p)]


@app.get('/api/deliverables/{id}')
def download_deliverable(id:str):
    p=next((p for key,name,p in verified_deliverables() if key==id),None)
    if not p:raise HTTPException(404,'材料尚未生成或尚未通过当前阶段验收')
    return FileResponse(p,filename=p.name)


dist=ROOT/"frontend"/"dist"
if dist.exists():app.mount("/",StaticFiles(directory=dist,html=True),name="frontend")

"""Bounded sample-size study of normal-only numeric dependency discrimination."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,os,sys,time,subprocess,traceback
import joblib,numpy as np,pandas as pd,psutil
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_extension import NAME,PROCESSED,BENCHMARK,numeric_frame,threshold_500,binary_metrics
from .nf_copula import CopulaBundle
from .paths import ROOT,RESEARCH
from .io import read_json,write_json,sha256

SIZES=[50000,250000,1000000]
PLAN=RESEARCH/'nf_copula_scale_plan.json'
PARAMS={'n_estimators':256,'max_depth':24,'min_samples_leaf':10,'max_features':.7,'n_jobs':4,'random_state':42}


def declare():
    plan={'benchmark':NAME,'seed':42,'phase':'post_second_test_validation_development','normal_sample_sizes':SIZES,'params':PARAMS,
          'hypothesis':'A50000-row normal context can miss rare benign numeric dependencies. Test larger normal-only samples under one fixed auxiliary classifier;50k/depth24 controls the changed depth versus earlier50k/depth20.',
          'fitting':'Fit MinMax on all benign training49numeric attributes. Draw normal sample without replacement; equal number independently column-permuted samples form auxiliary target1. No real attack training examples, IP strings, labels, timestamps or row identifiers enter classifier.',
          'threshold':'500float32 validation min/max thresholds, first maximum Macro-F1; strict score>threshold',
          'selection':'Validation Macro-F1 then AP; all three fixed recipes retained. No new test calls. Any graph fusion and seed confirmation require separate declarations.',
          'resource_budget':{'total_hours':8,'per_worker_hours':2,'rss_guard_gib':22,'cpu_threads':4},
          'source_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ['nf_copula_scale.py','nf_copula.py','nf_extension.py']},'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),
          'first_and_second_test_already_opened':True,'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    if not PLAN.exists():write_json(PLAN,plan)
    elif any(read_json(PLAN).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Numeric scale plan changed')


def worker(size):
    declare();id=f'normal_copula_scale_{size}-42';dest=BENCHMARK/'copula_scale'/id;dest.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    record={'id':id,'model':'normal_numeric_dependency_extra_trees','benchmark':NAME,'seed':42,'normal_sample_size':size,'evaluation':'validation','status':'running','plan_sha256':sha256(PLAN),'pid':os.getpid(),'started_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(dest/'run.json',record)
    def progress(phase):write_json(RESEARCH/'nf_copula_scale_progress.json',{'id':id,'status':'running','phase':phase,'normal_sample_size':size,'elapsed_seconds':time.perf_counter()-started,'peak_memory_mb':psutil.Process().memory_info().peak_wset/1024**2,'test_performance_evaluated':False})
    try:
        progress('loading_training_validation_inputs');numeric=read_json(PROCESSED/'manifest.json')['edge_numeric_features'];frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');train=frame.iloc[ix['train_benign']];validation=frame.iloc[ix['validation']]
        assert size<=len(train);progress('fitting_normal_only_scaler');before=time.perf_counter();scaler=MinMaxScaler().fit(numeric_frame(train,numeric));scaler_seconds=time.perf_counter()-before
        rng=np.random.default_rng(42);chosen=rng.choice(len(train),size=size,replace=False);normal=scaler.transform(numeric_frame(train.iloc[chosen],numeric)).astype(np.float32)
        synthetic=np.column_stack([rng.permutation(normal[:,j]) for j in range(len(numeric))]);x=np.r_[normal,synthetic];y=np.r_[np.zeros(size,dtype=np.int8),np.ones(size,dtype=np.int8)];estimator=ExtraTreesClassifier(**PARAMS)
        np.save(dest/'normal_training_source_rows.npy',train.source_row.to_numpy()[chosen]);progress('fitting_auxiliary_classifier');before=time.perf_counter()
        with threadpool_limits(limits=4):estimator.fit(x,y)
        fit_seconds=time.perf_counter()-before;model=CopulaBundle(estimator,numeric,scaler);progress('scoring_validation');before=time.perf_counter();score=model.anomaly_score(validation);scoring_seconds=time.perf_counter()-before
        model.threshold,_=threshold_500(validation.Label,score);metrics=binary_metrics(validation.Label,score,model.threshold)
        model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(PLAN),'normal_sample_size':size,'score_semantics':'Actual-normal versus synthetic attribute-permutation auxiliary classifier; not calibrated attack probability','first_and_second_test_already_opened':True}
        progress('saving_and_verifying_model');path=dest/'model.joblib';joblib.dump(model,path,compress=3);np.testing.assert_array_equal(joblib.load(path).anomaly_score(validation.iloc[:64]),score[:64])
        prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':validation.source_row.to_numpy(),'truth':validation.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
        record.update(status='complete',threshold=model.threshold,metrics=metrics,train_seconds=fit_seconds,scaler_seconds=scaler_seconds,validation_scoring_seconds=scoring_seconds,elapsed_seconds=time.perf_counter()-started,
                      peak_memory_mb=psutil.Process().memory_info().peak_wset/1024**2,peak_memory_scope='Separate fresh worker, includes data preparation, fit and validation scoring',normal_training_total_available=len(train),auxiliary_training_examples=2*size,
                      model_path=str(path),model_sha256=sha256(path),prediction_path=str(prediction),prediction_sha256=sha256(prediction),finished_at=datetime.now(timezone.utc).isoformat())
        write_json(dest/'run.json',record);print(size,metrics['macro_f1'],metrics['pr_auc_average_precision'],fit_seconds,flush=True);return record
    except Exception as exc:
        record.update(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started);write_json(dest/'run.json',record);raise


def run():
    declare();started=time.monotonic();rows=[]
    for size in SIZES:
        if time.monotonic()-started>8*3600:break
        id=f'normal_copula_scale_{size}-42';dest=BENCHMARK/'copula_scale'/id;dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
        if old and old.get('status')=='complete' and old['plan_sha256']==sha256(PLAN):
            assert sha256(Path(old['model_path']))==old['model_sha256'] and sha256(Path(old['prediction_path']))==old['prediction_sha256'];rows.append(old);continue
        env=os.environ.copy();env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4');command=[str(ROOT/'.venv/Scripts/python.exe'),'-m','flowscope.nf_copula_scale','worker','--size',str(size)]
        with (dest/'log.txt').open('w',encoding='utf-8') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW);before=time.monotonic();failure=None
            while child.poll() is None:
                if time.monotonic()-before>2*3600 or time.monotonic()-started>8*3600:failure='Declared wall-time budget reached'
                try:
                    if psutil.Process(child.pid).memory_info().rss>22*1024**3:failure='Declared22GiB worker memory limit reached'
                except psutil.NoSuchProcess:break
                if failure:child.terminate();child.wait();break
                time.sleep(5)
        record=read_json(dest/'run.json',{})
        if failure or child.returncode:
            record.update(id=id,status='failed',error=failure or record.get('error','Worker failed; retained log.txt'),plan_sha256=sha256(PLAN),test_performance_evaluated=False,sota_claim_allowed=False);write_json(dest/'run.json',record);print('Scale worker failed',size,record['error'],flush=True)
        else:rows.append(record)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']),reverse=True)
    result={'status':'complete' if len(rows)==len(SIZES) else 'partial_or_failed','runs':rows,'selected_development_id':ranking[0]['id'] if ranking else None,'elapsed_seconds':time.monotonic()-started,'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_copula_scale_validation.json',result);write_json(RESEARCH/'nf_copula_scale_progress.json',{k:v for k,v in result.items() if k!='runs'});return result


if __name__=='__main__':
    from flowscope.nf_copula_scale import run,worker
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','worker']);parser.add_argument('--size',type=int,default=50000);args=parser.parse_args();run() if args.action=='run' else worker(args.size)

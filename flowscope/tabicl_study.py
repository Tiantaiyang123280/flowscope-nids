"""Bounded local-CPU TabICLv2 development, separate optional environment, no official test."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,os,sys,time,subprocess,traceback
import numpy as np,pandas as pd,psutil
from .paths import ROOT,RESEARCH,ARTIFACTS,DATA
from .io import read_json,write_json,sha256
from .data import load_development,CLASSES
from .metrics import evaluate

BENCH=ARTIFACTS/'benchmarks/unsw-tabicl-v2-development-v1'
PLAN=RESEARCH/'tabicl_development_plan.json'
CHECKPOINT=ARTIFACTS/'pretrained/tabicl/tabicl-classifier-v2-20260212.ckpt'
CONTEXTS=[4096,16384]


def declare():
    plan={'benchmark':'UNSW-NB15 official training internal development,42inputs/10classes','phase':'post_first_official_test_development','official_test_already_opened':True,
          'partition_seed':42,'training_seed':42,'context_sizes':CONTEXTS,'ensemble_members':2,'pilot_context_rows':512,'pilot_queries':64,
          'sampling':'Reserve one randomly chosen training example per class; sample remaining context without replacement with per-row probability proportional to inverse sqrt(training class frequency); shuffle context. No validation/test examples enter fitting.',
          'features':'Original42only; remove ID and labels, numeric nonfinite→NaN, categorical missing→<missing>; model encoders/normalizers fit context training rows only.',
          'predict':'Native training-only KV caches; fixed512query blocks padded with one real context training row; padding labels never supplied. Check query independence, permutation, save/load and class order before accepting a model.',
          'model':'tabicl2.2.0 / classifier-v2-20260212 synthetic pretrained checkpoint; CPUfloat32, AMPoff, FA3off,4threads,kv_cache=True,batch_size1,default other published inference settings.',
          'selection':'Only full35069-row fixed development Macro-F1 ranks two recipes. No main official test is scored. Any promotion requires separate strict-group and order validation plus predeclared seed confirmation.',
          'resource_budget':{'total_wall_hours':8,'trial_wall_hours':2,'memory_guard_gib':22,'cpu_threads':4},
          'checkpoint_sha256':sha256(CHECKPOINT),'source_manifest_sha256':sha256(RESEARCH/'tabicl_source_manifest.json'),
          'source_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ['tabicl_study.py','data.py','metrics.py','io.py','paths.py']},
          'development_split_sha256':sha256(DATA/'processed/unsw-nb15/development_split.npz'),
          'core_environment_lock_sha256':sha256(ROOT/'requirements.lock.txt'),'optional_environment_lock_sha256':sha256(ROOT/'envs/tabicl/requirements.lock.txt'),
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    if not PLAN.exists():write_json(PLAN,plan)
    elif any(read_json(PLAN).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('TabICL development plan changed')
    return read_json(PLAN)


def inputs(frame,manifest):
    out=frame[manifest['features']].copy()
    for c in out:
        if c in manifest['categorical']:out[c]=out[c].astype('string').fillna('<missing>').astype(str)
        else:out[c]=pd.to_numeric(out[c],errors='raise').replace([np.inf,-np.inf],np.nan).astype(float)
    return out


def context_indices(y,size,seed=42):
    rng=np.random.default_rng(seed);y=np.asarray(y,dtype=int);counts=np.bincount(y,minlength=10)
    anchors=np.asarray([rng.choice(np.flatnonzero(y==k)) for k in range(10)]);remaining=np.setdiff1d(np.arange(len(y)),anchors)
    p=1/np.sqrt(counts[y[remaining]]);p=p/p.sum();chosen=np.r_[anchors,rng.choice(remaining,size=size-10,replace=False,p=p)];rng.shuffle(chosen)
    assert len(np.unique(chosen))==size and len(np.unique(y[chosen]))==10
    return chosen


def predict_blocks(model,frame,padding,callback=None):
    output=[]
    for start in range(0,len(frame),512):
        part=frame.iloc[start:start+512];n=len(part)
        if n<512:part=pd.concat([part,padding.iloc[np.zeros(512-n,dtype=int)]],ignore_index=True)
        probabilities=np.asarray(model.predict_proba(part),dtype=np.float32)[:n]
        if probabilities.shape!=(n,10) or not np.isfinite(probabilities).all():raise ValueError('Nonfinite or misaligned TabICL probabilities')
        output.append(probabilities)
        if callback:callback(min(start+512,len(frame)))
    return np.concatenate(output)


def worker(size,pilot=False):
    import torch
    from tabicl import TabICLClassifier
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(4);torch.set_num_interop_threads(1);declare();started=time.perf_counter()
    id='pilot-512' if pilot else f'tabicl_v2_context{size}-42';dest=BENCH/'runs'/id;dest.mkdir(parents=True,exist_ok=True)
    train,val,manifest=load_development('validation');x=inputs(train,manifest);v=inputs(val,manifest);mapping={name:i for i,name in enumerate(CLASSES)}
    y=train.attack_cat.map(mapping).to_numpy(dtype=int);truth=val.attack_cat.map(mapping).to_numpy(dtype=int);chosen=context_indices(y,size);context=x.iloc[chosen].reset_index(drop=True);padding=context.iloc[:1]
    np.save(dest/'context_training_source_rows.npy',train.index.to_numpy()[chosen])
    model=TabICLClassifier(n_estimators=1 if pilot else 2,batch_size=1,kv_cache=True,model_path=str(CHECKPOINT),allow_auto_download=False,device='cpu',use_amp=False,use_fa3=False,offload_mode='cpu',random_state=42,n_jobs=4,verbose=False)
    base={'id':id,'status':'running','benchmark':'unsw-tabicl-v2-development-v1','evaluation':'development_engineering_pilot' if pilot else 'validation','model':'TabICLv2 CPU','seed':42,'context_rows':size,'fit_rows_available':len(train),
          'validation_rows':64 if pilot else len(val),'model_params':model.get_params(),'plan_sha256':sha256(PLAN),'pid':os.getpid(),'started_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(dest/'run.json',base)
    def progress(phase,rows=0):
        write_json(RESEARCH/'tabicl_progress.json',{'status':'running','id':id,'phase':phase,'context_rows':size,'rows_completed':rows,'rows_total':64 if pilot else len(val),'elapsed_seconds':time.perf_counter()-started,'peak_memory_mb':psutil.Process().memory_info().peak_wset/1024**2,'test_performance_evaluated':False})
    try:
        progress('fitting_training_context_cache')
        with threadpool_limits(limits=4):model.fit(context,y[chosen])
        assert np.array_equal(model.classes_,np.arange(10));fit_seconds=time.perf_counter()-started
        progress('engineering_inference_checks');small=v.iloc[:64];a=predict_blocks(model,small,padding);b=predict_blocks(model,v.iloc[:512],padding)[:64]
        difference=float(np.max(abs(a-b)));assert difference<1e-5 and np.array_equal(a.argmax(1),b.argmax(1)),('Query dependence',difference)
        perm=np.random.default_rng(42).permutation(64);permuted=predict_blocks(model,small.iloc[perm],padding)[np.argsort(perm)]
        assert np.max(abs(a-permuted))<1e-5 and np.array_equal(a.argmax(1),permuted.argmax(1))
        path=dest/'model.pkl';model.save(path,save_model_weights=False,save_training_data=True,save_kv_cache=True)
        restored=TabICLClassifier.load(path,device='cpu');reload=predict_blocks(restored,small,padding)
        assert np.max(abs(a-reload))<1e-6 and np.array_equal(a.argmax(1),reload.argmax(1))
        if pilot:
            base.update(status='complete',fit_seconds=fit_seconds,query_independence_max_difference=difference,save_load_max_difference=float(np.max(abs(a-reload))),peak_memory_mb=psutil.Process().memory_info().peak_wset/1024**2,elapsed_seconds=time.perf_counter()-started,model_path=str(path),model_sha256=sha256(path),finished_at=datetime.now(timezone.utc).isoformat())
            write_json(dest/'run.json',base);write_json(RESEARCH/'tabicl_engineering_validation.json',base);print('Pilot engineering passed',fit_seconds,'seconds',difference,flush=True);return base
        progress('scoring_full_development_validation')
        probability=predict_blocks(model,v,padding,lambda count:progress('scoring_full_development_validation',count));metrics=evaluate(truth,probability,CLASSES)
        prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':val.index.to_numpy(),'truth':truth,'prediction':probability.argmax(1),'confidence':probability.max(1),**{f'proba_{i}':probability[:,i] for i in range(10)}}).to_parquet(prediction,index=False)
        base.update(status='complete',metrics=metrics,fit_seconds=fit_seconds,elapsed_seconds=time.perf_counter()-started,peak_memory_mb=psutil.Process().memory_info().peak_wset/1024**2,model_path=str(path),model_sha256=sha256(path),prediction_path=str(prediction),prediction_sha256=sha256(prediction),checkpoint_path=str(CHECKPOINT),checkpoint_sha256=sha256(CHECKPOINT),query_independence_max_difference=difference,save_load_max_difference=float(np.max(abs(a-reload))),finished_at=datetime.now(timezone.utc).isoformat())
        write_json(dest/'run.json',base);print('TabICL validation',size,metrics['macro_f1'],flush=True);return base
    except Exception as exc:
        base.update(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started,finished_at=datetime.now(timezone.utc).isoformat());write_json(dest/'run.json',base);raise


def run():
    declare();started=time.monotonic();python=ROOT/'envs/tabicl/Scripts/python.exe';completed=[]
    for size,pilot in [(512,True)]+[(n,False) for n in CONTEXTS]:
        if time.monotonic()-started>8*3600:break
        id='pilot-512' if pilot else f'tabicl_v2_context{size}-42';dest=BENCH/'runs'/id;dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
        if old and old.get('status')=='complete' and old['plan_sha256']==sha256(PLAN):
            for k,h in [('model_path','model_sha256'),('prediction_path','prediction_sha256')]:
                if k in old:assert sha256(Path(old[k]))==old[h]
            if not pilot:completed.append(old)
            continue
        env=os.environ.copy();env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HOME=str(ROOT/'cache/tabicl/huggingface'),HF_HUB_OFFLINE='1')
        command=[str(python),'-m','flowscope.tabicl_study','worker','--context',str(size)]+(['--pilot'] if pilot else [])
        with (dest/'log.txt').open('w',encoding='utf-8') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW);before=time.monotonic();budget_failure=None
            while child.poll() is None:
                process=psutil.Process(child.pid)
                if time.monotonic()-before>2*3600 or time.monotonic()-started>8*3600:budget_failure='Declared wall-time budget reached'
                if process.memory_info().rss>22*1024**3:budget_failure='Declared22GiB worker memory limit reached'
                if budget_failure:child.terminate();child.wait();break
                time.sleep(5)
        record=read_json(dest/'run.json',{})
        if budget_failure or child.returncode:
            record.update(id=id,status='failed',error=budget_failure or record.get('error','Worker exited; retained log.txt'),plan_sha256=sha256(PLAN),test_performance_evaluated=False,sota_claim_allowed=False);write_json(dest/'run.json',record)
            print('TabICL failed',id,record['error'],flush=True)
            if pilot:break
        elif not pilot:completed.append(record)
    result={'status':'complete' if len(completed)==len(CONTEXTS) else 'partial_or_failed','runs':completed,'elapsed_seconds':time.monotonic()-started,'plan_sha256':sha256(PLAN),'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'tabicl_development_validation.json',result);write_json(RESEARCH/'tabicl_progress.json',{k:v for k,v in result.items() if k!='runs'});return result


if __name__=='__main__':
    from flowscope.tabicl_study import run,worker
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','worker']);parser.add_argument('--context',type=int,default=512);parser.add_argument('--pilot',action='store_true');args=parser.parse_args();run() if args.action=='run' else worker(args.context,args.pilot)

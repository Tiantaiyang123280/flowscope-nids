"""Pinned TabR model with a declared CPU/memory budget and training-only retrieval."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import random,time,uuid,traceback
import joblib,numpy as np,pandas as pd,psutil,torch,faiss
from .vendor.tabr import Model
from .neural import fit_preprocessor,transform
from .data import CLASSES,load_development
from .metrics import evaluate
from .io import read_json,write_json,sha256
from .paths import ARTIFACTS,RESEARCH


def now():return datetime.now(timezone.utc).isoformat()


@dataclass
class TabRBundle:
    configuration:dict
    state:dict
    preprocessor:dict
    raw_features:list
    candidate_num:np.ndarray
    candidate_cat:np.ndarray
    candidate_y:np.ndarray
    candidate_source_ids:np.ndarray
    context_size:int=32
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=False
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if not k.startswith('_cached')}

    def predict_proba(self,frame):
        torch.set_num_threads(4);faiss.omp_set_num_threads(4)
        if not hasattr(self,'_cached_model'):
            self._cached_model=Model(**self.configuration)
            self._cached_model.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in self.state.items()})
            self._cached_model.eval()
            self._cached_candidates={'num':torch.from_numpy(self.candidate_num),'cat':torch.from_numpy(self.candidate_cat)}
            self._cached_y=torch.from_numpy(self.candidate_y)
        xn,xc=transform(frame,self.raw_features,False,self.preprocessor);parts=[]
        with torch.inference_mode():
            for start in range(0,len(frame),512):
                logits=self._cached_model(x_={'num':torch.from_numpy(xn[start:start+512]),'cat':torch.from_numpy(xc[start:start+512])},y=None,
                       candidate_x_=self._cached_candidates,candidate_y=self._cached_y,context_size=self.context_size,is_train=False)
                parts.append(logits.softmax(-1).numpy())
        return np.concatenate(parts).astype(float)


def excluded_candidate_positions(pool_positions,batch_positions):
    return ~np.isin(pool_positions,batch_positions,assume_unique=True)


def train_recipe(plan,file,power):
    fit,val,schema=load_development();seed=42
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4);faiss.omp_set_num_threads(4)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    id='tabr-42-'+uuid.uuid4().hex[:7];dest=ARTIFACTS/'runs'/id;dest.mkdir(parents=True,exist_ok=True)
    r={'id':id,'model':'tabr','seed':seed,'engineered':False,'weight_power':power,'evaluation':'validation','status':'running','started_at':now(),
       'pid':__import__('os').getpid(),'sota_status':'not_verified','params':plan['training'],'feature_count':42,'raw_feature_count':42,
       'protocol':'UNSW-NB15 official training partition / fixed random development split v1',
       'plan_sha256':sha256(file),'source_manifest_sha256':sha256(RESEARCH/'tabr_source_manifest.json'),'history':[],
       'reproduction':'python -m flowscope.retrieval'}
    write_json(dest/'run.json',r);start=time.perf_counter();process=psutil.Process()
    try:
        prep=fit_preprocessor(fit,schema['features']);xn,xc=transform(fit,schema['features'],False,prep)
        x={'num':torch.from_numpy(xn),'cat':torch.from_numpy(xc)}
        y=fit.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64);target=torch.from_numpy(y)
        rng=np.random.default_rng(42);pool=np.sort(np.concatenate([rng.choice(np.flatnonzero(y==c),min(plan['memory_rows_per_class'],int((y==c).sum())),replace=False) for c in range(len(CLASSES))]))
        pool_ids=fit.id.to_numpy()[pool]
        if np.intersect1d(pool_ids,val.id.to_numpy()).size:raise ValueError('Retrieval pool crosses development boundary')
        configuration={**plan['model'],'n_num_features':xn.shape[1],'n_bin_features':0,'cat_cardinalities':[len(prep['vocabulary'][c])+1 for c in prep['categorical']],'n_classes':10}
        model=Model(**configuration);optimizer=torch.optim.AdamW(model.parameters(),lr=plan['training']['learning_rate'],weight_decay=plan['training']['weight_decay'])
        counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts))**power;loss_weight=torch.tensor(weights,dtype=torch.float32)
        best=-1.;best_epoch=0;state=None;fit_start=time.perf_counter();exhausted=False
        for epoch in range(1,plan['training']['epochs']+1):
            model.train();permutation=torch.randperm(len(fit));loss_sum=0.;batches=0
            for positions in permutation.split(plan['training']['batch_size']):
                if time.perf_counter()-fit_start>plan['training']['recipe_timeout_seconds']:exhausted=True;break
                keep=excluded_candidate_positions(pool,positions.numpy());candidate=pool[keep]
                optimizer.zero_grad(set_to_none=True)
                logits=model(x_={k:v[positions] for k,v in x.items()},y=target[positions],candidate_x_={k:v[candidate] for k,v in x.items()},candidate_y=target[candidate],context_size=plan['context_size'],is_train=True)
                loss=torch.nn.functional.cross_entropy(logits,target[positions],weight=loss_weight);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                loss_sum+=float(loss.detach());batches+=1
                if batches%20==0:write_json(RESEARCH/'tabr_progress.json',{'status':'training','run_id':id,'weight_power':power,'epoch':epoch,'batches':batches,'total_batches':int(np.ceil(len(fit)/plan['training']['batch_size'])),'elapsed_seconds':time.perf_counter()-fit_start,'official_test_used':False})
            if exhausted:break
            current={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
            bundle=TabRBundle(configuration,current,prep,schema['features'],xn[pool].copy(),xc[pool].copy(),y[pool].copy(),pool_ids.copy(),plan['context_size'])
            probability=bundle.predict_proba(val);truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();score=evaluate(truth,probability,CLASSES)['macro_f1']
            if score>best+.0001:
                best=score;best_epoch=epoch;state=current;joblib.dump(state,dest/'best_state.joblib',compress=3)
            row={'epoch':epoch,'training_mean_batch_loss':loss_sum/max(1,batches),'development_macro_f1':score,'elapsed_fit_and_validation_seconds':time.perf_counter()-fit_start}
            r['history'].append(row);write_json(dest/'run.json',r);print({'run':id,**row},flush=True)
            del bundle
            if epoch-best_epoch>=plan['training']['patience']:break
        if state is None:raise RuntimeError('No full development epoch completed within the TabR recipe budget')
        seconds=time.perf_counter()-fit_start
        bundle=TabRBundle(configuration,state,prep,schema['features'],xn[pool].copy(),xc[pool].copy(),y[pool].copy(),pool_ids.copy(),plan['context_size'],metadata={'run_id':id,'evaluation':'validation','training_memory_only':True,'source_commit':plan['source_commit']})
        t=time.perf_counter();probability=bundle.predict_proba(val);inference=time.perf_counter()-t;truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        metrics=evaluate(truth,probability,CLASSES);model_file=ARTIFACTS/'models'/(id+'.joblib');joblib.dump(bundle,model_file,compress=3)
        reloaded=joblib.load(model_file).predict_proba(val.head(64));np.testing.assert_allclose(reloaded,probability[:64],rtol=2e-5,atol=1e-7)
        predicted=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':probability.argmax(1),'confidence':probability.max(1)})
        for i,c in enumerate(CLASSES):predicted['p_'+c]=probability[:,i]
        prediction_file=ARTIFACTS/'predictions'/(id+'.parquet');predicted.to_parquet(prediction_file,index=False)
        memory=process.memory_info();r.update(status='complete',finished_at=now(),metrics=metrics,importance=[],train_rows=len(fit),evaluation_rows=len(val),
            train_seconds=seconds,train_seconds_scope='Training loop including development validation; preprocessing recorded only in total elapsed',inference_seconds=inference,rows_per_second=len(val)/inference,
            elapsed_seconds=time.perf_counter()-start,best_iteration=best_epoch,completed_epochs=len(r['history']),budget_exhausted=exhausted,
            model_path=str(model_file),prediction_path=str(prediction_file),model_sha256=sha256(model_file),prediction_sha256=sha256(prediction_file),model_bytes=model_file.stat().st_size,
            retrieval_memory_rows=len(pool),retrieval_pool_source_ids_sha256=__import__('hashlib').sha256(pool_ids.tobytes()).hexdigest(),retrieval_validation_id_overlap=0,
            peak_rss_mb=getattr(memory,'peak_wset',memory.rss)/1024**2,peak_rss_scope='Lifetime CPU process peak including earlier recipes and all validation',
            environment={'torch':torch.__version__,'faiss':faiss.__version__,'device':'cpu','threads':4})
        write_json(dest/'run.json',r);return r
    except Exception as exc:
        r.update(status='failed',finished_at=now(),error=str(exc),traceback=traceback.format_exc());write_json(dest/'run.json',r)
        write_json(RESEARCH/'tabr_progress.json',{'status':'failed','run_id':id,'error':str(exc),'official_test_used':False});raise


def develop():
    plan={'source_commit':'17baa9082506f8e7a0f8d11bb1e08212926a1507','source_manifest_sha256':sha256(RESEARCH/'tabr_source_manifest.json'),
          'model':{'num_embeddings':None,'d_main':96,'d_multiplier':2.,'encoder_n_blocks':0,'predictor_n_blocks':1,'mixer_normalization':False,'context_dropout':.1,'dropout0':.1,'dropout1':0.,'normalization':'LayerNorm','activation':'ReLU','memory_efficient':True,'candidate_encoding_batch_size':2048},
          'training':{'epochs':30,'patience':6,'batch_size':512,'learning_rate':.001,'weight_decay':.0001,'recipe_timeout_seconds':1800},
          'class_weight_powers':[0,.5],'context_size':32,'memory_rows_per_class':2048,'seed':42,
          'preprocessing':'Training-only median/normal quantile and categorical vocabulary, reserved unknown index0; raw42 fields only',
          'self_exclusion':'Remove every training-batch source position from the fixed candidate pool; original forward appends the batch and removes each exact self match',
          'permissions':'Only development-training features and labels enter retrieval memory; no validation/test labels and no validation records in memory',
          'scope':'CPU-budget TabR challenge, not original tuned paper configuration; subsequent group/order confirmation required before a new official freeze',
          'code_sha256':{name:sha256(Path(__file__).parent/name) for name in ['retrieval.py','vendor/tabr.py','neural.py','data.py']},
          'official_test_used_for_this_campaign':False,'first_official_cohort_already_opened':True,'declared_at':now()}
    file=RESEARCH/'tabr_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('TabR challenge plan changed')
    rows=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')];results=[]
    for power in plan['class_weight_powers']:
        old=next((r for r in rows if r.get('model')=='tabr' and r.get('plan_sha256')==sha256(file) and r.get('weight_power')==power and r.get('status')=='complete'),None)
        results.append(old or train_recipe(plan,file,power))
    result={'run_ids':[r['id'] for r in results],'best_development_run_id':max(results,key=lambda r:r['metrics']['macro_f1'])['id'],'plan_sha256':sha256(file),'official_test_evaluated_for_this_campaign':False}
    write_json(RESEARCH/'tabr_development.json',result);write_json(RESEARCH/'tabr_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':
    from flowscope.retrieval import develop
    print(develop())

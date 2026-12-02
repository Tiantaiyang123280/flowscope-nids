"""Pinned official TabM with training-only preprocessing and a CPU budget."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
import random
import time
import uuid
import traceback
import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import f1_score
from .data import CLASSES,CATEGORICAL
from .modeling import features
from .paths import ARTIFACTS,RESEARCH,ensure_dirs
from .io import write_json,sha256
from .metrics import evaluate
from .vendor.tabm import TabM

COMMIT='28e47ae301c92ec37787dde1ce923a0793f405b4'
DEFAULTS={'arch_type':'tabm-mini','n_blocks':2,'d_block':128,'dropout':.1,'k':8,
          'epochs':40,'patience':8,'batch_size':256,'eval_batch_size':1024,
          'learning_rate':.002,'weight_decay':.0003,'development_timeout_seconds':1800,'torch_threads':4}
def now():return datetime.now(timezone.utc).isoformat()

def fit_preprocessor(frame,raw,engineered=False):
    built=features(frame,raw,engineered);numeric=[c for c in built if c not in CATEGORICAL]
    median=built[numeric].median().fillna(0)
    x=built[numeric].fillna(median).to_numpy(dtype=np.float32)
    constant=np.ptp(x,axis=0)==0
    quantile=QuantileTransformer(n_quantiles=min(1000,len(x)),output_distribution='normal',subsample=10**9,random_state=42)
    quantile.fit(x)
    vocabulary={c:{value:i+1 for i,value in enumerate(sorted(v for v in built[c].unique() if v!='__MISSING__'))} for c in CATEGORICAL}
    return {'numeric':numeric,'categorical':CATEGORICAL.copy(),'median':median,'quantile':quantile,'constant':constant,'vocabulary':vocabulary}

def transform(frame,raw,engineered,preprocessor):
    built=features(frame,raw,engineered);numeric=preprocessor['numeric']
    x=preprocessor['quantile'].transform(built[numeric].fillna(preprocessor['median']).to_numpy(dtype=np.float32)).astype(np.float32)
    x[:,preprocessor['constant']]=0
    categorical=np.column_stack([built[c].map(preprocessor['vocabulary'][c]).fillna(0).to_numpy(dtype=np.int64) for c in preprocessor['categorical']])
    if not np.isfinite(x).all():raise ValueError('Neural inputs contain nonfinite values')
    return x,categorical

@dataclass
class TabMBundle:
    estimator:object
    preprocessor:dict
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=False
    metadata:dict=field(default_factory=dict)

    def predict_proba(self,frame):
        torch.set_num_threads(int(self.metadata.get('torch_threads',4)))
        x,categorical=transform(frame,self.raw_features,self.engineered,self.preprocessor)
        return predict_arrays(self.estimator,torch.from_numpy(x),torch.from_numpy(categorical),1024)

def predict_arrays(model,x,category,batch_size):
    model.eval();parts=[]
    with torch.inference_mode():
        for start in range(0,len(x),batch_size):parts.append(model(x[start:start+batch_size],category[start:start+batch_size]).softmax(-1).mean(1).cpu().numpy())
    return np.concatenate(parts,axis=0).astype(float)

def train_tabm(seed=42,engineered=False,params=None,run_id=None,evaluation='validation',frozen=None,selected=None,weight_power=0):
    from .experiments import evaluation_data
    ensure_dirs()
    if selected:raise ValueError('The initial TabM recipe uses all raw fields; subset selection is not enabled')
    parameters={**DEFAULTS,**(params or {})}
    unknown=set(parameters)-set(DEFAULTS)
    if unknown:raise ValueError('Unknown TabM parameters: '+','.join(unknown))
    torch.set_num_threads(int(parameters['torch_threads']))
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    run_id=run_id or f'tabm-{seed}-{uuid.uuid4().hex[:7]}'
    dest=ARTIFACTS/'runs'/run_id;dest.mkdir(parents=True,exist_ok=True)
    r={'id':run_id,'model':'tabm','seed':seed,'engineered':engineered,'evaluation':evaluation,'status':'running','started_at':now(),
       'sota_status':'not_verified','params':parameters,'selected_features':None,'weight_power':weight_power,'pid':__import__('os').getpid(),
       'protocol':'UNSW-NB15 official partitions / '+('frozen official 10-class test v1' if evaluation=='official_test' else evaluation),
       'method_source':{'repository':'https://github.com/yandex-research/tabm','commit':COMMIT,'recipe':'CPU budget adaptation; not claimed as the authors best configuration'},'history':[]}
    write_json(dest/'run.json',r);start_total=time.perf_counter();process=psutil.Process()
    try:
        fit,val,schema,freeze_sha=evaluation_data('tabm',seed,engineered,params or {},run_id,evaluation,frozen,None,weight_power)
        if freeze_sha:r['freeze_sha256']=freeze_sha
        prep=fit_preprocessor(fit,schema['features'],engineered)
        xn,xc=transform(fit,schema['features'],engineered,prep)
        x=torch.from_numpy(xn);category=torch.from_numpy(xc)
        target=torch.from_numpy(fit.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64))
        cardinalities=[len(prep['vocabulary'][c])+1 for c in CATEGORICAL]
        model=TabM.make(n_num_features=x.shape[1],cat_cardinalities=cardinalities,d_out=len(CLASSES),num_embeddings=None,
                       arch_type=parameters['arch_type'],n_blocks=parameters['n_blocks'],d_block=parameters['d_block'],
                       dropout=parameters['dropout'],k=parameters['k'],activation='ReLU',start_scaling_init='random-signs').cpu()
        optimizer=torch.optim.AdamW(model.parameters(),lr=parameters['learning_rate'],weight_decay=parameters['weight_decay'])
        counts=np.bincount(target.numpy(),minlength=len(CLASSES));weight=(len(target)/(len(CLASSES)*np.maximum(counts,1)))**weight_power;weight/=weight[target.numpy()].mean()
        loss_weight=torch.tensor(weight,dtype=torch.float32)
        if evaluation!='official_test':
            vn,vc=transform(val,schema['features'],engineered,prep);vx=torch.from_numpy(vn);vcat=torch.from_numpy(vc)
            yval=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
        best=-1.;best_epoch=0;best_state=None;budget_exhausted=False;fit_start=time.perf_counter();completed_epochs=0
        for epoch in range(1,int(parameters['epochs'])+1):
            model.train();permutation=torch.randperm(len(target));loss_sum=0.;batches=0
            for indices in permutation.split(int(parameters['batch_size'])):
                if evaluation!='official_test' and time.perf_counter()-fit_start>parameters['development_timeout_seconds']:
                    budget_exhausted=True;break
                optimizer.zero_grad(set_to_none=True)
                logits=model(x[indices],category[indices])
                loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),target[indices].repeat_interleave(parameters['k']),weight=loss_weight)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();loss_sum+=float(loss.detach());batches+=1
            if budget_exhausted:break
            completed_epochs=epoch
            row={'epoch':epoch,'mean_batch_train_loss':loss_sum/max(1,batches),'elapsed_fit_seconds':time.perf_counter()-fit_start}
            if evaluation!='official_test':
                probability=predict_arrays(model,vx,vcat,parameters['eval_batch_size'])
                score=f1_score(yval,probability.argmax(axis=1),labels=np.arange(len(CLASSES)),average='macro',zero_division=0)
                row['development_macro_f1']=float(score)
                if score>best+.0001:
                    best=float(score);best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            r['history'].append(row);write_json(dest/'run.json',r)
            write_json(RESEARCH/'tabm_progress.json',{'status':'training','run_id':run_id,'seed':seed,'weight_power':weight_power,**row})
            print({'run':run_id,**row},flush=True)
            if evaluation!='official_test' and epoch-best_epoch>=parameters['patience']:break
        seconds=time.perf_counter()-fit_start
        if evaluation!='official_test':
            if best_state is None:raise ValueError('No complete TabM development epoch finished within the budget')
            model.load_state_dict(best_state)
        else:best_epoch=completed_epochs
        model.eval();bundle=TabMBundle(model,prep,schema['features'],engineered=engineered,metadata={'run_id':run_id,'evaluation':evaluation,'created_at':now(),'source_commit':COMMIT})
        inference_start=time.perf_counter();probability=bundle.predict_proba(val);inference=time.perf_counter()-inference_start
        truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
        metrics=evaluate(truth,probability,CLASSES)
        predicted=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':probability.argmax(axis=1),'confidence':probability.max(axis=1)})
        for i,c in enumerate(CLASSES):predicted['p_'+c]=probability[:,i]
        pred=ARTIFACTS/'predictions'/(run_id+'.parquet');predicted.to_parquet(pred,index=False)
        model_file=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_file,compress=3)
        # Serialization must preserve inference on the same real evaluation rows.
        check=joblib.load(model_file).predict_proba(val.head(64));np.testing.assert_allclose(check,probability[:64],rtol=1e-5,atol=1e-7)
        np.savez_compressed(dest/'rng_state.npz',torch_cpu=torch.get_rng_state().numpy(),numpy_state=np.random.get_state()[1])
        memory=process.memory_info()
        r.update(status='complete',finished_at=now(),train_rows=len(fit),evaluation_rows=len(val),feature_count=len(prep['numeric'])+len(CATEGORICAL),
                 metrics=metrics,importance=[],train_seconds=seconds,inference_seconds=inference,rows_per_second=len(val)/max(inference,1e-9),
                 elapsed_seconds=time.perf_counter()-start_total,model_path=str(model_file),prediction_path=str(pred),model_bytes=model_file.stat().st_size,
                 model_sha256=sha256(model_file),best_iteration=best_epoch,completed_epochs=completed_epochs,budget_exhausted=budget_exhausted,
                 peak_rss_mb=(getattr(memory,'peak_wset',memory.rss))/1024**2,peak_rss_scope='Process peak includes the PyTorch runtime and all candidate fits in this process',
                 categorical_cardinalities=cardinalities,numeric_preprocessing='Training median then training-fitted normal QuantileTransformer; constant training columns mapped to zero',
                 environment={'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','torch_threads':torch.get_num_threads()},
                 reproduction=f'python -m flowscope.experiments reproduce --source-run {run_id}')
        write_json(dest/'run.json',r);write_json(RESEARCH/'tabm_progress.json',{'status':'complete','run_id':run_id,'macro_f1':metrics['macro_f1']})
        return r
    except Exception as exc:
        r.update(status='failed',finished_at=now(),error=str(exc),traceback=traceback.format_exc());write_json(dest/'run.json',r);raise

"""Fixed rare-class latent resampling challenge using existing source models only."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import os,time
import joblib,numpy as np,pandas as pd,torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from .data import CLASSES
from .meta_resampling import read_source_bank,resample_training
from .paths import ROOT,RESEARCH,ARTIFACTS,resolve_record_path
from .io import read_json,write_json,sha256
from .metrics import evaluate

PLAN=RESEARCH/'meta_resampling_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-meta-resampling-focus-v1'
ROLES=['validation','order_validation'];METHODS=['none','random','borderline'];MIXES=[.1,.25,.5,1.]
WEAK=['Analysis','Backdoor','DoS','Fuzzers']
PARAMS={'hidden':[128,64],'dropout':.1,'learning_rate':.001,'weight_decay':.0001,'batch_size':512,
        'maximum_epochs':60,'patience':8,'improvement':.0001,'fit_timeout_seconds':300,'weight_power':.5}


def now():return datetime.now(timezone.utc).isoformat()


def progress(status,**kw):
    write_json(RESEARCH/'meta_resampling_focus_progress.json',{'status':status,'new_official_test_evaluations':0,**kw})
    print(status,kw,flush=True)


def network():return nn.Sequential(nn.Linear(30,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))


def predict(net,x):
    net.eval();parts=[]
    x=np.ascontiguousarray(x,dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(x),512):
            batch=x[start:start+512];n=len(batch)
            if n<512:batch=np.concatenate([batch,np.repeat(batch[-1:],512-n,axis=0)])
            parts.append(net(torch.from_numpy(batch)).softmax(-1).numpy()[:n])
    return np.concatenate(parts).astype(float)


def fit_network(x,y,epochs,validation=None):
    torch.manual_seed(42);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    net=network();optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    counts=np.bincount(y,minlength=10);assert (counts>0).all()
    weights=torch.tensor((len(y)/(10*counts))**.5,dtype=torch.float32)
    inputs=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32));target=torch.from_numpy(np.asarray(y,dtype=np.int64))
    started=time.perf_counter();history=[];best=-1.;best_epoch=0
    for epoch in range(1,epochs+1):
        net.train();losses=[]
        for batch in torch.randperm(len(y)).split(512):
            if time.perf_counter()-started>300:raise TimeoutError('Declared300second neural fit limit reached; keep failed record.')
            optimizer.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(net(inputs[batch]),target[batch],weight=weights)
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        row={'epoch':epoch,'training_mean_batch_loss':float(np.mean(losses))}
        if validation is not None:
            vx,vy=validation;value=float(f1_score(vy,predict(net,vx).argmax(axis=1),labels=range(10),average='macro',zero_division=0))
            row['internal_training_holdout_macro_f1']=value
            if value>best+.0001:best,best_epoch=value,epoch
        history.append(row)
        if validation is not None and epoch-best_epoch>=8:break
    state={k:v.detach().numpy().copy() for k,v in net.state_dict().items()}
    return state,history,best_epoch if validation is not None else epochs,time.perf_counter()-started


@dataclass
class ResampledMetaBundle:
    state:dict
    standardizer:object
    source_paths:list
    source_sha256:list
    raw_features:list
    reference_path:str
    reference_sha256:str
    neural_weight:float
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if not k.startswith('_cached')}

    def predict_proba(self,frame):
        torch.set_num_threads(4)
        if not hasattr(self,'_cached_network'):
            self._cached_network=network();self._cached_network.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in self.state.items()})
            for path,digest in zip(self.source_paths,self.source_sha256):assert sha256(resolve_record_path(path))==digest
            self._cached_sources=[joblib.load(resolve_record_path(p)) for p in self.source_paths]
            assert sha256(resolve_record_path(self.reference_path))==self.reference_sha256
            self._cached_reference=joblib.load(resolve_record_path(self.reference_path))
        probabilities=np.stack([m.predict_proba(frame) for m in self._cached_sources],axis=1)
        x=np.log(np.clip(probabilities,1e-8,1)).reshape(len(frame),30).astype(np.float32)
        neural=predict(self._cached_network,self.standardizer.transform(np.ascontiguousarray(x)))
        if self.neural_weight==1:return neural
        return (1-self.neural_weight)*self._cached_reference.predict_proba(frame)+self.neural_weight*neural


def fit(role,method,x,y,ids):
    folder=STUDY/role/method;folder.mkdir(parents=True,exist_ok=True)
    old=read_json(folder/'fit.json',{})
    if old:
        assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN) and sha256(old['fit_path'])==old['fit_sha256'];return old
    marker=folder/'fit_status.json'
    if marker.exists():raise RuntimeError('Existing unfinished/failed neural fit must not restart silently.')
    write_json(marker,{'status':'running','pid':os.getpid(),'started_at':now(),'plan_sha256':sha256(PLAN)})
    try:
        inner,hold=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
        np.savez_compressed(folder/'internal_split.npz',source_id=ids,fit=inner,holdout=hold)
        scaler=StandardScaler().fit(x[inner]);a,b,inner_sampling=resample_training(scaler.transform(x[inner]),y[inner],method)
        progress('training_meta_internal',outer=role,sampler=method,original_rows=len(inner),resampled_rows=len(b))
        _,inner_history,selected_epochs,inner_seconds=fit_network(a,b,60,(scaler.transform(x[hold]),y[hold]))
        scaler=StandardScaler().fit(x);a,b,full_sampling=resample_training(scaler.transform(x),y,method)
        np.savez_compressed(folder/'resampled_training.npz',features=a,truth=b)
        progress('training_meta_full',outer=role,sampler=method,epochs=selected_epochs,resampled_rows=len(b))
        state,history,_,seconds=fit_network(a,b,selected_epochs)
        path=folder/'fit.joblib';joblib.dump({'state':state,'standardizer':scaler},path,compress=3)
        record={'status':'complete','outer':role,'sampler':method,'selected_epochs':selected_epochs,'internal_history':inner_history,
                'full_history':history,'internal_fit_seconds':inner_seconds,'full_fit_seconds':seconds,
                'inner_sampling':inner_sampling,'full_sampling':full_sampling,'fit_path':str(path),'fit_sha256':sha256(path),
                'internal_split_sha256':sha256(folder/'internal_split.npz'),'resampled_training_sha256':sha256(folder/'resampled_training.npz'),
                'plan_sha256':sha256(PLAN),'new_source_model_fits':0,'new_official_test_evaluations':0,'finished_at':now()}
        write_json(folder/'fit.json',record);write_json(marker,{'status':'complete','finished_at':now()});return record
    except Exception as exc:
        write_json(marker,{'status':'failed','error':str(exc),'finished_at':now()});raise


def run():
    assert read_json(RESEARCH/'resampling_optional_environment_validation.json')['passed']
    assert read_json(RESEARCH/'meta_resampling_source_banks_validation.json')['passed']
    plan={'study':'unsw-meta-resampling-focus-v1','outer_roles':ROLES,'samplers':METHODS,'neural_weights':MIXES,'parameters':PARAMS,
          'maximum_neural_fits':12,'development_recipes':24,'new_source_model_fits':0,'boosting_trials_added':0,
          'inputs':'Only30logprobability features from the previously audited3foldsourcebanks; nonewsourcefit.',
          'resampling':'Target Analysis/Backdoor up to4x,DoS/Fuzzers2x, capped at half the largest original class; training only. None vs exactRandomOverSampler vs BorderlineSMOTE(k5,m10,borderline1),seed42.',
          'preprocessing':'20%stratifiedinternalholdout before scaling/resampling; scaler and sampler fit only internalfit. Select epoch by internalMacro-F1; refit scaler/sampler on full outertraining and train fresh NN for frozen epoch count.',
          'internal_dependence':'Source probabilities are previously fixed outer-training OOF features; inner stopping is not a new unbiased performance estimate. Outer validation never drives fitting or stopping.',
          'reference':'Same-track original nonlinear_stack_focus-v1-{role}-raw_scores-m1.0-42; fixed before new outcomes.',
          'screening':'Same sampler and weight must beat its no-resampling matched control byMacro-F1>=.001 andweakmeanF1>=.01 on BOTH roles; additionally random>=.701122110236969 andorder>=.5688788218057896. Then register grouped/seed confirmation separately.',
          'source_sha256':sha256(Path(__file__)),'helper_sha256':sha256(Path(__file__).with_name('meta_resampling.py')),
          'source_bank_validation_sha256':sha256(RESEARCH/'meta_resampling_source_banks_validation.json'),
          'optional_environment_validation_sha256':sha256(RESEARCH/'resampling_optional_environment_validation.json'),
          'resource_budget':'4CPUthreads,22GiBprocess-tree,300s perneuralfit,2hourcampaign; no paidresources.',
          'method_source':'https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.BorderlineSMOTE.html',
          'new_official_test_evaluations':0,'sota_claim_allowed':False,'declared_at':now()}
    if PLAN.exists():assert all(read_json(PLAN).get(k)==v for k,v in plan.items() if k!='declared_at')
    else:write_json(PLAN,plan)
    records=[]
    for role in ROLES:
        train,val,schema,y,truth,x,vx,identity=read_source_bank(role)
        reference=read_json(ARTIFACTS/'runs'/f'nonlinear_stack_focus-v1-{role}-raw_scores-m1.0-42'/'run.json')
        assert sha256(reference['model_path'])==reference['model_sha256'] and sha256(reference['prediction_path'])==reference['prediction_sha256']
        saved=pd.read_parquet(reference['prediction_path']);np.testing.assert_array_equal(saved.source_id,val.id);base=saved[['p_'+c for c in CLASSES]].to_numpy()
        for method in METHODS:
            training=fit(role,method,x,y,train.id.to_numpy());fitted=joblib.load(training['fit_path']);net=network()
            net.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in fitted['state'].items()})
            neural=predict(net,fitted['standardizer'].transform(np.ascontiguousarray(vx)))
            for weight in MIXES:
                identity_run=f'meta_resampling_focus-v1-{role}-{method}-w{weight}-42';path=ARTIFACTS/'runs'/identity_run/'run.json';path.parent.mkdir(parents=True,exist_ok=True)
                old=read_json(path,{})
                if old:
                    assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN) and sha256(old['model_path'])==old['model_sha256'] and sha256(old['prediction_path'])==old['prediction_sha256'];records.append(old);continue
                bundle=ResampledMetaBundle(fitted['state'],fitted['standardizer'],identity['source_paths'],identity['source_model_sha256'],schema['features'],reference['model_path'],reference['model_sha256'],weight,
                                            metadata={'study':plan['study'],'outer':role,'sampler':method,'plan_sha256':sha256(PLAN)})
                output=(1-weight)*base+weight*neural;model_path=ARTIFACTS/'models'/(identity_run+'.joblib');joblib.dump(bundle,model_path,compress=3)
                actual=joblib.load(model_path).predict_proba(val);np.testing.assert_allclose(actual,output,rtol=1e-6,atol=2e-7);np.testing.assert_array_equal(actual.argmax(1),output.argmax(1))
                p=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':output.argmax(1),'confidence':output.max(1)})
                for j,c in enumerate(CLASSES):p['p_'+c]=output[:,j]
                prediction=ARTIFACTS/'predictions'/(identity_run+'.parquet');p.to_parquet(prediction,index=False)
                record={'id':identity_run,'study':plan['study'],'model':'resampled_neural_meta','status':'complete','evaluation':role,'seed':42,
                        'sampler':method,'neural_weight':weight,'metrics':evaluate(truth,output,CLASSES),'raw_feature_count':42,'feature_count':30,
                        'train_rows':len(train),'evaluation_rows':len(val),'model_path':str(model_path),'model_sha256':sha256(model_path),
                        'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'training_source':training['fit_path'],
                        'plan_sha256':sha256(PLAN),'new_source_model_fits':0,'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','finished_at':now()}
                write_json(path,record);records.append(record);print(identity_run,record['metrics']['macro_f1'],flush=True)
    weak=lambda r:float(np.mean([x['f1'] for x in r['metrics']['per_class'] if x['class'] in WEAK]))
    eligible=[]
    for method in METHODS[1:]:
        for weight in MIXES:
            candidate={r['evaluation']:r for r in records if r['sampler']==method and r['neural_weight']==weight}
            control={r['evaluation']:r for r in records if r['sampler']=='none' and r['neural_weight']==weight}
            if all(candidate[t]['metrics']['macro_f1']>=control[t]['metrics']['macro_f1']+.001 and weak(candidate[t])>=weak(control[t])+.01 for t in ROLES) and candidate['validation']['metrics']['macro_f1']>=.701122110236969 and candidate['order_validation']['metrics']['macro_f1']>=.5688788218057896:
                eligible.append({'sampler':method,'weight':weight})
    result={'status':'complete','development_recipes':24,'new_neural_fits':12,'new_source_model_fits':0,'run_ids':[r['id'] for r in records],
            'best_random_macro_f1':max(r['metrics']['macro_f1'] for r in records if r['evaluation']=='validation'),
            'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in records if r['evaluation']=='order_validation'),
            'eligible_for_separately_registered_confirmation':eligible,'freeze_eligible':False,'plan_sha256':sha256(PLAN),'new_official_test_evaluations':0,'sota_claim_allowed':False}
    write_json(RESEARCH/'meta_resampling_focus_development.json',result);progress('complete',**{k:v for k,v in result.items() if k!='status'});return result


if __name__=='__main__':
    from flowscope.meta_resampling_focus import run
    run()

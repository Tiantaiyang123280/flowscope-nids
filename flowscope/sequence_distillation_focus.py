"""Transfer training-only sequence knowledge into a pointwise42-input student."""
from pathlib import Path
from datetime import datetime,timezone
import os,random,time,shutil
import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.preprocessing import StandardScaler
from .paths import ROOT,RESEARCH,ARTIFACTS,resolve_record_path
from .io import read_json,write_json,sha256
from .data import CLASSES
from .metrics import evaluate
from .sequence_causal_focus import input_bank
from .sequence_context import training_features
from .pointwise_student import network,predict,PointwiseDistilledBundle
from .tabm_embedding_focus import reference,weak_f1,prevent_test_files

NAME='sequence_distillation_focus'
STUDY='unsw-sequence-distillation-focus-v1'
PLAN=RESEARCH/(NAME+'_plan.json')
FOLDER=ARTIFACTS/'benchmarks'/STUDY
ALPHAS=[0.,.25,.5]
MIXES=[.1,.25,.5,1.]
PARAMS=dict(epochs=40,batch_size=512,learning_rate=.001,weight_decay=.0001,weight_power=.25,
    temperature=2.,torch_threads=4,max_fit_seconds=300,seed=42)


def now():return datetime.now(timezone.utc).isoformat()


def progress(status,**values):
    record={**values,'status':status,'pid':os.getpid(),'process_created_at':psutil.Process().create_time(),
        'updated_at':now(),'new_official_test_evaluations':0}
    write_json(RESEARCH/(NAME+'_progress.json'),record);print(status,values,flush=True)


def seal():
    proof=read_json(RESEARCH/'sequence_distillation_source_preflight_20261108.json')
    assert proof['passed'] and proof['scientific_model_fits']==0
    teacher_audit=read_json(RESEARCH/'sequence_causal_focus_validation.json')
    assert teacher_audit['passed'] and teacher_audit['complete_model_replays']==16
    files=[Path(__file__),ROOT/'flowscope/pointwise_student.py',ROOT/'flowscope/sequence_distillation_focus_runner.py',
        ROOT/'scripts/run_sequence_distillation_guard.py',ROOT/'flowscope/sequence_context.py',ROOT/'flowscope/sequence_causal_focus.py',
        ROOT/'flowscope/meta_resampling.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'requirements.lock.txt',
        ROOT/'scripts/research_tree_guard.py']
    sources={str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in files}
    plan=dict(study=STUDY,outer_roles=['validation','order_validation'],distillation_alphas=ALPHAS,student_blend_weights=MIXES,
        parameters=PARAMS,maximum_new_student_fits=6,development_recipes=24,new_source_model_fits=0,new_teacher_fits=0,boosting_trials_added=0,
        hypothesis='A supervised sequence teacher can smooth ambiguous training labels while the distilled student retains the original pointwise42-field inference contract.',
        input='Student receives only30current-record logprobabilities from the fixed3source models. Teacher uses60fold-isolated causalfeatures ONLY on outertraining rows.',
        teacher_targets='In-sample supervised teacher predictions on its outer-training rows, used as training loss targets, not inference features. Not claimed as unbiased OOF teacher targets. No validation teacher output enters student fitting/stopping.',
        loss='(1-alpha)*weighted hard-label crossentropy + alpha*T^2*weighted KL(teacher^(1/T),student_softmax(logits/T)),T2; identical training-sample weights in bothterms.',
        control='alpha0exact same30->128->64->10ReLU/dropout.1NN,AdamW,40fixedepochs,seed42. No development earlystopping; one evaluation after fixedtraining.',
        inference='Pointwise: no teacher, sequence context, IDs or timestamps; C-contiguous padded512rowbatches. Reordered/single-row/chunked inference must agree.',
        selection='Same alpha and blendweight must improve its alpha0control onBOTHroles byMacro-F1>=.001 andweakmeanF1>=.01; additionally random>=.701122110236969 andorder>=.5688788218057896. Separate group/seed confirmation is required before any test freeze.',
        resource_budget='6studentfits,4CPUthreads,22GiBprocess-tree,max300secondsperfit,45minutecampaign;40epochs must complete to accept a model.',
        source_sha256=sources,source_preflight_sha256=sha256(RESEARCH/'sequence_distillation_source_preflight_20261108.json'),
        teacher_independent_audit_sha256=sha256(RESEARCH/'sequence_causal_focus_validation.json'),
        new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    if PLAN.exists():assert all(read_json(PLAN).get(k)==v for k,v in plan.items() if k!='declared_at')
    else:
        snapshot=RESEARCH/'code_snapshots/sequence-distillation-focus-v1-20261108'
        for relative,digest in sources.items():
            p=snapshot/relative;p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():assert sha256(p)==digest
            else:shutil.copyfile(ROOT/relative,p)
        write_json(snapshot/'manifest.json',dict(source_sha256=sources,saved_at=now()));write_json(PLAN,plan)
    return read_json(PLAN)


def read_inputs(role):
    train,val,schema,y,truth,x,vx,identity,fold=input_bank(role)
    cache=FOLDER/role/'training_inputs.npz';receipt=read_json(FOLDER/role/'training_inputs.json')
    assert sha256(cache)==receipt['input_sha256']
    with np.load(cache) as saved:
        for key,value in dict(training_source_id=train.id.to_numpy(),validation_source_id=val.id.to_numpy(),training_truth=y,
            validation_truth=truth,training_log_probabilities=x,validation_log_probabilities=vx,fold_assignment=fold).items():np.testing.assert_array_equal(saved[key],value)
        teacher=saved['teacher_training_probabilities'].copy()
    return train,val,schema,y,truth,x,vx,identity,teacher


def fit(role,alpha,x,y,teacher):
    tag=str(alpha).replace('.','p');folder=FOLDER/role/('alpha'+tag);folder.mkdir(parents=True,exist_ok=True)
    old=read_json(folder/'fit.json')
    if old:
        assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN) and sha256(folder/'fit.joblib')==old['fit_sha256'];return old
    marker=folder/'fit_status.json'
    if marker.exists():raise RuntimeError('Incomplete student fits must not restart silently.')
    write_json(marker,dict(status='running',pid=os.getpid(),started_at=now(),plan_sha256=sha256(PLAN)))
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    start=time.perf_counter();scaler=StandardScaler().fit(x);features=torch.from_numpy(np.ascontiguousarray(scaler.transform(x),dtype=np.float32))
    target=torch.from_numpy(y.copy());counts=np.bincount(y,minlength=10);weight=(len(y)/(10*counts))**.25;weight/=weight[y].mean()
    sample_weight=torch.tensor(weight[y],dtype=torch.float32)
    softened=np.power(np.clip(teacher,1e-12,1),.5);softened/=softened.sum(1,keepdims=True)
    teacher_target=torch.tensor(softened,dtype=torch.float32)
    model=network();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);history=[]
    for epoch in range(1,41):
        model.train();hard_total=0.;soft_total=0.;batches=0
        for index in torch.randperm(len(y)).split(512):
            if time.perf_counter()-start>300:raise RuntimeError('Student fixed40epochs did not finish within the declared300secondbudget.')
            optimizer.zero_grad(set_to_none=True);logits=model(features[index]);weights=sample_weight[index]
            hard=(torch.nn.functional.cross_entropy(logits,target[index],reduction='none')*weights).sum()/weights.sum()
            soft=(torch.nn.functional.kl_div(torch.log_softmax(logits/2,dim=1),teacher_target[index],reduction='none').sum(1)*weights).sum()/weights.sum()*4
            loss=(1-alpha)*hard+alpha*soft;loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            hard_total+=float(hard.detach());soft_total+=float(soft.detach());batches+=1
        row=dict(epoch=epoch,hard_loss=hard_total/batches,teacher_kl_loss=soft_total/batches,elapsed_seconds=time.perf_counter()-start)
        history.append(row);write_json(folder/'history.json',history)
        progress('training_pointwise_student',outer=role,alpha=alpha,**row)
    state={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
    path=folder/'fit.joblib';joblib.dump(dict(state=state,standardizer=scaler),path,compress=3)
    result=dict(status='complete',outer=role,alpha=alpha,completed_epochs=40,history=history,train_rows=len(y),
        train_seconds=time.perf_counter()-start,fit_sha256=sha256(path),plan_sha256=sha256(PLAN),finished_at=now())
    write_json(folder/'fit.json',result);write_json(marker,dict(status='complete',finished_at=now()));return result


def run():
    prevent_test_files();torch.set_num_threads(4)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    plan=seal();records=[]
    for role in plan['outer_roles']:
        train,val,schema,y,truth,x,vx,identity,teacher=read_inputs(role);ref=reference(role)
        saved=pd.read_parquet(ref['prediction_path']);np.testing.assert_array_equal(saved.source_id,val.id)
        base=saved[['p_'+c for c in CLASSES]].to_numpy()
        for alpha in ALPHAS:
            fitted=fit(role,alpha,x,y,teacher);tag=str(alpha).replace('.','p')
            state=joblib.load(FOLDER/role/('alpha'+tag)/'fit.joblib');model=network()
            model.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in state['state'].items()})
            student=predict(model,state['standardizer'].transform(vx))
            for weight in MIXES:
                identity_run=f'sequence_distill-v1-{role}-alpha{tag}-w{weight}-42';path=ARTIFACTS/'runs'/identity_run/'run.json';old=read_json(path)
                if old:
                    assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN)
                    for category in ['model','prediction']:assert sha256(old[category+'_path'])==old[category+'_sha256']
                    records.append(old);continue
                p=(1-weight)*base+weight*student
                bundle=PointwiseDistilledBundle(state['state'],state['standardizer'],identity['source_paths'],identity['source_model_sha256'],schema['features'],
                    ref['model_path'],ref['model_sha256'],weight,metadata=dict(study=STUDY,outer=role,alpha=alpha,teacher_training_only=True,
                        pointwise_input_contract=True,requires_ordered_batch=False,plan_sha256=sha256(PLAN)))
                model_path=ARTIFACTS/'models'/(identity_run+'.joblib');joblib.dump(bundle,model_path,compress=3)
                np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:65][schema['features']]),p[:65],rtol=2e-6,atol=2e-7)
                frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
                prediction=ARTIFACTS/'predictions'/(identity_run+'.parquet');frame.to_parquet(prediction,index=False)
                row=dict(id=identity_run,model='pointwise_context_distillation',study=STUDY,status='complete',seed=42,evaluation=role,
                    alpha=alpha,student_weight=weight,metrics=evaluate(truth,p,CLASSES),train_rows=len(train),evaluation_rows=len(val),
                    raw_feature_count=42,feature_count=30,train_seconds=fitted['train_seconds'],
                    model_path=str(model_path),model_sha256=sha256(model_path),prediction_path=str(prediction),prediction_sha256=sha256(prediction),
                    plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,sota_status='not_verified',finished_at=now())
                write_json(path,row);records.append(row);progress('recipe_complete',outer=role,alpha=alpha,student_weight=weight,completed_recipes=len(records),macro_f1=row['metrics']['macro_f1'])
    assert len(records)==24
    by_key={(r['evaluation'],r['alpha'],r['student_weight']):r for r in records};eligible=[]
    for alpha in [.25,.5]:
        for weight in MIXES:
            conditions=[]
            for role in ['validation','order_validation']:
                a,b=by_key[(role,alpha,weight)],by_key[(role,0.,weight)]
                conditions += [a['metrics']['macro_f1']>=b['metrics']['macro_f1']+.001,weak_f1(a['metrics'])>=weak_f1(b['metrics'])+.01,
                    a['metrics']['macro_f1']>=(.701122110236969 if role=='validation' else .5688788218057896)]
            if all(conditions):eligible.append(dict(alpha=alpha,student_weight=weight))
    best={role:max((r for r in records if r['evaluation']==role),key=lambda r:r['metrics']['macro_f1']) for role in ['validation','order_validation']}
    result=dict(status='complete',study=STUDY,development_recipes=24,new_scientific_student_fits=6,source_model_fits=0,new_teacher_fits=0,
        run_ids=[r['id'] for r in records],best_by_role={role:dict(id=r['id'],macro_f1=r['metrics']['macro_f1'],weak_mean_f1=weak_f1(r['metrics'])) for role,r in best.items()},
        eligible_candidates=eligible,eligible_for_robustness_confirmation=bool(eligible),freeze_eligible=False,
        inference_contract='Pointwise42rawfields;teacherandsequencearetraining-only.',new_official_test_evaluations=0,sota_claim_allowed=False,plan_sha256=sha256(PLAN))
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',**{k:v for k,v in result.items() if k!='status'});return result

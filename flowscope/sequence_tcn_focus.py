"""CPU causal temporal convolutions on raw42-field,17-row input windows."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil,hashlib
import joblib,numpy as np,pandas as pd,psutil,torch
from torch import nn
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,CATEGORICAL,load_development
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files
from .sequence_raw_fusion_focus import TEACHERS

NAME='sequence_tcn_focus';STUDY='sequence-unsw-tcn-v1';PLAN=RESEARCH/(NAME+'_plan.json');ROLES=['validation','group_validation','order_validation'];WINDOW=16;EPOCHS=15;BATCH=512
def now():return datetime.now(timezone.utc).isoformat()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)

@dataclass
class NumericCategories:
    raw_features:list
    numeric:list
    medians:np.ndarray
    center:np.ndarray
    scale:np.ndarray
    vocabularies:dict
    @classmethod
    def fit(cls,frame,raw):
        numeric=[c for c in raw if c not in CATEGORICAL];values=frame[numeric].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).clip(lower=0).to_numpy(float);med=np.nanmedian(values,axis=0);med=np.nan_to_num(med,nan=0);logged=np.log1p(np.where(np.isnan(values),med,values));center=np.median(logged,axis=0);q=np.percentile(logged,[25,75],axis=0);scale=q[1]-q[0];scale[scale<10*np.finfo(float).eps]=1
        voc={c:sorted(frame[c].fillna('__MISSING__').astype(str).unique().tolist()) for c in CATEGORICAL};return cls(raw,numeric,med,center,scale,voc)
    def transform(self,frame):
        values=frame[self.numeric].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).clip(lower=0).to_numpy(float);numeric=np.clip((np.log1p(np.where(np.isnan(values),self.medians,values))-self.center)/self.scale,-10,10).astype(np.float32);cats=np.column_stack([frame[c].fillna('__MISSING__').astype(str).map({v:i+1 for i,v in enumerate(self.vocabularies[c])}).fillna(0).to_numpy(np.int64) for c in CATEGORICAL]);return numeric,cats

def row_windows(n):
    result=np.arange(n)[:,None]+np.arange(-WINDOW,1)[None,:];result[result<0]=n;return result.astype(np.int64)
def training_windows(source_ids,assignment):
    n=len(source_ids);result=np.full((n,WINDOW+1),n,dtype=np.int64)
    for fold in range(3):
        held=np.flatnonzero(assignment==fold);order=held[np.argsort(np.asarray(source_ids)[held],kind='stable')];local=row_windows(len(order));result[order]=np.r_[order,n][local]
    return result
def padded(numeric,cats):return np.vstack([numeric,np.zeros((1,numeric.shape[1]),np.float32)]),np.vstack([cats,np.zeros((1,3),np.int64)]),np.r_[np.ones(len(numeric),np.float32),np.float32(0)]

class CausalBlock(nn.Module):
    def __init__(self,dilation):
        super().__init__();self.conv=nn.Conv1d(32,32,kernel_size=3,padding=2*dilation,dilation=dilation);self.norm=nn.LayerNorm(32);self.dropout=nn.Dropout(.1)
    def forward(self,x):
        y=self.conv(x)[:,:,:x.shape[-1]];y=torch.relu(self.norm(y.transpose(1,2))).transpose(1,2);return x+self.dropout(y)
class TinyTCN(nn.Module):
    def __init__(self,vocabulary_sizes):
        super().__init__();self.embeddings=nn.ModuleList([nn.Embedding(n+1,8,padding_idx=0) for n in vocabulary_sizes]);self.projection=nn.Conv1d(64,32,1);self.blocks=nn.ModuleList([CausalBlock(d) for d in [1,2,4,8]]);self.head=nn.Linear(32,10)
    def forward(self,numeric,cats,mask):
        x=torch.cat([numeric,*[emb(cats[:,:,i]) for i,emb in enumerate(self.embeddings)],mask.unsqueeze(-1)],dim=-1).transpose(1,2);x=self.projection(x)
        for block in self.blocks:x=block(x)
        return self.head(x[:,:,-1])

def network_probabilities(net,numeric,cats,indices):
    n,c,mask=padded(numeric,cats);out=[];net.eval()
    with torch.inference_mode():
        for start in range(0,len(indices),1024):
            selected=indices[start:start+1024];logits=net(torch.from_numpy(n[selected]),torch.from_numpy(c[selected]),torch.from_numpy(mask[selected]));out.append(torch.softmax(logits,dim=1).numpy().astype(float))
    return np.concatenate(out) if out else np.empty((0,10))

@dataclass
class TcnSequenceBundle:
    net:object
    transformer:object
    teacher:object
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def predict_proba(self,frame):
        numeric,cats=self.transformer.transform(frame[self.raw_features]);p=network_probabilities(self.net,numeric,cats,row_windows(len(frame)))
        return p if self.mix==1 else self.mix*p+(1-self.mix)*self.teacher.predict_proba(frame[self.raw_features])

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for r,d in plan['source_sha256'].items():assert sha256(ROOT/r)==d
        return plan
    assert read_json(RESEARCH/'sequence_raw_feature_focus_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/sequence_tcn_runner.py',ROOT/'scripts/run_sequence_tcn_guard.py',ROOT/'scripts/verify_sequence_tcn_focus.py',ROOT/'flowscope/sequence_raw_fusion_focus.py',ROOT/'flowscope/sequence_context.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py',ROOT/'requirements.lock.txt'];inputs={}
    for role,identity in TEACHERS.items():
        p=ARTIFACTS/'runs'/identity/'run.json';row=read_json(p)
        for f in [p,Path(row['model_path']),Path(row['prediction_path'])]:inputs[str(f)]=sha256(f)
    inputs[str(RESEARCH/'sequence_raw_feature_focus_validation.json')]=sha256(RESEARCH/'sequence_raw_feature_focus_validation.json')
    plan=dict(study=STUDY,roles=ROLES,teacher_ids=TEACHERS,seed=42,epochs=EPOCHS,batch_size=BATCH,mixes=[.25,.5,1.],development_recipes=9,new_tcn_fits=3,window=16,rows_per_input=17,
        network='39numeric+3categorical8dimembeddings+validmask=64channels;1x1projection32;4residualcausalConv1d32/kernel3/dilations1,2,4,8;per-timeLayerNorm/ReLU/dropout.1;lastposition10classhead. CPUfloat32.',
        preprocessing='Outertrainingonly39numericnonnegative,median,log1p,median/IQRscaling,clip+-10. Sortedcategoricaltrainingvocabularies,index1+;unknownandPADindex0;validmaskdistinguishesPAD. NoID/label/timestampfeature.',
        training='Same3SKF42foldstreams,SGKF42rawfeaturegroupsforthegrouptrack. Eachtrainingwindowusesonlycurrentandprevious16rowsofownfoldsortedbysourcefileposition. Finalcheckpointafter15epochs;nooutervalidationduringtraining. AdamWlr.001/weight_decay.0001,weightedCEpower.5,clipgrad5,uniformshuffle42each_epoch.',
        checkpointing='Saveepochs1/5/10/15weightsandoptimizerstates;epochtrainingloss/time. Noretryorincreaseofepochs/timebudget;partialtrainingretainedifguardstops.',
        evaluation='Validation-onlystreamsortedbysource-fileposition,restoredIDalignment;submittedorderwith16rowcarryindeployment. Fixed2026permutationandpast-maskedpure-modeldiagnostics. Notverifiedcapturetime;separateordered_fileprotocol.',
        promotion='Onefixedmix:randomMacro>=.703812092334834;order>=.6551897872131603(rawcontextbest+.003);group>=teacher-.005;weak4random>=teacher-.005andorder>=teacher+.02;pureTCNorder>=itscurrent-onlyablation+.01.Then separate3seedconfirmation/protocolfreeze;noautomatictestscoring.',
        budget='3fixed15epochTCNfits,9metricrecords,6fixedinferenceablations;4CPUthreads,22GiB,1hourtotal;0boostingtrials. Noadditionalpackages/GPU/paidresources.',
        exposure='Post720pointwiserecipesand12verifiedraworderedrecipes;raw/fixedfusionfailuresnotreclassified.',source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,declared_at=now(),new_official_test_evaluations=0,sota_claim_allowed=False)
    snap=RESEARCH/'code_snapshots/sequence-tcn-v1-20261125'
    for r,d in plan['source_sha256'].items():
        dest=snap/r;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/r,dest)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[];diagnostics=[]
    for f,d in plan['input_sha256'].items():assert sha256(f)==d
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();groups=pd.util.hash_pandas_object(train[schema['features']],index=False).to_numpy();splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42) if role=='group_validation' else StratifiedKFold(n_splits=3,shuffle=True,random_state=42);iterator=splitter.split(train,y,groups) if role=='group_validation' else splitter.split(train,y);assignment=np.full(len(train),-1,dtype=int)
        for fold,(_,held) in enumerate(iterator):assignment[held]=fold
        folder=ARTIFACTS/'benchmarks'/STUDY/role;folder.mkdir(parents=True,exist_ok=True);marker=folder/'fit.json';assert not marker.exists(),'No silent retry.';transformer=NumericCategories.fit(train,schema['features']);numeric,cats=transformer.transform(train[schema['features']]);indices=training_windows(train.id.to_numpy(),assignment);np.savez_compressed(folder/'training_windows.npz',source_id=train.id.to_numpy(),fold=assignment,windows=indices);counts=np.bincount(y,minlength=10);class_weight=(len(y)/(10*counts))**.5;class_weight/=class_weight[y].mean();info=dict(status='running',plan_sha256=sha256(PLAN),source_id=train.id.to_numpy().tolist(),numeric_sha256=digest(numeric),categorical_sha256=digest(cats),windows_sha256=digest(indices),target_sha256=digest(y),class_weight=class_weight.tolist(),started_at=now());write_json(marker,info);joblib.dump(transformer,folder/'transformer.joblib',compress=3)
        torch.manual_seed(42);rng=np.random.default_rng(42);net=TinyTCN([len(transformer.vocabularies[c]) for c in CATEGORICAL]);optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);weight_tensor=torch.tensor(class_weight,dtype=torch.float32);padded_numeric,padded_cats,mask=padded(numeric,cats);history=[];start_all=time.perf_counter()
        for epoch in range(1,EPOCHS+1):
            progress('training_tcn',outer=role,epoch=epoch,epochs=EPOCHS,completed_recipes=len(records));start=time.perf_counter();net.train();order=rng.permutation(len(train));total_loss=0.;total_weight=0.
            for begin in range(0,len(order),BATCH):
                selected=order[begin:begin+BATCH];window=indices[selected];target=torch.from_numpy(y[selected]);optimizer.zero_grad(set_to_none=True);logits=net(torch.from_numpy(padded_numeric[window]),torch.from_numpy(padded_cats[window]),torch.from_numpy(mask[window]));loss=nn.functional.cross_entropy(logits,target,weight=weight_tensor);assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);optimizer.step();den=float(class_weight[y[selected]].sum());total_loss+=float(loss.detach())*den;total_weight+=den
            item=dict(epoch=epoch,weighted_training_loss=total_loss/total_weight,seconds=time.perf_counter()-start);history.append(item);write_json(folder/'epochs.json',history);print('epoch_complete',role,item,flush=True)
            if epoch in [1,5,10,15]:torch.save(dict(epoch=epoch,model_state=net.state_dict(),optimizer_state=optimizer.state_dict(),plan_sha256=sha256(PLAN)),folder/f'checkpoint-epoch{epoch}.pt')
        elapsed=time.perf_counter()-start_all;net.eval();write_json(marker,{**info,'status':'complete','epochs':EPOCHS,'training_seconds':elapsed,'checkpoint_sha256':sha256(folder/'checkpoint-epoch15.pt'),'transformer_sha256':sha256(folder/'transformer.joblib'),'finished_at':now()});teacher_row=read_json(ARTIFACTS/'runs'/plan['teacher_ids'][role]/'run.json');teacher=joblib.load(teacher_row['model_path']);order=np.argsort(val.id.to_numpy(),kind='stable');ordered=val.iloc[order]
        for mix in plan['mixes']:
            identity=f'sequence_tcn-v1-{role}-m{mix}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();model=TcnSequenceBundle(net,transformer,teacher,mix,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),requires_ordered_batch=True,context_window=16,input_order='submitted file order, not verified capture time',experimental_context_explanation_pending=True));sorted_p=model.predict_proba(ordered[schema['features']]);p=np.empty_like(sorted_p);p[order]=sorted_p;weights=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,weights,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
            for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
            frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='causal_raw_tcn',status='complete',evaluation='ordered_file_'+role,development_role=role,seed=42,mix=mix,raw_feature_count=42,feature_count=64,train_rows=len(train),evaluation_rows=len(val),train_seconds=elapsed,metrics=evaluate(truth,p,CLASSES),model_path=str(weights),model_sha256=sha256(weights),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),ordered_context_protocol=True,official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
            if mix==1:
                numeric_val,cats_val=transformer.transform(ordered[schema['features']]);masked=row_windows(len(ordered));masked[:,:-1]=len(ordered);current=network_probabilities(net,numeric_val,cats_val,masked);diagnostics.append(dict(role=role,kind='current_only_masked_history',metrics=evaluate(truth[order],current,CLASSES)));permutation=np.random.default_rng(2026).permutation(len(val));permuted=model.predict_proba(val.iloc[permutation][schema['features']]);diagnostics.append(dict(role=role,kind='fixed_seed2026_permuted',metrics=evaluate(truth[permutation],permuted,CLASSES)))
    weak=lambda m:float(np.mean([m['per_class'][i]['f1'] for i in [1,2,3,5]]));ranking=[];pure_order=next(r for r in records if r['development_role']=='order_validation' and r['mix']==1)['metrics']['macro_f1'];masked_order=next(d for d in diagnostics if d['role']=='order_validation' and d['kind']=='current_only_masked_history')['metrics']['macro_f1']
    for mix in plan['mixes']:
        conditions=[pure_order>=masked_order+.01];tracks=[]
        for role in ROLES:
            row=next(r for r in records if r['development_role']==role and r['mix']==mix);ref=read_json(ARTIFACTS/'runs'/plan['teacher_ids'][role]/'run.json');macro=row['metrics']['macro_f1'];wd=weak(row['metrics'])-weak(ref['metrics']);conditions.append(macro>=(.703812092334834 if role=='validation' else .6551897872131603 if role=='order_validation' else ref['metrics']['macro_f1']-.005))
            if role!='group_validation':conditions.append(wd>=(-.005 if role=='validation' else .02))
            tracks.append(dict(role=role,macro_f1=macro,delta_macro_f1=macro-ref['metrics']['macro_f1'],weak_delta_f1=wd))
        ranking.append(dict(mix=mix,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=9,new_tcn_fits=3,diagnostics=diagnostics,ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],run_ids=[r['id'] for r in records],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False));progress('complete',completed_recipes=len(records))

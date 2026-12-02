"""Fixed physical-consistency features to target unseen Fuzzers and DoS flows."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil,hashlib
import joblib,numpy as np,pandas as pd,psutil
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .modeling import features,make_preprocessor,make_estimator,HierarchicalBundle,AdjustedBundle
from .hierarchical import weighted_fit
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='flow_consistency_focus';STUDY='unsw-flow-consistency-v1';PLAN=RESEARCH/(NAME+'_plan.json');ROLES=['validation','group_validation','order_validation'];WEAK=[1,2,3,5]
def now():return datetime.now(timezone.utc).isoformat()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)

def physical_features(frame,raw):
    out=features(frame,raw,True)
    def v(c):return out[c].fillna(0).clip(lower=0)
    sp=v('spkts');dp=v('dpkts');sb=v('sbytes');db=v('dbytes');duration=v('dur');sm=v('smean');dm=v('dmean');savg=sb/np.maximum(sp,1);davg=db/np.maximum(dp,1)
    new={'source_mean_residual':(savg-sm)/(sm+1),'destination_mean_residual':(davg-dm)/(dm+1),
         'source_jitter_regularity':np.log1p(v('sjit')/(v('sinpkt')+1e-6)),'destination_jitter_regularity':np.log1p(v('djit')/(v('dinpkt')+1e-6)),
         'handshake_duration_fraction':v('tcprtt')/(duration+1e-6),'ack_phase_asymmetry':(v('synack')-v('ackdat'))/(v('synack')+v('ackdat')+1e-6),
         'packet_rate_residual':abs(v('rate')*duration-np.maximum(sp+dp-1,0))/(sp+dp+1),
         'source_load_coherence':np.log1p(v('sload')*duration/(8*sb+1)),'destination_load_coherence':np.log1p(v('dload')*duration/(8*db+1)),
         'source_interval_span':np.log1p(v('sinpkt')*np.maximum(sp-1,0)/(duration+1e-6)),'destination_interval_span':np.log1p(v('dinpkt')*np.maximum(dp-1,0)/(duration+1e-6)),
         'source_loss_fraction':v('sloss')/(sp+1),'destination_loss_fraction':v('dloss')/(dp+1),
         'load_byte_balance_gap':v('sload')/(v('sload')+v('dload')+1)-sb/(sb+db+1),'total_mean_packet_bytes':np.log1p((sb+db)/(sp+dp+1))}
    for name,value in new.items():out['pc_'+name]=value.clip(-1e6,1e6)
    assert len(out.columns)==70;return out

@dataclass
class PhysicalBaseBundle:
    estimator:object
    preprocessor:object
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def transform(self,frame):return self.preprocessor.transform(physical_features(frame,self.raw_features)).astype(np.float32)
    def predict_proba(self,frame):return np.asarray(self.estimator.predict_proba(self.transform(frame)),dtype=float)
    def feature_names(self):return list(self.preprocessor.get_feature_names_out())

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for r,d in plan['source_sha256'].items():assert sha256(ROOT/r)==d
        return plan
    assert read_json(RESEARCH/'weak_affine_focus_validation.json')['passed']
    parent=read_json(RESEARCH/'robust_hierarchy_focus_plan.json');template=ARTIFACTS/'runs'/parent['base_template_id']/'run.json';source=read_json(template);assert source['model']=='lightgbm' and source['weight_power']==.5
    paths=[Path(__file__),ROOT/'flowscope/flow_consistency_runner.py',ROOT/'scripts/run_flow_consistency_guard.py',ROOT/'scripts/verify_flow_consistency_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/hierarchical.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py'];refs={r:f'weak_hierarchy_refine-v1-{r}-geometric-w0.65-42' for r in ROLES};inputs={str(template):sha256(template),str(RESEARCH/'weak_signature_error_diagnosis.json'):sha256(RESEARCH/'weak_signature_error_diagnosis.json')}
    for identity in refs.values():
        p=ARTIFACTS/'runs'/identity/'run.json';row=read_json(p)
        for f in [p,Path(row['model_path']),Path(row['prediction_path'])]:inputs[str(f)]=sha256(f)
    plan=dict(study=STUDY,roles=ROLES,seed=42,reference_ids=refs,base_template_id=parent['base_template_id'],base_params={**source['params'],'n_estimators':77,'n_jobs':4},gate_attack_params=parent['gate_attack_params'],weight_power=.5,hierarchy_mix=.5,
        variants=['multiclass_control','hierarchy','transferred_weak_bias'],predeclared_primary_variant='transferred_weak_bias',development_recipes=9,new_fixed_tree_fits=9,raw_features=42,engineered_features=70,
        hypothesis='FuzzersandDoSerrorswithouttrainingfeaturematchesremainlarge(601/330inordereddevelopment). Add15deterministicrelationsbetweenpacketmeans,loss,load,rate,duration,jitterandhandshake;testgeneralizationratherthanattemptingtoidentifyconflictingidenticalinputs.',
        preprocessing='Existing55features+15explicitphysicalconsistencyrelations. Numericmedianandcategoricalordinalfitonlyoutertraining. Newcolumnsclipped+-1e6. NoID,label,timeorotherrowinput. Noearlystoppingorhyperparametersearch.',
        fitting='Samefixed77roundmulticlassand400roundnormalgate/9attackheadaspreviousrobusthierarchy,allclassweightpower.5. Hierarchymix.5. Applyalreadyfrozenweakgeometric.65biaswithoutrefittingasprimary;multiclassandunbiasedhierarchyarefixedablations.',
        promotion='Onlypredeclaredprimary:orderMacro>=reference+.003;random/group>=reference-.005;weak4meanF1>=reference+.003onrandomANDorder.Then separateOOF/3seedconfirmation;noautomatictestscoring.',
        budget='9fixedLightGBMfits,9developmentmetrics;zeroadditionalboostinghyperparametertrials;4threads,22GiB,1hour. Earlier30trial/8hoursearchbudgetsunchanged.',prior_verified_development_recipes=702,prior_official_metric_records=58,exposure='Postround3and93newdevelopmentrecipes;allpriorfailedgatespreserved.',
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,declared_at=now(),new_official_test_evaluations=0,sota_claim_allowed=False)
    snap=RESEARCH/'code_snapshots/flow-consistency-v1-20261108'
    for r,d in plan['source_sha256'].items():
        dest=snap/r;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/r,dest)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[]
    for f,d in plan['input_sha256'].items():assert sha256(f)==d
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();built=physical_features(train,schema['features']);prep=make_preprocessor(built);x=prep.fit_transform(built).astype(np.float32);folder=ARTIFACTS/'benchmarks'/STUDY/role;folder.mkdir(parents=True,exist_ok=True);models={};costs=[]
        for name,target,indices,params in [('base',y,np.arange(len(y)),plan['base_params']),('gate',(y!=0).astype(int),np.arange(len(y)),plan['gate_attack_params']),('attack',y[y!=0]-1,np.flatnonzero(y!=0),plan['gate_attack_params'])]:
            marker=folder/(name+'_fit.json');assert not marker.exists(),'No silent retry.';counts=np.bincount(target);weights=(len(target)/(len(counts)*np.maximum(counts,1)))**.5;weights=weights[target];weights/=weights.mean();info=dict(status='running',plan_sha256=sha256(PLAN),source_id=train.id.to_numpy()[indices].tolist(),input_sha256=digest(x[indices]),target_sha256=digest(target),weight_sha256=digest(weights),params=params,started_at=now());write_json(marker,info);progress('training_physical_hierarchy',outer=role,stage=name,completed_recipes=len(records));start=time.perf_counter();estimator=weighted_fit(make_estimator('lightgbm',42,params),x[indices],target,.5);seconds=time.perf_counter()-start;weight_path=folder/(name+'.joblib');joblib.dump(estimator,weight_path,compress=3);write_json(marker,{**info,'status':'complete','seconds':seconds,'model_sha256':sha256(weight_path)});models[name]=estimator;costs.append(seconds)
        base=PhysicalBaseBundle(models['base'],prep,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN)));hierarchy=HierarchicalBundle(base,models['gate'],models['attack'],.5,schema['features'],engineered=True);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');bias=joblib.load(ref['model_path']).bias.copy();primary=AdjustedBundle(hierarchy,bias,schema['features'],engineered=True);choices=dict(multiclass_control=base,hierarchy=hierarchy,transferred_weak_bias=primary)
        for variant,model in choices.items():
            identity=f'flow_consistency-v1-{role}-{variant}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();p=model.predict_proba(val[schema['features']]);weights=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,weights,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
            for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
            frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='physical_consistency_hierarchy',status='complete',evaluation=role,seed=42,variant=variant,train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=70,train_seconds=sum(costs),metrics=evaluate(truth,p,CLASSES),model_path=str(weights),model_sha256=sha256(weights),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    tracks=[];conditions=[];weak=lambda r:float(np.mean([r['metrics']['per_class'][i]['f1'] for i in WEAK]))
    for role in ROLES:
        row=next(r for r in records if r['evaluation']==role and r['variant']==plan['predeclared_primary_variant']);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');delta=row['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(row)-weak(ref);conditions.append(delta>=(.003 if role=='order_validation' else -.005))
        if role!='group_validation':conditions.append(wd>=.003)
        tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_delta_f1=wd))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=9,new_fixed_tree_fits=9,run_ids=[r['id'] for r in records],tracks=tracks,eligible_for_separate_confirmation=bool(all(conditions)),freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False));progress('complete',completed_recipes=len(records))

"""Causal raw-flow histories in the separately declared ordered-file protocol."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil,warnings,hashlib
import joblib,numpy as np,pandas as pd,psutil
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,CATEGORICAL,load_development
from .modeling import features,make_preprocessor,make_estimator
from .hierarchical import weighted_fit
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='sequence_raw_feature_focus';STUDY='sequence-unsw-raw-feature-v1';PLAN=RESEARCH/(NAME+'_plan.json');ROLES=['validation','group_validation','order_validation'];WINDOW=16
HISTORY=['sbytes','dbytes','smean','dmean','spkts','dpkts','sttl','ct_srv_dst']
def now():return datetime.now(timezone.utc).isoformat()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)

def context_features(frame,raw,causal):
    out=features(frame,raw,True).reset_index(drop=True)
    if not causal:return out
    n=len(out)
    if not n:
        for c in HISTORY:
            for s in ['mean','std','min','max','last','current_gap']:out['hc_'+c+'_'+s]=np.empty(0)
        for c in CATEGORICAL:out['hc_'+c+'_same_fraction']=np.empty(0)
        out['hc_available_history']=np.empty(0);return out
    z=np.log1p(out[HISTORY].fillna(0).clip(lower=0).to_numpy(float));padded=np.vstack([np.full((WINDOW,len(HISTORY)),np.nan),z]);windows=np.lib.stride_tricks.sliding_window_view(padded,WINDOW,axis=0)[:n]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        mean=np.nan_to_num(np.nanmean(windows,axis=2));std=np.nan_to_num(np.nanstd(windows,axis=2));low=np.nan_to_num(np.nanmin(windows,axis=2));high=np.nan_to_num(np.nanmax(windows,axis=2))
    last=np.vstack([np.zeros((1,len(HISTORY))),z[:-1]]);gap=z-mean;gap[0]=0
    for j,c in enumerate(HISTORY):
        for name,array in [('mean',mean),('std',std),('min',low),('max',high),('last',last),('current_gap',gap)]:out['hc_'+c+'_'+name]=np.round(array[:,j],6)
    available=np.minimum(np.arange(n),WINDOW)
    for c in CATEGORICAL:
        values=out[c].to_numpy();count=np.zeros(n)
        for lag in range(1,WINDOW+1):count[lag:]+=(values[:-lag]==values[lag:])
        out['hc_'+c+'_same_fraction']=np.round(np.divide(count,available,out=np.zeros(n),where=available>0),6)
    out['hc_available_history']=available.astype(float);assert out.shape[1]==107;return out

def training_features(train,raw,assignment,causal):
    if not causal:return context_features(train,raw,False)
    result=None
    for fold in range(3):
        held=np.flatnonzero(assignment==fold);ordered=held[np.argsort(train.id.to_numpy()[held],kind='stable')];built=context_features(train.iloc[ordered],raw,True)
        if result is None:result=pd.DataFrame(index=np.arange(len(train)),columns=built.columns)
        result.loc[ordered]=built.to_numpy()
    for c in result:
        if c not in CATEGORICAL:result[c]=pd.to_numeric(result[c])
    return result

@dataclass
class RawSequenceBundle:
    estimator:object
    preprocessor:object
    base:object
    causal:bool
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def predict_proba(self,frame):
        built=context_features(frame[self.raw_features],self.raw_features,self.causal);x=self.preprocessor.transform(built).astype(np.float32);p=np.asarray(self.estimator.predict_proba(x),dtype=float)
        if self.mix==1:return p
        return self.mix*p+(1-self.mix)*self.base.predict_proba(frame[self.raw_features])

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for r,d in plan['source_sha256'].items():assert sha256(ROOT/r)==d
        return plan
    assert read_json(RESEARCH/'normal_fuzz_density_focus_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/sequence_raw_feature_runner.py',ROOT/'scripts/run_sequence_raw_feature_guard.py',ROOT/'scripts/verify_sequence_raw_feature_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/hierarchical.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py'];refs={r:f'weak_hierarchy_refine-v1-{r}-geometric-w0.65-42' for r in ROLES};inputs={}
    for identity in refs.values():
        p=ARTIFACTS/'runs'/identity/'run.json';row=read_json(p)
        for f in [p,Path(row['model_path']),Path(row['prediction_path'])]:inputs[str(f)]=sha256(f)
    parent=read_json(RESEARCH/'robust_hierarchy_focus_plan.json');plan=dict(study=STUDY,roles=ROLES,reference_ids=refs,seed=42,variants=['own55','causal107'],mixes=[.5,1.],development_recipes=12,new_fixed_tree_fits=6,history_columns=HISTORY,window=16,params=parent['gate_attack_params'],weight_power=.5,
        hypothesis='PointwiseAnalysis/BackdoorambiguityandFuzzersdriftpersistafter720verifiedrecipes. Existingorderedmetamodelonlyusespastclassprobabilities. Testrawcausalpacket-profileandnominalcontextwithmatchedown-onlycontrol.',
        inputs='55currentfeatures+8log1pnumericcolumnsx6preceding16rowstatistics(mean/std/min/max/last/current-minus-mean)+3same-categoryfractions+availablehistory=107. Contextstrictlyprecedingrows,firstrowzeros. Eachwindowcomputedindependently,rounded6decimalsforstablechunkboundaries. ID/label/timestampsarenotinputfeatures.',
        training='Fix3SKFfoldsseed42forrandom/order;3SGKF42featuregroupsforgroup. Constructeachtraininghistoryonlywithinitsownheldfoldsortedbysourcefileposition. Modelandpreprocessorfitalloutertrainingfeatures/targets;nooutervalidationfeaturesusedintrainingcontexts. ThisisnotOOFmodelpredictionstacking.',
        evaluation='Sortvalidationbyoriginalsource-fileposition,constructhistoryonlywithinthatvalidationstream,restoreIDs. Submittedroworderatdeployment;resetatcallstart;carry16rowsacrosschunks. Fileorderisnotverifiedcapturetime.',
        comparison='Separateordered_file_*protocol,not42fieldpointwiseSOTA. Existingorderedcohort24recordskept;new12recordsplus3fixedpermutationdiagnostics.',
        promotion='SamecausalmixonrandomANDorder:Macro>=matchedowncontrol+.003andweak4meanF1>=control+.01;random>=.701122110236969,order>=.6182520064642509;group>=matchedowncontrol-.005.Then separate3seedconfirmationandbenchmarkreview;nounseentestscoring.',
        budget='6fixed400roundLightGBMfits,12metricrecords,3standalonepermutationdiagnostics;0hyperparametersearchtrials;4threads,22GiB,1hour. Priorbudgetsunchanged.',prior_pointwise_verified_recipes=720,prior_ordered_recipes=24,prior_official_metric_records=58,source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,declared_at=now(),new_official_test_evaluations=0,sota_claim_allowed=False)
    snap=RESEARCH/'code_snapshots/sequence-raw-feature-v1-20261108'
    for r,d in plan['source_sha256'].items():
        dest=snap/r;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/r,dest)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[];diagnostics=[]
    for f,d in plan['input_sha256'].items():assert sha256(f)==d
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();groups=pd.util.hash_pandas_object(train[schema['features']],index=False).to_numpy();splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42) if role=='group_validation' else StratifiedKFold(n_splits=3,shuffle=True,random_state=42);iterator=splitter.split(train,y,groups) if role=='group_validation' else splitter.split(train,y);assignment=np.full(len(train),-1,dtype=int)
        for fold,(_,held) in enumerate(iterator):assignment[held]=fold
        folder=ARTIFACTS/'benchmarks'/STUDY/role;folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'training_folds.npz',source_id=train.id.to_numpy(),fold=assignment);order=np.argsort(val.id.to_numpy(),kind='stable');ordered=val.iloc[order];ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');base=joblib.load(ref['model_path'])
        for variant,causal in [('own55',False),('causal107',True)]:
            marker=folder/(variant+'_fit.json');assert not marker.exists(),'No silent retry.';progress('building_causal_raw_features',outer=role,variant=variant,completed_recipes=len(records));built=training_features(train,schema['features'],assignment,causal);prep=make_preprocessor(built);x=prep.fit_transform(built).astype(np.float32);counts=np.bincount(y,minlength=10);weight=(len(y)/(10*counts[y]))**.5;weight/=weight.mean();info=dict(status='running',source_id=train.id.to_numpy().tolist(),plan_sha256=sha256(PLAN),input_sha256=digest(x),target_sha256=digest(y),weight_sha256=digest(weight),feature_names=list(built),started_at=now());write_json(marker,info);progress('training_causal_raw_classifier',outer=role,variant=variant,completed_recipes=len(records));start=time.perf_counter();estimator=weighted_fit(make_estimator('lightgbm',42,plan['params']),x,y,.5);seconds=time.perf_counter()-start;write_json(marker,{**info,'status':'complete','seconds':seconds,'finished_at':now()})
            for mix in plan['mixes']:
                identity=f'sequence_raw-v1-{role}-{variant}-m{mix}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();model=RawSequenceBundle(estimator,prep,base,causal,mix,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),requires_ordered_batch=causal,context_window=16 if causal else 0,context_reset='call_start',input_order='submitted file record order; no capture-time claim',experimental_context_explanation_pending=True));sorted_p=model.predict_proba(ordered[schema['features']]);p=np.empty_like(sorted_p);p[order]=sorted_p;weights=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,weights,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
                frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='causal_raw_feature_classifier',status='complete',evaluation='ordered_file_'+role,development_role=role,seed=42,variant=variant,mix=mix,train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=len(built.columns),metrics=evaluate(truth,p,CLASSES),train_seconds=seconds,model_path=str(weights),model_sha256=sha256(weights),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),ordered_context_protocol=True,official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
                if causal and mix==1:
                    permutation=np.random.default_rng(2026).permutation(len(val));permuted=model.predict_proba(val.iloc[permutation][schema['features']]);diagnostics.append(dict(role=role,kind='fixed_seed2026_permuted_standalone',metrics=evaluate(truth[permutation],permuted,CLASSES)))
    weak=lambda r:float(np.mean([r['metrics']['per_class'][i]['f1'] for i in [1,2,3,5]]));ranking=[]
    for mix in plan['mixes']:
        tracks=[];conditions=[]
        for role in ROLES:
            row=next(r for r in records if r['development_role']==role and r['variant']=='causal107' and r['mix']==mix);control=next(r for r in records if r['development_role']==role and r['variant']=='own55' and r['mix']==mix);delta=row['metrics']['macro_f1']-control['metrics']['macro_f1'];wd=weak(row)-weak(control);conditions.append(delta>=(.003 if role!='group_validation' else -.005))
            if role!='group_validation':conditions.extend([wd>=.01,row['metrics']['macro_f1']>=(.701122110236969 if role=='validation' else .6182520064642509)])
            tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_delta_f1=wd))
        ranking.append(dict(mix=mix,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=12,new_fixed_tree_fits=6,ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],diagnostics=diagnostics,run_ids=[r['id'] for r in records],comparison_scope='Separateorderedfilecontextprotocol;pointwisecount720unchanged',freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False));progress('complete',completed_recipes=len(records))

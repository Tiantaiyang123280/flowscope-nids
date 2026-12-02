"""Nonlinear causal fusion of audited model probabilities and raw-flow history."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil,hashlib,warnings
import joblib,numpy as np,pandas as pd,psutil
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .modeling import make_estimator,load_bundle
from .sequence_context import sequence_features
from .sequence_raw_feature_focus import context_features
from .sequence_raw_fusion_focus import TEACHERS
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='sequence_hybrid_focus';STUDY='sequence-unsw-hybrid-v1';PLAN=RESEARCH/(NAME+'_plan.json');ROLES=['validation','group_validation','order_validation']
BANKS={'validation':'sequence-unsw-causal-focus-v1/validation/source_inputs.npz','order_validation':'sequence-unsw-causal-focus-v1/order_validation/source_inputs.npz','group_validation':'sequence-unsw-confirmation-v1/group42/inputs.npz'}
def now():return datetime.now(timezone.utc).isoformat()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)

def probability_features(logp):
    own=np.asarray(logp,dtype=np.float32)
    if not len(own):return np.empty((0,60),np.float32)
    probability=np.exp(own.astype(float)).reshape(len(own),3,10);probability/=probability.sum(2,keepdims=True);probability=probability.reshape(len(own),30)
    padded=np.vstack([np.full((16,30),np.nan),probability]);window=np.lib.stride_tricks.sliding_window_view(padded,16,axis=0)[:len(own)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);previous=np.nanmean(window,axis=2)
    previous[0]=.1
    return np.column_stack([own,np.log(np.clip(previous,1e-8,1))]).astype(np.float32)

def hybrid_features(frame,raw,logp,include_raw):
    own=probability_features(logp)
    if not include_raw:return own
    built=context_features(frame,raw,True);history=built[[c for c in built if c.startswith('hc_')]].to_numpy(np.float32);assert history.shape[1]==52;return np.column_stack([own,history]).astype(np.float32)
def hybrid_training(frame,raw,logp,assignment,include_raw):
    result=np.empty((len(frame),112 if include_raw else 60),dtype=np.float32)
    for fold in range(3):
        held=np.flatnonzero(assignment==fold);idx=held[np.argsort(frame.id.to_numpy()[held],kind='stable')];result[idx]=hybrid_features(frame.iloc[idx],raw,logp[idx],include_raw)
    return result

@dataclass
class HybridContextBundle:
    estimator:object
    source_paths:list
    source_sha256:list
    teacher:object
    include_raw:bool
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if not k.startswith('_cached')}
    def predict_proba(self,frame):
        if not len(frame):return np.empty((0,10))
        if not hasattr(self,'_cached_sources'):
            for path,d in zip(self.source_paths,self.source_sha256):assert sha256(path)==d
            self._cached_sources=[load_bundle(path) for path in self.source_paths]
        p=np.stack([source.predict_proba(frame[self.raw_features]) for source in self._cached_sources],axis=1);logp=np.log(np.clip(p,1e-8,1)).reshape(len(frame),30).astype(np.float32);x=hybrid_features(frame,self.raw_features,logp,self.include_raw);prob=np.asarray(self.estimator.predict_proba(x),dtype=float)
        return prob if self.mix==1 else self.mix*prob+(1-self.mix)*self.teacher.predict_proba(frame[self.raw_features])

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for r,d in plan['source_sha256'].items():assert sha256(ROOT/r)==d
        return plan
    assert read_json(RESEARCH/'sequence_tcn_focus_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/sequence_hybrid_runner.py',ROOT/'scripts/run_sequence_hybrid_guard.py',ROOT/'scripts/verify_sequence_hybrid_focus.py',ROOT/'flowscope/sequence_context.py',ROOT/'flowscope/sequence_raw_feature_focus.py',ROOT/'flowscope/sequence_raw_fusion_focus.py',ROOT/'scripts/verify_sequence_causal_focus.py',ROOT/'scripts/verify_sequence_raw_feature_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py'];inputs={};sources={}
    for role,identity in TEACHERS.items():
        record_path=ARTIFACTS/'runs'/identity/'run.json';row=read_json(record_path);teacher=joblib.load(row['model_path']);sources[role]=dict(paths=teacher.source_paths,sha256=teacher.source_sha256)
        for file in [record_path,Path(row['model_path']),Path(row['prediction_path']),ARTIFACTS/'benchmarks'/BANKS[role],*[Path(p) for p in teacher.source_paths]]:inputs[str(file)]=sha256(file)
        for file,d in zip(teacher.source_paths,teacher.source_sha256):assert sha256(file)==d
    parent=read_json(RESEARCH/'robust_hierarchy_focus_plan.json');template_path=ARTIFACTS/'runs'/parent['base_template_id']/'run.json';template=read_json(template_path);inputs[str(template_path)]=sha256(template_path);params={k:v for k,v in template['params'].items() if k!='_early_stopping_metric'};params.update(n_estimators=77,n_jobs=4)
    for name in ['sequence_causal_focus_validation.json','sequence_confirmation_validation.json','sequence_raw_feature_focus_validation.json','sequence_tcn_focus_validation.json']:inputs[str(RESEARCH/name)]=sha256(RESEARCH/name)
    plan=dict(study=STUDY,roles=ROLES,teacher_ids=TEACHERS,source_models=sources,input_banks=BANKS,variants=['probability60','hybrid112'],mixes=[.5,1.],seed=42,params=params,weight_power=.25,development_recipes=12,new_fixed_meta_fits=6,new_source_fits=0,
        hypothesis='Rawhistoryimprovesorderedweakclassesbutfixedvotingmissesrandomgate. RawTCNfailedtobeatstrongtablemodels. LearnnonlinearinteractionsofauditedOOFcurrent/probabilityhistory60andrawcausalhistory52,withmatched60featurecontrol.',
        fitting='Reuseauditedsourceinputbanks;eachtraininghistorystrictlywithinitsownoriginalOOFheldfold,sortedbysourcefileposition. Allneighborprobabilitiescomefromsourcemodelsexcludingthatentirefold. OriginalsourcefoldsareSKF3/42alsoinsidegroup-outertraining;outergroupseparationremainsunchanged. Nooutervalidationfeaturesintraininghistories.',
        features='current30logclassscores+preceding16meanprobabilities(log)30;hybridadds52frozenrawhistoryfeatures. Eachprobabilitywindowisreduceddirectlyinfloat64,notbylargecumulativesumdifferencestoavoidchunk-dependentcancellation. NoID,label,timestampfeature. Trainingbanksandallsourceweightshashpinned. Sourceweightsareonlyloaded,neverrefitted.',
        parameters='Sameexisting127leafLightGBMtemplate,uniform77rounds;classweightpower.25fromtheverifiedlinearcausalteacher. Fixedarchitectureablation,nohyperparametersearchorearlystopping.',
        promotion='Onefixedmix:random/orderMacro>=matchedprobability60control+.003;random>=.703812092334834;order>=.6551897872131603;group>=matchedcontrol-.005;weak4random>=teacher-.005andorder>=teacher+.02.Then separate3seedconfirmation/protocolfreeze;noautomatictestscoring.',
        budget='6fixed77roundLightGBMmetafits,12developmentrecords,3hybridstandalonepermutationdiagnostics;0newsourcefits/boostinghyperparametertrials;4CPUthreads,22GiB,1hour.',comparison_scope='separateorderedfileprotocol',exposure='Post720pointwiserecipes,48orderedrecipesand9TCNrecords;allfailedgatespreserved.',source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,declared_at=now(),new_official_test_evaluations=0,sota_claim_allowed=False)
    snap=RESEARCH/'code_snapshots/sequence-hybrid-v1-20261125'
    for r,d in plan['source_sha256'].items():
        target=snap/r;target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.copyfile(ROOT/r,target)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[];diagnostics=[]
    for file,d in plan['input_sha256'].items():assert sha256(file)==d
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();order=np.argsort(val.id.to_numpy(),kind='stable');ordered=val.iloc[order]
        with np.load(ARTIFACTS/'benchmarks'/plan['input_banks'][role]) as bank:np.testing.assert_array_equal(bank['training_source_id'],train.id);np.testing.assert_array_equal(bank['validation_source_id'],val.id);np.testing.assert_array_equal(bank['training_truth'],y);np.testing.assert_array_equal(bank['validation_truth'],truth);logp=bank['training_log_probabilities'];vx=bank['validation_log_probabilities'];assignment=bank['fold_assignment']
        folder=ARTIFACTS/'benchmarks'/STUDY/role;folder.mkdir(parents=True,exist_ok=True);teacher_record=read_json(ARTIFACTS/'runs'/plan['teacher_ids'][role]/'run.json');teacher=joblib.load(teacher_record['model_path']);counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts[y]))**.25;weights/=weights.mean()
        for variant,include_raw in [('probability60',False),('hybrid112',True)]:
            marker=folder/(variant+'_fit.json');assert not marker.exists(),'No silent retry.';x=hybrid_training(train,schema['features'],logp,assignment,include_raw);info=dict(status='running',plan_sha256=sha256(PLAN),source_id=train.id.to_numpy().tolist(),input_sha256=digest(x),target_sha256=digest(y),weight_sha256=digest(weights),started_at=now());write_json(marker,info);progress('training_hybrid_meta',outer=role,variant=variant,completed_recipes=len(records));start=time.perf_counter();estimator=make_estimator('lightgbm',42,plan['params']);estimator.fit(x,y,sample_weight=weights);seconds=time.perf_counter()-start;write_json(marker,{**info,'status':'complete','seconds':seconds,'finished_at':now()})
            for mix in plan['mixes']:
                identity=f'sequence_hybrid-v1-{role}-{variant}-m{mix}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();sources=plan['source_models'][role];model=HybridContextBundle(estimator,sources['paths'],sources['sha256'],teacher,include_raw,mix,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),requires_ordered_batch=True,context_window=16,input_order='submittedfileorder,notverifiedcapturetime',experimental_context_explanation_pending=True));sorted_p=model.predict_proba(ordered[schema['features']]);p=np.empty_like(sorted_p);p[order]=sorted_p;weight_path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,weight_path,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
                frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='causal_oof_raw_hybrid',status='complete',evaluation='ordered_file_'+role,development_role=role,variant=variant,mix=mix,seed=42,raw_feature_count=42,feature_count=x.shape[1],train_rows=len(train),evaluation_rows=len(val),train_seconds=seconds,metrics=evaluate(truth,p,CLASSES),model_path=str(weight_path),model_sha256=sha256(weight_path),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),ordered_context_protocol=True,official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
                if include_raw and mix==1:
                    perm=np.random.default_rng(2026).permutation(len(val));permuted=model.predict_proba(val.iloc[perm][schema['features']]);diagnostics.append(dict(role=role,kind='fixed2026permutedhybrid',metrics=evaluate(truth[perm],permuted,CLASSES)))
    weak=lambda m:float(np.mean([m['per_class'][i]['f1'] for i in [1,2,3,5]]));ranking=[]
    for mix in plan['mixes']:
        tracks=[];conditions=[]
        for role in ROLES:
            row=next(r for r in records if r['development_role']==role and r['variant']=='hybrid112' and r['mix']==mix);control=next(r for r in records if r['development_role']==role and r['variant']=='probability60' and r['mix']==mix);ref=read_json(ARTIFACTS/'runs'/plan['teacher_ids'][role]/'run.json');macro=row['metrics']['macro_f1'];delta=macro-control['metrics']['macro_f1'];wd=weak(row['metrics'])-weak(ref['metrics']);conditions.append(delta>=(.003 if role!='group_validation' else -.005))
            if role!='group_validation':conditions.extend([macro>=(.703812092334834 if role=='validation' else .6551897872131603),wd>=(-.005 if role=='validation' else .02)])
            tracks.append(dict(role=role,macro_f1=macro,delta_macro_f1=delta,weak_delta_vs_teacher=wd))
        ranking.append(dict(mix=mix,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=12,new_fixed_meta_fits=6,new_source_fits=0,ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],diagnostics=diagnostics,run_ids=[r['id'] for r in records],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False));progress('complete',completed_recipes=len(records))

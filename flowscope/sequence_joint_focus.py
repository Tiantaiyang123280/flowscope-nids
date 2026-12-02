"""Joint current-flow, probability-context and raw-history tree meta-classifiers."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil,hashlib
import joblib,numpy as np,pandas as pd,psutil
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .modeling import features,make_preprocessor,make_estimator,load_bundle
from .sequence_hybrid_focus import probability_features,hybrid_training,BANKS
from .sequence_raw_feature_focus import context_features,training_features
from .sequence_raw_fusion_focus import TEACHERS
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='sequence_joint_focus';STUDY='sequence-unsw-joint-v1';PLAN=RESEARCH/(NAME+'_plan.json');ROLES=['validation','group_validation','order_validation']
def now():return datetime.now(timezone.utc).isoformat()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)
def feature_frame(frame,raw,logp,include_history):
    parts=[features(frame,raw,True).reset_index(drop=True),pd.DataFrame(probability_features(logp),columns=[f'cp_{i}' for i in range(60)])]
    if include_history:
        history=context_features(frame,raw,True);parts.append(history[[c for c in history if c.startswith('hc_')]])
    result=pd.concat(parts,axis=1);assert result.shape[1]==(167 if include_history else 115);return result
def training_frame(frame,raw,logp,assignment,include_history):
    p=hybrid_training(frame,raw,logp,assignment,False);parts=[features(frame,raw,True).reset_index(drop=True),pd.DataFrame(p,columns=[f'cp_{i}' for i in range(60)])]
    if include_history:
        history=training_features(frame,raw,assignment,True);parts.append(history[[c for c in history if c.startswith('hc_')]])
    result=pd.concat(parts,axis=1);assert result.shape[1]==(167 if include_history else 115);return result

@dataclass
class JointContextBundle:
    estimator:object
    preprocessor:object
    source_paths:list
    source_sha256:list
    teacher:object
    include_history:bool
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if not k.startswith('_cached')}
    def predict_proba(self,frame):
        if not len(frame):return np.empty((0,10))
        if not hasattr(self,'_cached_sources'):
            for file,d in zip(self.source_paths,self.source_sha256):assert sha256(file)==d
            self._cached_sources=[load_bundle(file) for file in self.source_paths]
        p=np.stack([model.predict_proba(frame[self.raw_features]) for model in self._cached_sources],axis=1);logp=np.log(np.clip(p,1e-8,1)).reshape(len(frame),30).astype(np.float32);built=feature_frame(frame,self.raw_features,logp,self.include_history);prob=np.asarray(self.estimator.predict_proba(self.preprocessor.transform(built).astype(np.float32)),dtype=float)
        return prob if self.mix==1 else self.mix*prob+(1-self.mix)*self.teacher.predict_proba(frame[self.raw_features])

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for p,d in plan['source_sha256'].items():assert sha256(ROOT/p)==d
        return plan
    assert read_json(RESEARCH/'sequence_hybrid_focus_validation.json')['passed']
    proof=read_json(RESEARCH/'sequence_joint_preflight_20261125.json');assert proof['passed'] and proof['source_sha256']['flowscope/sequence_joint_focus.py']==sha256(Path(__file__))
    parent=read_json(RESEARCH/'sequence_hybrid_focus_plan.json');paths=[Path(__file__),ROOT/'flowscope/sequence_joint_runner.py',ROOT/'scripts/run_sequence_joint_guard.py',ROOT/'scripts/verify_sequence_joint_focus.py',ROOT/'scripts/preflight_sequence_joint_20261125.py',ROOT/'flowscope/sequence_hybrid_focus.py',ROOT/'flowscope/sequence_raw_feature_focus.py',ROOT/'flowscope/sequence_raw_fusion_focus.py',ROOT/'scripts/verify_sequence_causal_focus.py',ROOT/'scripts/verify_sequence_raw_feature_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py'];inputs=parent['input_sha256'].copy();inputs[str(RESEARCH/'sequence_hybrid_focus_development.json')]=sha256(RESEARCH/'sequence_hybrid_focus_development.json');inputs[str(RESEARCH/'sequence_hybrid_focus_validation.json')]=sha256(RESEARCH/'sequence_hybrid_focus_validation.json');inputs[str(RESEARCH/'sequence_joint_preflight_20261125.json')]=sha256(RESEARCH/'sequence_joint_preflight_20261125.json')
    plan=dict(study=STUDY,roles=ROLES,teacher_ids=TEACHERS,source_models=parent['source_models'],input_banks=BANKS,variants=['current_probability115','joint167'],mixes=[.5,1.],seed=42,params=parent['params'],weight_power=.25,development_recipes=12,new_fixed_meta_fits=6,new_source_fits=0,
        hypothesis='Probability/raw-historyhybridreached.71381randombut.61295order,belowraw-onlyordered.65219. Itdiscardedcurrentraw55fieldsneededtointerpretphysicalhistory. Addcurrent55toBOTHmatchedmodels;isolateadditional52rawhistoryfeatureswhilekeepingallparametersunchanged.',
        features='Control=current55+causalprobability60=115;candidate=current55+probability60+rawhistory52=167. NoID/label/timestampinputs. Fixed16precedingrecords;firstcontextuniform/zeroasbefore. Categoricalordinal/numericmedianfitonlyoutertraining.',
        training='ReuseidenticalauditedOOFbanksandoriginalheldfoldassignments. Alltraininghistoriesonlywithinownheldfoldsortedbysourcefileposition. Allneighborsourcepredictionsexcludethatfoldlabels. Outerstrictgrouptrackpreserved. Nooutervalidationfittingorearlystopping.',
        promotion=parent['promotion'],budget='6fixed77roundmetafits,12developmentrecords,3fixedpermutationdiagnostics;0sourcefitsorboostinghyperparametertrials;4threads,22GiB,1hour. Earlierfailedgatesunchanged.',comparison_scope='separateorderedfileprotocol',exposure='Post720pointwiseand69orderedrecipes;previousTCN/hybridfailuresretained.',source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,declared_at=now(),new_official_test_evaluations=0,sota_claim_allowed=False)
    snap=RESEARCH/'code_snapshots/sequence-joint-v1-20261125'
    for relative,d in plan['source_sha256'].items():
        target=snap/relative;target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.copyfile(ROOT/relative,target)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[];diagnostics=[]
    for file,d in plan['input_sha256'].items():assert sha256(file)==d
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();order=np.argsort(val.id.to_numpy(),kind='stable');ordered=val.iloc[order]
        with np.load(ARTIFACTS/'benchmarks'/plan['input_banks'][role]) as bank:np.testing.assert_array_equal(bank['training_source_id'],train.id);np.testing.assert_array_equal(bank['validation_source_id'],val.id);np.testing.assert_array_equal(bank['training_truth'],y);np.testing.assert_array_equal(bank['validation_truth'],truth);logp=bank['training_log_probabilities'];assignment=bank['fold_assignment']
        folder=ARTIFACTS/'benchmarks'/STUDY/role;folder.mkdir(parents=True,exist_ok=True);ref=read_json(ARTIFACTS/'runs'/plan['teacher_ids'][role]/'run.json');teacher=joblib.load(ref['model_path']);weights=(len(y)/(10*np.bincount(y,minlength=10)[y]))**.25;weights/=weights.mean()
        for variant,include_history in [('current_probability115',False),('joint167',True)]:
            marker=folder/(variant+'_fit.json');assert not marker.exists(),'No silent retry.';built=training_frame(train,schema['features'],logp,assignment,include_history);prep=make_preprocessor(built);x=prep.fit_transform(built).astype(np.float32);info=dict(status='running',plan_sha256=sha256(PLAN),source_id=train.id.to_numpy().tolist(),input_sha256=digest(x),target_sha256=digest(y),weight_sha256=digest(weights),feature_columns=list(built),started_at=now());write_json(marker,info);progress('training_joint_context',outer=role,variant=variant,completed_recipes=len(records));start=time.perf_counter();estimator=make_estimator('lightgbm',42,plan['params']).fit(x,y,sample_weight=weights);seconds=time.perf_counter()-start;write_json(marker,{**info,'status':'complete','seconds':seconds,'finished_at':now()})
            for mix in plan['mixes']:
                identity=f'sequence_joint-v1-{role}-{variant}-m{mix}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();sources=plan['source_models'][role];model=JointContextBundle(estimator,prep,sources['paths'],sources['sha256'],teacher,include_history,mix,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),requires_ordered_batch=True,context_window=16,input_order='submittedfileorder,notverifiedcapturetime',experimental_context_explanation_pending=True));sorted_p=model.predict_proba(ordered[schema['features']]);p=np.empty_like(sorted_p);p[order]=sorted_p;weight_path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,weight_path,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
                frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='causal_current_probability_history',status='complete',evaluation='ordered_file_'+role,development_role=role,variant=variant,mix=mix,seed=42,raw_feature_count=42,feature_count=x.shape[1],train_rows=len(train),evaluation_rows=len(val),train_seconds=seconds,metrics=evaluate(truth,p,CLASSES),model_path=str(weight_path),model_sha256=sha256(weight_path),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),ordered_context_protocol=True,official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
                if include_history and mix==1:
                    perm=np.random.default_rng(2026).permutation(len(val));p=model.predict_proba(val.iloc[perm][schema['features']]);diagnostics.append(dict(role=role,kind='fixed2026permutedjoint',metrics=evaluate(truth[perm],p,CLASSES)))
    weak=lambda m:float(np.mean([m['per_class'][i]['f1'] for i in [1,2,3,5]]));ranking=[]
    for mix in plan['mixes']:
        tracks=[];conditions=[]
        for role in ROLES:
            row=next(r for r in records if r['development_role']==role and r['variant']=='joint167' and r['mix']==mix);control=next(r for r in records if r['development_role']==role and r['variant']=='current_probability115' and r['mix']==mix);ref=read_json(ARTIFACTS/'runs'/plan['teacher_ids'][role]/'run.json');macro=row['metrics']['macro_f1'];delta=macro-control['metrics']['macro_f1'];wd=weak(row['metrics'])-weak(ref['metrics']);conditions.append(delta>=(.003 if role!='group_validation' else -.005))
            if role!='group_validation':conditions.extend([macro>=(.703812092334834 if role=='validation' else .6551897872131603),wd>=(-.005 if role=='validation' else .02)])
            tracks.append(dict(role=role,macro_f1=macro,delta_macro_f1=delta,weak_delta_vs_teacher=wd))
        ranking.append(dict(mix=mix,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=12,new_fixed_meta_fits=6,new_source_fits=0,ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],diagnostics=diagnostics,run_ids=[r['id'] for r in records],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False));progress('complete',completed_recipes=len(records))

"""Fixed fusion of verified probability-context and new raw-context models."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil
import joblib,numpy as np,pandas as pd,psutil
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='sequence_raw_fusion_focus';STUDY='sequence-unsw-raw-fusion-v1';PLAN=RESEARCH/(NAME+'_plan.json');ROLES=['validation','group_validation','order_validation']
TEACHERS={'validation':'sequence_causal-v1-validation-causal16-w0.5-42','group_validation':'sequence_confirm-v1-group42-causal16-42','order_validation':'sequence_causal-v1-order_validation-causal16-w0.5-42'}
def now():return datetime.now(timezone.utc).isoformat()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)

@dataclass
class CausalRawFusionBundle:
    teacher:object
    raw_model:object
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def predict_proba(self,frame):return (1-self.mix)*self.teacher.predict_proba(frame[self.raw_features])+self.mix*self.raw_model.predict_proba(frame[self.raw_features])

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for r,d in plan['source_sha256'].items():assert sha256(ROOT/r)==d
        return plan
    assert read_json(RESEARCH/'sequence_raw_feature_focus_validation.json')['passed']
    for name in ['sequence_causal_focus_validation.json','sequence_confirmation_validation.json']:assert read_json(RESEARCH/name)['passed']
    paths=[Path(__file__),ROOT/'flowscope/sequence_raw_fusion_runner.py',ROOT/'scripts/run_sequence_raw_fusion_guard.py',ROOT/'scripts/verify_sequence_raw_fusion_focus.py',ROOT/'flowscope/sequence_raw_feature_focus.py',ROOT/'flowscope/sequence_context.py',ROOT/'flowscope/sequence_confirmation.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py'];inputs={};students={}
    for role in ROLES:
        students[role]={variant:f'sequence_raw-v1-{role}-{variant}-m1.0-42' for variant in ['own55','causal107']}
        for identity in [TEACHERS[role],*students[role].values()]:
            p=ARTIFACTS/'runs'/identity/'run.json';row=read_json(p)
            for f in [p,Path(row['model_path']),Path(row['prediction_path'])]:inputs[str(f)]=sha256(f)
    for name in ['sequence_raw_feature_focus_validation.json','sequence_causal_focus_validation.json','sequence_confirmation_validation.json']:inputs[str(RESEARCH/name)]=sha256(RESEARCH/name)
    plan=dict(study=STUDY,roles=ROLES,teacher_ids=TEACHERS,raw_ids=students,mixes=[.25,.5],variants=['own55','causal107'],development_recipes=12,new_model_fits=0,
        hypothesis='RawcontextimprovesorderMacroto.65219andweakF1by.09409butrandom.68026missesthepreservedabsolute.70112gate. Testcomplementaritywiththealreadyverifiedstrongerprobability-contextteacher. Oldfailedgateremainsfailed.',
        fitting='None. Reusefrozenfulloutermodels. Eachcandidatehasmatchedown55controlusingidenticalteacherandmix. Noadditionalweights,thresholds,normalizersorhyperparameterfitting.',
        protocol='Sameordered_file_*submittedrowsequence;bothteachersandcausal107require16precedingrecords. NoID,label,timestamporotherfutureinput. Pointwise720countand58officialrecordsunchanged.',
        promotion='Foronefixedmix:randomANDorderMacro>=matchedown55fusion+.003andweak4meanF1>=control+.01;random>=.703812092334834(teacher42+.001);order>=.6182520064642509;group>=matchedcontrol-.005.Then separate3seedconfirmation,training/protocolfreezeandindependentaudit;noautomatictestscoring.',
        budget='12fixeddevelopmentrecords;0newmodel/boostingfits;4threads,22GiB,20minutes. Earlierbudgetsandfailurespreserved.',
        exposure='Post720pointwiserecipesand12raworderedrecipes;raworderedfailedrandomabsolutegateisdisclosed.',source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,declared_at=now(),new_official_test_evaluations=0,sota_claim_allowed=False)
    snap=RESEARCH/'code_snapshots/sequence-raw-fusion-v1-20261108'
    for r,d in plan['source_sha256'].items():
        dest=snap/r;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/r,dest)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[]
    for f,d in plan['input_sha256'].items():assert sha256(f)==d
    for role in ROLES:
        train,val,schema=load_development(role);truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();order=np.argsort(val.id.to_numpy(),kind='stable');ordered=val.iloc[order];teacher_record=read_json(ARTIFACTS/'runs'/plan['teacher_ids'][role]/'run.json');teacher=joblib.load(teacher_record['model_path'])
        for variant in plan['variants']:
            raw_record=read_json(ARTIFACTS/'runs'/plan['raw_ids'][role][variant]/'run.json');raw_model=joblib.load(raw_record['model_path'])
            for mix in plan['mixes']:
                identity=f'sequence_raw_fusion-v1-{role}-{variant}-m{mix}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();model=CausalRawFusionBundle(teacher,raw_model,mix,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),requires_ordered_batch=True,context_window=16,input_order='submitted file order, not verified capture time',experimental_context_explanation_pending=True));start=time.perf_counter();sorted_p=model.predict_proba(ordered[schema['features']]);inference=time.perf_counter()-start;p=np.empty_like(sorted_p);p[order]=sorted_p;weights=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,weights,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
                frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='causal_probability_raw_fusion',status='complete',evaluation='ordered_file_'+role,development_role=role,variant=variant,mix=mix,seed=42,raw_feature_count=42,feature_count=107 if variant=='causal107' else 55,train_rows=len(train),evaluation_rows=len(val),train_seconds=0,inference_seconds=inference,metrics=evaluate(truth,p,CLASSES),model_path=str(weights),model_sha256=sha256(weights),prediction_path=str(pred),prediction_sha256=sha256(pred),source_run_ids=[teacher_record['id'],raw_record['id']],plan_sha256=sha256(PLAN),ordered_context_protocol=True,official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    weak=lambda r:float(np.mean([r['metrics']['per_class'][i]['f1'] for i in [1,2,3,5]]));ranking=[]
    for mix in plan['mixes']:
        conditions=[];tracks=[]
        for role in ROLES:
            row=next(r for r in records if r['development_role']==role and r['variant']=='causal107' and r['mix']==mix);control=next(r for r in records if r['development_role']==role and r['variant']=='own55' and r['mix']==mix);delta=row['metrics']['macro_f1']-control['metrics']['macro_f1'];wd=weak(row)-weak(control);conditions.append(delta>=(.003 if role!='group_validation' else -.005))
            if role!='group_validation':conditions.extend([wd>=.01,row['metrics']['macro_f1']>=(.703812092334834 if role=='validation' else .6182520064642509)])
            tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_delta_f1=wd))
        ranking.append(dict(mix=mix,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=12,new_model_fits=0,ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],run_ids=[r['id'] for r in records],comparison_scope='separateorderedfileprotocol',freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False));progress('complete',completed_recipes=len(records))

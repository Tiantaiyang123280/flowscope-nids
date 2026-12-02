"""Train six-feature conditional experts for the same four predeclared weak classes."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil
import joblib,numpy as np,pandas as pd,psutil
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .metrics import evaluate
from .compact_feature_focus import representation
from .tabm_embedding_focus import prevent_test_files

NAME='weak_compact_weight075_focus';STUDY='unsw-weak-compact-weight075-v1';PLAN=RESEARCH/(NAME+'_plan.json');FOLDER=ARTIFACTS/'benchmarks'/STUDY
ROLES=['validation','group_validation','order_validation'];WEAK=[1,2,3,5];COLUMNS=['sbytes','smean','dbytes','service','sttl','ct_srv_dst']
def now():return datetime.now(timezone.utc).isoformat()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)

@dataclass
class WeakCompactExpertBundle:
    base:object
    expert:object
    imputer:object
    mix:float
    raw_features:list
    expert_columns:list=field(default_factory=lambda:COLUMNS.copy())
    group_indices:list=field(default_factory=lambda:WEAK.copy())
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def predict_proba(self,frame):
        p=self.base.predict_proba(frame[self.raw_features]).copy()
        if not len(frame):return p
        q=self.expert.predict_proba(self.imputer.transform(representation(frame,self.expert_columns)))
        np.testing.assert_array_equal(self.expert.classes_,self.group_indices)
        group=np.asarray(self.group_indices);old=p[:,group].copy()
        p[:,group]=(1-self.mix)*old+self.mix*old.sum(1,keepdims=True)*q
        return p

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for path,digest in plan['source_sha256'].items():assert sha256(ROOT/path)==digest
        return plan
    assert read_json(RESEARCH/'weak_hierarchy_confirmation_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/weak_compact_weight075_runner.py',ROOT/'scripts/run_weak_compact_weight075_guard.py',ROOT/'scripts/verify_weak_compact_weight075_focus.py',ROOT/'flowscope/compact_feature_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py']
    refs={r:f'weak_hierarchy_refine-v1-{r}-geometric-w0.65-42' for r in ROLES};inputs={}
    for identity in refs.values():
        p=ARTIFACTS/'runs'/identity/'run.json';r=read_json(p);inputs[str(p)]=sha256(p);inputs[r['model_path']]=sha256(r['model_path']);inputs[r['prediction_path']]=sha256(r['prediction_path'])
    plan=dict(study=STUDY,roles=ROLES,seed=42,reference_ids=refs,input_sha256=inputs,expert_columns=COLUMNS,weak_indices=WEAK,weak_classes=[CLASSES[i] for i in WEAK],families=['random_forest','extra_trees'],mixes=[.25,.5,1.],development_recipes=18,new_expert_fits=6,
        forest_params=dict(n_estimators=300,max_features=.8,min_samples_leaf=1,n_jobs=4,random_state=42),sample_weight_power=.75,
        training='OnlyoutertrainingAnalysis/Backdoor/DoS/Fuzzers;6featuresfromexternalspecifiedcompactset;serviceisindicatorservice==dash;medianfitonlyweaktrainingrows. Weightsinverseweakclassfrequencyexponent.75 normalizedmean1. Noearlystopping,noforestparametersearch.',
        inference='Pointwise42rawinput;fixedreferencepredicts10classes;only4weakclassconditionalprobabilitiesredistributed;theircombinedmassandallother6classesunchanged. NoID,label,sequence,externalcontext.',
        promotion='Relative to weak-only geometric.65 seed42 reference:orderMacro>=+.003;random/group>=-.005;weak4meanF1>=+.003 onrandomANDorder.Then separate3seedconfirmation;noautomatictestscoring.',
        budget='6fixedforestfits,18metrics;4threads,22GiB,1hour;0newboostingtrials',prior_official_metric_records=58,exposure='Postround3development;previousaggregateresultsknown;weak4andpromotiongatesretained. Testfilesblocked.',source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    snapshot=RESEARCH/'code_snapshots/weak-compact-weight075-v1-20261108'
    for relative,digest in plan['source_sha256'].items():
        dest=snapshot/relative;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/relative,dest)
    write_json(snapshot/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[]
    for path,digest in plan['input_sha256'].items():assert sha256(path)==digest
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();mask=np.isin(y,WEAK)
        imputer=SimpleImputer(strategy='median',keep_empty_features=True);x=imputer.fit_transform(representation(train.loc[mask],COLUMNS));target=y[mask]
        counts=np.bincount(target,minlength=10);weights=(len(target)/(4*counts[target]))**.75;weights/=weights.mean()
        reference=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');base=joblib.load(reference['model_path']);p=base.predict_proba(val[schema['features']]);group=np.asarray(WEAK);before=p[:,group].copy();folder=FOLDER/role;folder.mkdir(parents=True,exist_ok=True)
        for family in plan['families']:
            marker=folder/(family+'_attempt.json');assert not marker.exists(),'Preserveexistingforestfitattempts;nosilentretry.'
            contract=dict(status='running',started_at=now(),plan_sha256=sha256(PLAN),source_id=train.id.to_numpy()[mask].tolist(),input_sha256=__import__('hashlib').sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),target_sha256=__import__('hashlib').sha256(target.tobytes()).hexdigest(),weight_sha256=__import__('hashlib').sha256(weights.tobytes()).hexdigest())
            write_json(marker,contract);progress('training_compact_weak_expert',outer=role,family=family,expert_training_rows=len(target),completed_recipes=len(records));start=time.perf_counter()
            cls=RandomForestClassifier if family=='random_forest' else ExtraTreesClassifier;expert=cls(**plan['forest_params']).fit(x,target,sample_weight=weights);seconds=time.perf_counter()-start
            write_json(marker,{**contract,'status':'complete','finished_at':now(),'fit_seconds':seconds});q=expert.predict_proba(imputer.transform(representation(val,COLUMNS)))
            for mix in plan['mixes']:
                probability=p.copy();probability[:,group]=(1-mix)*before+mix*before.sum(1,keepdims=True)*q;identity=f'weak_compact_weight075-v1-{role}-{family}-m{mix}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists()
                bundle=WeakCompactExpertBundle(base,expert,imputer,mix,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),fit_scope='four_weak_classes_in_outer_training_only',pointwise_input_contract=True))
                path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(bundle,path,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=probability.argmax(1),confidence=probability.max(1)))
                for i,c in enumerate(CLASSES):frame['p_'+c]=probability[:,i]
                frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='weak_compact_conditional_expert',status='complete',evaluation=role,seed=42,family=family,mix=mix,train_rows=len(train),expert_train_rows=len(target),evaluation_rows=len(val),raw_feature_count=42,feature_count=6,metrics=evaluate(truth,probability,CLASSES),train_seconds=seconds,model_path=str(path),model_sha256=sha256(path),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now())
                write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    weak=lambda r:float(np.mean([r['metrics']['per_class'][i]['f1'] for i in WEAK]));ranking=[]
    for family in plan['families']:
        for mix in plan['mixes']:
            checks=[];tracks=[]
            for role in ROLES:
                r=next(r for r in records if r['family']==family and r['mix']==mix and r['evaluation']==role);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');delta=r['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(r)-weak(ref);checks.append(delta>=(.003 if role=='order_validation' else -.005))
                if role!='group_validation':checks.append(wd>=.003)
                tracks.append(dict(role=role,macro_f1=r['metrics']['macro_f1'],delta_macro_f1=delta,weak_delta_f1=wd))
            ranking.append(dict(family=family,mix=mix,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(checks))))
    result=dict(status='complete',study=STUDY,development_recipes=18,new_expert_fits=6,run_ids=[r['id'] for r in records],ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',completed_recipes=len(records))

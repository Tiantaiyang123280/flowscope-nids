"""Train-only balanced mutual-information selection for conditional weak experts."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil,hashlib
import joblib,numpy as np,pandas as pd,psutil
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesClassifier
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,CATEGORICAL,load_development
from .modeling import features
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='weak_feature_focus';STUDY='unsw-weak-feature-v1';PLAN=RESEARCH/(NAME+'_plan.json')
ROLES=['validation','group_validation','order_validation'];WEAK=[1,2,3,5];MASKS=['full55','balanced_mi12']
def now():return datetime.now(timezone.utc).isoformat()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)

def discrete(frame):
    result={}
    for c in frame:
        if c in CATEGORICAL:result[c]=np.unique(frame[c].fillna('__MISSING__').astype(str).to_numpy(),return_inverse=True)[1]
        else:
            v=pd.to_numeric(frame[c],errors='coerce').replace([np.inf,-np.inf],np.nan).to_numpy(float);finite=v[np.isfinite(v)];edges=np.unique(np.quantile(finite,np.linspace(0,1,33)))[1:-1] if len(finite) else np.array([]);codes=np.zeros(len(v),dtype=int);valid=np.isfinite(v);codes[valid]=np.searchsorted(edges,v[valid],side='right')+1;result[c]=codes
    return result

def information(a,b,w):
    _,a=np.unique(a,return_inverse=True);_,b=np.unique(b,return_inverse=True);table=np.bincount(a*(b.max()+1)+b,weights=w,minlength=(a.max()+1)*(b.max()+1)).reshape(a.max()+1,b.max()+1);joint=table/table.sum();pa=joint.sum(1);pb=joint.sum(0);den=pa[:,None]*pb[None,:];use=joint>0
    mi=float(np.sum(joint[use]*np.log(joint[use]/den[use])));ha=float(-sum(pa[pa>0]*np.log(pa[pa>0])));hb=float(-sum(pb[pb>0]*np.log(pb[pb>0])));return mi,ha,hb

def select(frame,y):
    encoded=discrete(frame);counts=np.bincount(y,minlength=10);w=1/counts[y];w/=w.mean();scores={c:information(a,y,w)[0] for c,a in encoded.items()};ranking=sorted(scores,key=lambda c:(-scores[c],c));selected=[];rejected=[]
    for c in ranking:
        if len(selected)==12:break
        redundant=[]
        for prior in selected:
            mi,ha,hb=information(encoded[c],encoded[prior],w)
            if min(ha,hb)>0 and mi/min(ha,hb)>.95:redundant.append(prior)
        if redundant:rejected.append(dict(feature=c,with_features=redundant))
        else:selected.append(c)
    assert len(selected)==12
    return selected,dict(scores=scores,ranking=ranking,rejected=rejected,selected=selected,quantile_bins=32,redundancy_threshold=.95)

def preprocessing(frame):
    cats=[c for c in frame if c in CATEGORICAL];nums=[c for c in frame if c not in cats]
    return ColumnTransformer([('num',SimpleImputer(strategy='median',keep_empty_features=True),nums),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float64),cats)],verbose_feature_names_out=True)

@dataclass
class SelectedWeakBundle:
    base:object
    expert:object
    preprocessor:object
    selected:list
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def predict_proba(self,frame):
        p=self.base.predict_proba(frame[self.raw_features]).copy()
        if not len(frame):return p
        built=features(frame,self.raw_features,True)[self.selected];q=self.expert.predict_proba(self.preprocessor.transform(built));np.testing.assert_array_equal(self.expert.classes_,WEAK);old=p[:,WEAK].copy();p[:,WEAK]=(1-self.mix)*old+self.mix*old.sum(1,keepdims=True)*q;return p

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for relative,d in plan['source_sha256'].items():assert sha256(ROOT/relative)==d
        return plan
    assert read_json(RESEARCH/'weak_compact_oof_focus_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/weak_feature_runner.py',ROOT/'scripts/run_weak_feature_guard.py',ROOT/'scripts/verify_weak_feature_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py']
    refs={r:f'weak_hierarchy_refine-v1-{r}-geometric-w0.65-42' for r in ROLES};inputs={}
    for identity in refs.values():
        p=ARTIFACTS/'runs'/identity/'run.json';record=read_json(p)
        for f in [p,Path(record['model_path']),Path(record['prediction_path'])]:inputs[str(f)]=sha256(f)
    for f in ['weak_compact_error_diagnosis.json','weak_compact_oof_focus_validation.json']:inputs[str(RESEARCH/f)]=sha256(RESEARCH/f)
    plan=dict(study=STUDY,roles=ROLES,seed=42,reference_ids=refs,masks=MASKS,mixes=[.25,.5,1.],weak_indices=WEAK,development_recipes=18,new_expert_fits=6,
        forest_params=dict(n_estimators=300,max_features=.8,min_samples_leaf=2,n_jobs=4,random_state=42),sample_weight_power=.5,
        hypothesis='Compact6featuresandstrongerweightpowersdidnotimproverandomweakF1. Replaceexternalsubsetwithweak-class-onlybalancedMIselection;retainfull55controlanduseonehotnominalfeatures. Noadditionalweightorparametergrid.',
        selection='Onlyoutertrainingweak4rows. Numeric32quantilebinsfitonthatsubset;categoricalsfullsymbols. Uniformclasspriorweightedmutualinformation. Rankdescendingwithlexicalties;greedilyrejectMI/min(entropy)>.95againstpreviousselected;take12logicalfeatures. Nooutervalidationselection.',
        preprocessing='Sameweaktrainingrows:medianfornumeric,onehotunknownignoredfornominal. Full55controlusesall42raw+13existingphysicalderivedfeatures. Classfrequency^.5sampleweightsnormalizedmean1. ExtraTrees300,minleaf2,features.8fixed.',
        promotion='Unchanged:orderMacro>=reference+.003;random/group>=reference-.005;weak4meanF1>=reference+.003onrandomANDorder.Then separate3seedconfirmation;noautomatictestscoring.',
        budget='6fixedExtraTreesfits,18metricrecords;4threads,22GiB,1hour. Zeroadditionalboostingtrials.',
        prior_verified_development_recipes=675,prior_official_metric_records=58,exposure='Postround3and66compactdevelopmentrecipes. Earlierfailedgatesandallattemptspreserved.',
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,declared_at=now(),new_official_test_evaluations=0,sota_claim_allowed=False)
    snap=RESEARCH/'code_snapshots/weak-feature-v1-20261108'
    for relative,d in plan['source_sha256'].items():
        dest=snap/relative;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/relative,dest)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[]
    for f,d in plan['input_sha256'].items():assert sha256(f)==d
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();subset=np.isin(y,WEAK);target=y[subset];built=features(train.loc[subset],schema['features'],True);selected,detail=select(built,target);folder=ARTIFACTS/'benchmarks'/STUDY/role;folder.mkdir(parents=True,exist_ok=True);write_json(folder/'selection.json',detail)
        weights=(len(target)/(4*np.bincount(target,minlength=10)[target]))**.5;weights/=weights.mean();ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');base=joblib.load(ref['model_path'])
        for mask in MASKS:
            columns=list(built) if mask=='full55' else selected;prep=preprocessing(built[columns]);x=prep.fit_transform(built[columns]);marker=folder/(mask+'_fit.json');assert not marker.exists(),'No silent retry of existing expert attempts.'
            info=dict(status='running',started_at=now(),plan_sha256=sha256(PLAN),source_id=train.id.to_numpy()[subset].tolist(),selected=columns,input_sha256=digest(x),target_sha256=digest(target),weight_sha256=digest(weights));write_json(marker,info);progress('training_selected_weak_expert',outer=role,mask=mask,logical_features=len(columns),encoded_features=x.shape[1],completed_recipes=len(records));start=time.perf_counter();expert=ExtraTreesClassifier(**plan['forest_params']).fit(x,target,sample_weight=weights);seconds=time.perf_counter()-start;write_json(marker,{**info,'status':'complete','fit_seconds':seconds,'finished_at':now()})
            for mix in plan['mixes']:
                identity=f'weak_feature-v1-{role}-{mask}-m{mix}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();model=SelectedWeakBundle(base,expert,prep,columns,mix,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),fit_scope='outer_training_weak4_only',pointwise_input_contract=True));p=model.predict_proba(val[schema['features']]);weights_path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,weights_path,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
                frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='weak_selected_features',status='complete',evaluation=role,seed=42,mask=mask,mix=mix,selected_features=columns,feature_count=len(columns),encoded_feature_count=x.shape[1],raw_feature_count=42,train_rows=len(train),expert_train_rows=len(target),evaluation_rows=len(val),metrics=evaluate(truth,p,CLASSES),train_seconds=seconds,model_path=str(weights_path),model_sha256=sha256(weights_path),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    ranking=[];weak=lambda r:float(np.mean([r['metrics']['per_class'][i]['f1'] for i in WEAK]))
    for mask in MASKS:
        for mix in plan['mixes']:
            tracks=[];conditions=[]
            for role in ROLES:
                r=next(r for r in records if r['evaluation']==role and r['mask']==mask and r['mix']==mix);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');delta=r['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(r)-weak(ref);conditions.append(delta>=(.003 if role=='order_validation' else -.005))
                if role!='group_validation':conditions.append(wd>=.003)
                tracks.append(dict(role=role,macro_f1=r['metrics']['macro_f1'],delta_macro_f1=delta,weak_delta_f1=wd))
            ranking.append(dict(mask=mask,mix=mix,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=18,new_expert_fits=6,run_ids=[r['id'] for r in records],ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False));progress('complete',completed_recipes=len(records))

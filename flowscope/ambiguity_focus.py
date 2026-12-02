"""Conflict-filtered conditional experts with exact training-conflict fallback."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from .confusion_focus import SOURCES, canonical
from .data import CLASSES, load_development
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .modeling import load_bundle, make_estimator
from .paths import ARTIFACTS, RESEARCH, resolve_record_path
from .signature_posterior import SignatureIndex

PLAN=RESEARCH/'ambiguity_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-ambiguity-focus-v1'
GROUP=['Analysis','Backdoor','DoS','Exploits']


@dataclass
class AmbiguityExpert:
    preprocessor:object
    estimator:object
    raw_features:list
    selected:object=None
    engineered:bool=True

    def predict_proba(self,frame):
        from .modeling import features
        built=features(frame,self.raw_features,self.engineered)
        if self.selected:built=built[self.selected]
        return self.estimator.predict_proba(self.preprocessor.transform(built).astype(np.float32))


@dataclass
class AmbiguityFocusBundle:
    base_path:str
    base_sha256:str
    expert_path:str
    expert_sha256:str
    conflicts_path:str
    conflicts_sha256:str
    fallback:bool
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if k not in ['_base','_expert','_conflicts']}

    def predict_proba(self,frame):
        if not hasattr(self,'_base'):
            for p,checksum in [(self.base_path,self.base_sha256),(self.expert_path,self.expert_sha256),(self.conflicts_path,self.conflicts_sha256)]:
                if sha256(resolve_record_path(p))!=checksum:raise ValueError('Ambiguity expert dependency changed')
            self._base=load_bundle(self.base_path);self._expert=joblib.load(resolve_record_path(self.expert_path))
            self._conflicts=joblib.load(resolve_record_path(self.conflicts_path))
        p=self._base.predict_proba(frame);q=self._expert.predict_proba(frame)
        use=np.ones(len(frame),dtype=bool)
        if self.fallback:use=~self._conflicts.query(frame,2,0)[1]
        group=[CLASSES.index(c) for c in GROUP]
        original=p[:,group].copy();mass=original.sum(axis=1,keepdims=True)
        updated=(1-self.mix)*original+self.mix*mass*q
        p[np.ix_(use,group)]=updated[use]
        return p


def run():
    start=time.perf_counter()
    sources={t:read_json(ARTIFACTS/'runs'/i/'run.json') for t,i in SOURCES.items()}
    plan={'study':'unsw-ambiguity-focus-v1','source_run_ids':SOURCES,
        'source_model_sha256':{t:sha256(resolve_record_path(r['model_path'])) for t,r in sources.items()},
        'tracks':list(SOURCES),'expert_group':GROUP,'keep_conflicting_training_groups':[True,False],
        'fixed_expert_architecture':'Reuse four-class conditional expert:300 trees,31 leaves,min_child15,original source learning rate/other parameters',
        'class_weight_power':.5,'fallback':[False,True],'mixes':[.25,.5,1.],
        'training_filter':'Fit labels only from current-track training; pure mode removes groups with more than one label across all42 inputs',
        'fallback_gate':'Exact42-feature matching to training-only conflicting weak-label groups; hash and actual-value equality both checked',
        'preprocessing':'Existing full current-track training-only preprocessor; no fit on validation inputs',
        'expert_fits':6,'development_recipes':36,'new_boosting_hyperparameter_search_trials':0,
        'promotion':'Random Macro-F1>=.6795111418637143, order gain>=.005, group gain>=-.002; both Analysis/Backdoor F1>=registered reference',
        'official_test_opened_in_this_campaign':False,'first_official_test_previously_opened':True,
        'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Ambiguity expert plan changed')
    else:write_json(PLAN,plan)
    rows=[]
    for track,source in sources.items():
        train,val,schema=load_development(track)
        built=canonical(train,schema['features']);hashes=pd.util.hash_pandas_object(built,index=False).to_numpy()
        if built.assign(_key=hashes).drop_duplicates()._key.duplicated().any():raise ValueError('Training feature hash collision')
        label_count=pd.DataFrame({'key':hashes,'label':train.attack_cat.to_numpy()}).groupby('key').label.nunique()
        conflict_keys=label_count.index[label_count>1].to_numpy();conflict=np.isin(hashes,conflict_keys)
        index=SignatureIndex.fit(train,schema['features'])
        mixed=(index.counts>0).sum(axis=1)>1
        index.keys=index.keys[mixed];index.counts=index.counts[mixed];index.feature_rows=index.feature_rows.loc[mixed].reset_index(drop=True)
        folder=STUDY/track;folder.mkdir(parents=True,exist_ok=True)
        conflicts_path=folder/'conflicts.joblib'
        if conflicts_path.exists():
            previous=joblib.load(conflicts_path)
            np.testing.assert_array_equal(previous.keys,index.keys);np.testing.assert_array_equal(previous.counts,index.counts)
            pd.testing.assert_frame_equal(previous.feature_rows,index.feature_rows)
        else:joblib.dump(index,conflicts_path,compress=3)
        base=load_bundle(source['model_path'])
        yval=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        cached=pd.read_parquet(resolve_record_path(source['prediction_path']))
        np.testing.assert_array_equal(cached.source_id,val.id);np.testing.assert_array_equal(cached.truth,yval)
        base_p=cached[['p_'+c for c in CLASSES]].to_numpy();group=[CLASSES.index(c) for c in GROUP]
        known_conflict=index.query(val,2,0)[1]
        if track=='group_validation' and known_conflict.any():raise ValueError('Group validation intersects training conflict signatures')
        for keep in plan['keep_conflicting_training_groups']:
            selected=train.attack_cat.isin(GROUP).to_numpy() & (np.ones(len(train),dtype=bool) if keep else ~conflict)
            subset=train.iloc[np.flatnonzero(selected)];y=subset.attack_cat.map({c:i for i,c in enumerate(GROUP)}).to_numpy()
            counts=np.bincount(y,minlength=4)
            if (counts==0).any():raise ValueError('Conflict filtering removed a target class')
            expert_path=folder/f'expert-keep{keep}.joblib';state_path=folder/f'fit-keep{keep}.json'
            state=read_json(state_path)
            if state and state.get('status')=='complete':
                if state['plan_sha256']!=sha256(PLAN) or state['model_sha256']!=sha256(expert_path):raise ValueError('Cached ambiguity expert changed')
                expert=joblib.load(expert_path)
            else:
                write_json(RESEARCH/'ambiguity_focus_progress.json',{'status':'training_conflict_filtered_expert','track':track,
                    'keep_conflicts':keep,'training_rows':len(subset),'class_counts':counts,'completed_recipes':len(rows),'total_recipes':36})
                estimator=make_estimator('lightgbm',42,{**source.get('params',{}),'n_estimators':300,'num_leaves':31,'min_child_samples':15,'n_jobs':4})
                weights=(len(y)/(4*counts))**.5;fit_start=time.perf_counter()
                estimator.fit(base.transform(subset),y,sample_weight=weights[y]/weights[y].mean())
                expert=AmbiguityExpert(base.preprocessor,estimator,schema['features'],base.selected,base.engineered)
                joblib.dump(expert,expert_path,compress=3)
                write_json(state_path,{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(expert_path),
                    'keep_conflicting_groups':keep,'train_rows':len(subset),'class_counts':counts,
                    'train_seconds':time.perf_counter()-fit_start,'conflicting_training_rows_removed':int((train.attack_cat.isin(GROUP).to_numpy() & conflict).sum()) if not keep else 0})
            q=expert.predict_proba(val)
            for fallback in plan['fallback']:
                use=~known_conflict if fallback else np.ones(len(val),dtype=bool)
                for mix in plan['mixes']:
                    run_id=f'ambiguity_focus-v1-{track}-keep{keep}-backoff{fallback}-m{mix}-42';destination=ARTIFACTS/'runs'/run_id/'run.json'
                    old=read_json(destination)
                    if old and old.get('status')=='complete':
                        if old['plan_sha256']!=sha256(PLAN):raise ValueError('Saved ambiguity recipe plan changed')
                        for p,checksum in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                            if sha256(resolve_record_path(p))!=checksum:raise ValueError('Saved ambiguity artifact changed')
                        rows.append(old);continue
                    p=base_p.copy();original=p[:,group].copy();mass=original.sum(axis=1,keepdims=True)
                    updated=(1-mix)*original+mix*mass*q;p[np.ix_(use,group)]=updated[use]
                    bundle=AmbiguityFocusBundle(source['model_path'],plan['source_model_sha256'][track],str(expert_path),sha256(expert_path),
                        str(conflicts_path),sha256(conflicts_path),fallback,mix,schema['features'],metadata={'evaluation':track,'plan_sha256':sha256(PLAN)})
                    model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_path,compress=3)
                    np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:131]),p[:131],atol=2e-7,rtol=0)
                    pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':yval,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
                    for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
                    prediction_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(prediction_path,index=False)
                    r={'id':run_id,'model':'conflict_filtered_expert','study':plan['study'],'status':'complete','evaluation':track,'seed':42,
                        'keep_conflicting_groups':keep,'fallback':fallback,'mix':mix,'known_conflict_validation_rows':int(known_conflict.sum()),
                        'metrics':evaluate(yval,p,CLASSES),'plan_sha256':sha256(PLAN),'model_path':str(model_path),'model_sha256':sha256(model_path),
                        'model_bytes':model_path.stat().st_size,'prediction_path':str(prediction_path),'prediction_sha256':sha256(prediction_path),
                        'source_run_ids':[source['id']],'raw_feature_count':42,'feature_count':source['feature_count'],'engineered':True,
                        'train_rows':len(train),'expert_train_rows':len(subset),'evaluation_rows':len(val),'official_test_opened_in_this_campaign':False,
                        'sota_status':'not_verified','started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),
                        'reproduction':'python -m flowscope.ambiguity_focus'}
                    write_json(destination,r);rows.append(r)
                    print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    best={t:max((r for r in rows if r['evaluation']==t),key=lambda r:r['metrics']['macro_f1']) for t in SOURCES}
    result={'status':'complete','development_recipes':len(rows),'best_per_track':{t:{'id':r['id'],'macro_f1':r['metrics']['macro_f1']} for t,r in best.items()},
        'plan_sha256':sha256(PLAN),'elapsed_seconds':time.perf_counter()-start,'official_test_opened_in_this_campaign':False}
    write_json(RESEARCH/'ambiguity_focus_development.json',result)
    write_json(RESEARCH/'ambiguity_focus_progress.json',{'status':'complete','development_recipes':len(rows)})
    return result


if __name__=='__main__':import_module('flowscope.ambiguity_focus').run()

"""Feature-only routing between row-OOF and group-purged nonlinear heads."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from .confusion_focus import canonical
from .data import CLASSES,load_development
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import load_bundle
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'membership_router_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-membership-router-focus-v1'
STANDARD={'validation':'nonlinear_stack_focus-v1-validation-raw_scores-m1.0-42','group_validation':'nonlinear_group_probe-v1-group_validation-stack-42'}
PURGED={'validation':'purged_nonlinear_focus-v1-validation-m0.5-42','group_validation':'purged_nonlinear_focus-v1-group_validation-m0.5-42'}


@dataclass
class FeatureMembership:
    raw_features:list
    keys:np.ndarray
    feature_rows:pd.DataFrame

    @classmethod
    def fit(cls,frame,raw):
        if not len(frame):raise ValueError('Membership requires fitting features')
        built=canonical(frame,raw);keys=pd.util.hash_pandas_object(built,index=False).to_numpy();all_rows=built.assign(_key=keys)
        if all_rows.drop_duplicates()._key.duplicated().any():raise ValueError('Training feature hash collision')
        unique=all_rows.drop_duplicates('_key').sort_values('_key');return cls(raw,unique._key.to_numpy(),unique.drop(columns='_key').reset_index(drop=True))

    def query(self,frame):
        built=canonical(frame,self.raw_features);keys=pd.util.hash_pandas_object(built,index=False).to_numpy();positions=np.searchsorted(self.keys,keys);matched=positions<len(self.keys)
        indices=np.flatnonzero(matched)
        if len(indices):matched[indices]=self.keys[positions[indices]]==keys[indices]
        indices=np.flatnonzero(matched)
        if len(indices):
            left=built.iloc[indices].reset_index(drop=True);right=self.feature_rows.iloc[positions[indices]].reset_index(drop=True)
            matched[indices]=(left.eq(right)|(left.isna()&right.isna())).all(axis=1).to_numpy()
        return matched


@dataclass
class MembershipRouterBundle:
    standard_path:str
    standard_sha256:str
    novel_path:str
    novel_sha256:str
    membership_path:str
    membership_sha256:str
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if k not in ['_standard','_novel','_membership']}

    def predict_proba(self,frame):
        if not hasattr(self,'_membership'):
            for path,digest in [(self.standard_path,self.standard_sha256),(self.novel_path,self.novel_sha256),(self.membership_path,self.membership_sha256)]:
                if sha256(resolve_record_path(path))!=digest:raise ValueError('Membership router component changed')
            self._membership=joblib.load(resolve_record_path(self.membership_path));self._standard=load_bundle(self.standard_path);self._novel=load_bundle(self.novel_path)
            if self._standard.classes!=self.classes or self._novel.classes!=self.classes:raise ValueError('Router class mapping changed')
        known=self._membership.query(frame);p=np.empty((len(frame),len(self.classes)))
        if known.any():p[known]=self._standard.predict_proba(frame.iloc[np.flatnonzero(known)])
        if (~known).any():p[~known]=self._novel.predict_proba(frame.iloc[np.flatnonzero(~known)])
        return p


def stage(role):
    train,val,schema=load_development(role);folder=STUDY/role;folder.mkdir(parents=True,exist_ok=True);identity='membership_router_focus-v1-'+role+'-42';dest=ARTIFACTS/'runs'/identity/'run.json';old=read_json(dest)
    if old and old.get('status')=='complete':
        if old['plan_sha256']!=sha256(PLAN):raise ValueError('Router recipe plan changed')
        for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
            if sha256(resolve_record_path(p))!=digest:raise ValueError('Router recipe artifact changed')
        return old
    write_json(RESEARCH/'membership_router_focus_progress.json',{'status':'feature_membership_router','outer':role});index_path=folder/'unlabeled_feature_membership.joblib'
    membership=FeatureMembership.fit(train,schema['features'])
    if not index_path.exists():joblib.dump(membership,index_path,compress=3)
    else:
        previous=joblib.load(index_path);np.testing.assert_array_equal(previous.keys,membership.keys);pd.testing.assert_frame_equal(previous.feature_rows,membership.feature_rows)
    known=membership.query(val);standard=read_json(ARTIFACTS/'runs'/STANDARD[role]/'run.json');novel=read_json(ARTIFACTS/'runs'/PURGED[role]/'run.json')
    for record in [standard,novel]:
        if sha256(resolve_record_path(record['model_path']))!=record['model_sha256']:raise ValueError('Router branch model changed')
    if role=='group_validation':assert not known.any()
    model=MembershipRouterBundle(standard['model_path'],standard['model_sha256'],novel['model_path'],novel['model_sha256'],str(index_path),sha256(index_path),schema['features'],metadata={'evaluation':role,'plan_sha256':sha256(PLAN)})
    path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,path,compress=3);start=time.perf_counter();p=joblib.load(path).predict_proba(val);seconds=time.perf_counter()-start
    saved_a=pd.read_parquet(resolve_record_path(standard['prediction_path']));saved_b=pd.read_parquet(resolve_record_path(novel['prediction_path']))
    for saved in [saved_a,saved_b]:np.testing.assert_array_equal(saved.source_id,val.id)
    expected=np.where(known[:,None],saved_a[['p_'+c for c in CLASSES]],saved_b[['p_'+c for c in CLASSES]])
    np.testing.assert_allclose(p,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(p.argmax(axis=1),expected.argmax(axis=1));np.testing.assert_allclose(model.predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],atol=2e-7,rtol=0)
    truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1),'training_feature_group_seen':known})
    for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
    prediction=ARTIFACTS/'predictions'/(identity+'.parquet');pred.to_parquet(prediction,index=False)
    r={'id':identity,'model':'feature_membership_router','study':'unsw-membership-router-focus-v1','status':'complete','evaluation':role,'seed':42,'metrics':evaluate(truth,p,CLASSES),
       'train_seconds':0.,'training_cost_scope':'Verified heads reused; unlabeled exact-feature index has no fitted decision threshold. Prior branch training costs remain in source receipts.',
       'inference_seconds':seconds,'raw_feature_count':42,'feature_count':55,'meta_feature_count':85,'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),
       'seen_training_group_rows':int(known.sum()),'novel_feature_group_rows':int((~known).sum()),'membership_has_labels':False,
       'model_path':str(path),'model_sha256':sha256(path),'model_bytes':path.stat().st_size,'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(PLAN),
       'source_run_ids':[standard['id'],novel['id']],'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),
       'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-membership-router'}
    write_json(dest,r);print({'id':identity,'macro_f1':r['metrics']['macro_f1'],'known_rows':int(known.sum())},flush=True);return r


def run():
    plan={'study':'unsw-membership-router-focus-v1','hypothesis':'Select row-OOF head for exact training-feature repeats and group-purged head for novel groups. The index contains42input fields and hashes, no labels, IDs, timing or fitted thresholds.',
      'standard_branch_ids':STANDARD,'novel_branch_ids':PURGED,'novel_branch_mix':.5,
      'branch_model_sha256':{i:read_json(ARTIFACTS/'runs'/i/'run.json')['model_sha256'] for i in list(STANDARD.values())+list(PURGED.values())},
      'development_recipes':2,'maximum_development_recipes':2,'new_model_fits':0,
      'random_gate':'>=.6806223676856077 and rare F1>=registered retrieval reference-.005',
      'group_gate':'>=.656484154584042,zero seen groups and exact equivalence to the frozen group-purged branch; this equivalence is not new independent performance evidence.',
      'next_step':'If both pass, separately predeclare order/grouped source fitting and three-seed confirmation. No official-test authorization or failed-gate override here.',
      'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Membership router plan changed')
    else:write_json(PLAN,plan)
    a=stage('validation');b=stage('group_validation');ref=read_json(ARTIFACTS/'runs/retrieval_fusion-42-5840236/run.json');refs={c['class']:c['f1'] for c in ref['metrics']['per_class']}
    good=a['metrics']['macro_f1']>=.6806223676856077 and b['metrics']['macro_f1']>=.656484154584042 and all(next(c['f1'] for c in a['metrics']['per_class'] if c['class']==label)>=refs[label]-.005 for label in ['Analysis','Backdoor'])
    result={'status':'complete','total_development_recipes':2,'random_macro_f1':a['metrics']['macro_f1'],'group_macro_f1':b['metrics']['macro_f1'],'eligible_for_separate_order_confirmation':good,
      'eligible_for_official_test':False,'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    write_json(RESEARCH/'membership_router_focus_development.json',result);write_json(RESEARCH/'membership_router_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.membership_router_focus').run()

"""Exact RBF specialists for Analysis/DoS and Backdoor/DoS confusion."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.svm import SVC

from .confusion_focus import SOURCES
from .data import CLASSES, load_development
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .modeling import features, make_preprocessor, load_bundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN=RESEARCH/'conditional_svc_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-conditional-svc-focus-v1'
GROUP=['Analysis','Backdoor','DoS']


@dataclass
class ConditionalSVCExpert:
    estimator:object
    preprocessor:object
    raw_features:list
    selected:list
    counts:np.ndarray

    def predict_proba(self,frame):
        built=features(frame,self.raw_features,True)[self.selected]
        return self.estimator.predict_proba(self.preprocessor.transform(built))


def conditional_distribution(probabilities,counts,power):
    logits=np.zeros((len(probabilities[0]),3))
    for c,(p,n) in enumerate(zip(probabilities,counts)):
        p=np.clip(p,1e-8,1-1e-8)
        logits[:,c]=np.log(p[:,0])-np.log(p[:,1])-power*np.log(n[0]/n[1])
    return softmax(logits,axis=1)


@dataclass
class ConditionalSVCBundle:
    base_path:str
    base_sha256:str
    expert_paths:list
    expert_sha256:list
    counts:list
    prior_power:float
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if k not in ['_base','_experts']}

    def predict_proba(self,frame):
        if not hasattr(self,'_base'):
            for path,checksum in zip([self.base_path]+self.expert_paths,[self.base_sha256]+self.expert_sha256):
                if sha256(resolve_record_path(path))!=checksum:raise ValueError('Conditional SVC dependency changed')
            self._base=load_bundle(self.base_path)
            self._experts=[joblib.load(resolve_record_path(p)) for p in self.expert_paths]
        p=self._base.predict_proba(frame)
        q=conditional_distribution([e.predict_proba(frame) for e in self._experts],self.counts,self.prior_power)
        group=[CLASSES.index(c) for c in GROUP];mass=p[:,group].sum(axis=1,keepdims=True)
        p[:,group]=(1-self.mix)*p[:,group]+self.mix*mass*q
        return p


def run():
    started=time.perf_counter()
    sources={t:read_json(ARTIFACTS/'runs'/i/'run.json') for t,i in SOURCES.items()}
    plan={'study':'unsw-conditional-svc-focus-v1','source_run_ids':SOURCES,
        'source_model_sha256':{t:sha256(resolve_record_path(r['model_path'])) for t,r in sources.items()},
        'pairs':[['Analysis','DoS'],['Backdoor','DoS']],'tracks':list(SOURCES),
        'estimator':{'kernel':'rbf','C':1.,'gamma':'scale','probability':True,'random_state':42,'cache_size_mib':512},
        'features':'Raw42 plus13 semantic features, remove stcpb/dtcpb; train-pair log numeric scaling and one-hot categories',
        'compression':'Exact identical selected-feature plus label groups; original multiplicity times inverse-sqrt raw class weight in SVC fit',
        'calibration':'LIBSVM training-only internal probability fit; no external OOF/meta-learning claim',
        'prior_powers':[0.,.5],'mixes':[.25,.5,1.],'expert_fits':6,'development_recipes':18,
        'coupling':'Two log-odds relative to DoS; retain total Analysis/Backdoor/DoS probability mass',
        'promotion':'Random Macro-F1>=.6795111418637143, order gain>=.005, group gain>=-.002; random Analysis/Backdoor F1>=original registered reference',
        'official_test_opened_in_this_campaign':False,'first_official_test_previously_opened':True,
        'source_sha256':sha256(Path(__file__)),'campaign_seconds_limit':7200,'process_tree_rss_gib_limit':20,
        'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Conditional SVC plan changed')
    else:write_json(PLAN,plan)
    rows=[]
    for track,source in sources.items():
        train,val,schema=load_development(track)
        paths,checksums,counts,probabilities=[],[],[],[]
        for rare in GROUP[:2]:
            folder=STUDY/track/rare;folder.mkdir(parents=True,exist_ok=True)
            model_path,state_path=folder/'expert.joblib',folder/'fit.json'
            state=read_json(state_path)
            if state and state.get('status')=='complete':
                if state['plan_sha256']!=sha256(PLAN) or sha256(model_path)!=state['model_sha256']:raise ValueError('Cached SVC expert changed')
                expert=joblib.load(model_path)
            else:
                pair=train.loc[train.attack_cat.isin([rare,'DoS'])]
                y=(pair.attack_cat.to_numpy()=='DoS').astype(int)
                built=features(pair,schema['features'],True).drop(columns=['stcpb','dtcpb'])
                prep=make_preprocessor(built,True);x=prep.fit_transform(built)
                keys=pd.util.hash_pandas_object(built.assign(_label=y),index=False).to_numpy()
                distinct=built.assign(_label=y,_key=keys).drop_duplicates()
                if distinct._key.duplicated().any():raise ValueError('Selected-feature/label hash collision')
                _,positions,multiplicity=np.unique(keys,return_index=True,return_counts=True)
                n=np.bincount(y,minlength=2);class_weight=(len(y)/(2*n))**.5
                class_weight/=np.average(class_weight,weights=n)
                weight=multiplicity*class_weight[y[positions]]
                write_json(RESEARCH/'conditional_svc_focus_progress.json',{'status':'conditional_svc_training','track':track,
                    'pair':[rare,'DoS'],'original_pair_rows':len(pair),'unique_feature_label_rows':len(positions),
                    'completed_development_recipes':len(rows),'total_development_recipes':18})
                fit_start=time.perf_counter()
                estimator=SVC(C=1.,gamma='scale',probability=True,random_state=42,cache_size=512)
                estimator.fit(x[positions],y[positions],sample_weight=weight)
                np.testing.assert_array_equal(estimator.classes_,[0,1])
                expert=ConditionalSVCExpert(estimator,prep,schema['features'],built.columns.tolist(),n)
                joblib.dump(expert,model_path,compress=3)
                write_json(state_path,{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(model_path),
                    'train_seconds':time.perf_counter()-fit_start,'original_pair_rows':len(pair),
                    'unique_feature_label_rows':len(positions),'raw_class_counts':n,'support_vectors_per_class':estimator.n_support_})
            paths.append(str(model_path));checksums.append(sha256(model_path));counts.append(expert.counts)
            q=expert.predict_proba(val);probabilities.append(q)
            np.testing.assert_allclose(expert.predict_proba(val.iloc[:131]),q[:131],atol=1e-12,rtol=0)
        saved=pd.read_parquet(resolve_record_path(source['prediction_path']))
        truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        np.testing.assert_array_equal(saved.source_id,val.id);np.testing.assert_array_equal(saved.truth,truth)
        base_p=saved[['p_'+c for c in CLASSES]].to_numpy();group=[CLASSES.index(c) for c in GROUP]
        for power in plan['prior_powers']:
            q=conditional_distribution(probabilities,counts,power)
            for mix in plan['mixes']:
                run_id=f'conditional_svc_focus-v1-{track}-p{power}-m{mix}-42';destination=ARTIFACTS/'runs'/run_id/'run.json'
                old=read_json(destination)
                if old and old.get('status')=='complete':
                    if old['plan_sha256']!=sha256(PLAN):raise ValueError('Saved conditional SVC plan changed')
                    for p,checksum in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                        if sha256(resolve_record_path(p))!=checksum:raise ValueError('Saved SVC recipe changed')
                    rows.append(old);continue
                p=base_p.copy();mass=p[:,group].sum(axis=1,keepdims=True);p[:,group]=(1-mix)*p[:,group]+mix*mass*q
                bundle=ConditionalSVCBundle(source['model_path'],plan['source_model_sha256'][track],paths,checksums,counts,power,mix,schema['features'],
                    metadata={'evaluation':track,'plan_sha256':sha256(PLAN)})
                model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_path,compress=3)
                np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:131]),p[:131],atol=2e-7,rtol=0)
                pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
                for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
                prediction_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(prediction_path,index=False)
                r={'id':run_id,'model':'conditional_exact_svc','study':plan['study'],'status':'complete','evaluation':track,'seed':42,
                    'prior_power':power,'mix':mix,'metrics':evaluate(truth,p,CLASSES),'plan_sha256':sha256(PLAN),
                    'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,
                    'prediction_path':str(prediction_path),'prediction_sha256':sha256(prediction_path),'source_run_ids':[source['id']],
                    'raw_feature_count':42,'feature_count':source['feature_count'],'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),
                    'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','started_at':datetime.now(timezone.utc).isoformat(),
                    'finished_at':datetime.now(timezone.utc).isoformat(),'reproduction':'python scripts/research_tree_guard.py unsw-svc'}
                write_json(destination,r);rows.append(r)
                print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    ranking=[]
    for power in plan['prior_powers']:
        for mix in plan['mixes']:
            tracks={r['evaluation']:r for r in rows if r['prior_power']==power and r['mix']==mix}
            gains={t:r['metrics']['macro_f1']-sources[t]['metrics']['macro_f1'] for t,r in tracks.items()}
            ranking.append({'power':power,'mix':mix,'tracks':{t:{'id':r['id'],'macro_f1':r['metrics']['macro_f1']} for t,r in tracks.items()},'gains':gains})
    result={'status':'complete','development_recipes':len(rows),'ranking':ranking,'elapsed_seconds':time.perf_counter()-started,
        'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    write_json(RESEARCH/'conditional_svc_focus_development.json',result)
    write_json(RESEARCH/'conditional_svc_focus_progress.json',{'status':'complete','development_recipes':len(rows)})
    return result


if __name__=='__main__':import_module('flowscope.conditional_svc_focus').run()

"""Test an externally specified compact feature subset on training-only splits."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from .confusion_focus import SOURCES
from .data import CLASSES,load_development
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import make_estimator
from .paths import ARTIFACTS,RESEARCH,DATA,resolve_record_path

PLAN=RESEARCH/'compact_feature_focus_plan.json'
MASKS={'paper4':['sbytes','smean','dbytes','service'],
       'context6':['sbytes','smean','dbytes','service','sttl','ct_srv_dst']}


def representation(frame,columns):
    missing=[c for c in columns if c not in frame]
    if missing:raise ValueError('缺少模型要求的特征列：'+', '.join(missing))
    values=[]
    for c in columns:
        if c=='service':
            value=frame[c].eq('-').astype(float).mask(frame[c].isna(),np.nan)
        else:value=pd.to_numeric(frame[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
        values.append(value.to_numpy(dtype=float,na_value=np.nan))
    return np.column_stack(values)


@dataclass
class CompactFeatureBundle:
    estimator:object
    preprocessor:object
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=False
    metadata:dict=field(default_factory=dict)

    def predict_proba(self,frame):
        return np.asarray(self.estimator.predict_proba(self.preprocessor.transform(representation(frame,self.raw_features))),dtype=float)


def fit(role,family,mask):
    run_id=f'compact_feature_focus-v1-{role}-{family}-{mask}-42';dest=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(dest)
    if old and old.get('status')=='complete':
        if old['plan_sha256']!=sha256(PLAN):raise ValueError('Compact feature plan changed')
        for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
            if sha256(resolve_record_path(p))!=digest:raise ValueError('Compact feature artifact changed')
        return old
    train,val,_=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    started=datetime.now(timezone.utc).isoformat();write_json(RESEARCH/'compact_feature_focus_progress.json',{'status':'compact_feature_training','outer':role,'family':family,'mask':mask})
    preprocessor=SimpleImputer(strategy='median',keep_empty_features=True);x=preprocessor.fit_transform(representation(train,MASKS[mask]))
    estimator=make_estimator(family,42,{'n_estimators':300,'max_features':.8,'min_samples_leaf':1,'n_jobs':4})
    counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts))**.5;weights=weights[y]/weights[y].mean()
    start=time.perf_counter();estimator.fit(x,y,sample_weight=weights);seconds=time.perf_counter()-start
    bundle=CompactFeatureBundle(estimator,preprocessor,MASKS[mask],metadata={'mask':mask,'evaluation':role,'plan_sha256':sha256(PLAN)})
    model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_path,compress=3)
    start=time.perf_counter();p=bundle.predict_proba(val);inference=time.perf_counter()-start
    np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],atol=2e-7,rtol=0)
    pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
    for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
    prediction_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(prediction_path,index=False)
    r={'id':run_id,'model':'compact_feature_'+family,'study':'unsw-compact-feature-focus-v1','status':'complete','evaluation':role,'seed':42,
       'family':family,'mask':mask,'raw_feature_count':len(MASKS[mask]),'feature_count':len(MASKS[mask]),'engineered':False,'weight_power':.5,
       'params':{'n_estimators':300,'max_features':.8,'min_samples_leaf':1,'n_jobs':4},'metrics':evaluate(truth,p,CLASSES),
       'train_seconds':seconds,'inference_seconds':inference,'train_rows':len(train),'evaluation_rows':len(val),
       'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,
       'prediction_path':str(prediction_path),'prediction_sha256':sha256(prediction_path),'plan_sha256':sha256(PLAN),
       'started_at':started,'finished_at':datetime.now(timezone.utc).isoformat(),'official_test_opened_in_this_campaign':False,
       'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-compact'}
    write_json(dest,r);print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True);return r


def run():
    plan={'study':'unsw-compact-feature-focus-v1','masks':MASKS,'families':['random_forest','extra_trees'],
      'external_feature_source':'https://link.springer.com/article/10.1007/s11227-026-08392-x',
      'retrieved_at':'2026-11-02','paper_subset':'Introduction names sbytes,smean,dbytes,service_-. service_- is service == - indicator.',
      'reproduction_scope':'Externally proposed four-feature representation; not a reproduction of the entire Meta-ARM selection or paper classifier tuning.',
      'context6_scope':'Predeclared project extension adds the two recurrent features sttl and ct_srv_dst reported in the same source.',
      'fixed_training':'Same 300-tree/.8max_features/leaf1 forest configuration and inverse-square-root weights as existing forest comparison, four threads, seed42',
      'screening_recipes':4,'maximum_development_recipes':12,'order_gate':'>.5678788218057896 and Analysis/Backdoor F1>=fixed order LightGBM control',
      'confirmation_gate':'random>=.6806223676856077,group>=.652484154584042 and both rare F1>=same-track LightGBM controls',
      'selection':'Order screen first; only passing configurations receive random and grouped confirmation; then separate three-seed study.',
      'source_sha256':sha256(Path(__file__)),'processed_training_sha256':sha256(DATA/'processed/unsw-nb15/official_train.parquet'),
      'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Compact feature plan changed')
    else:write_json(PLAN,plan)
    rows=[fit('order_validation',family,mask) for family in plan['families'] for mask in MASKS]
    control=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json');control_f1={c['class']:c['f1'] for c in control['metrics']['per_class']};eligible=[]
    for row in rows:
        f1={c['class']:c['f1'] for c in row['metrics']['per_class']}
        if row['metrics']['macro_f1']>.5678788218057896 and all(f1[c]>=control_f1[c] for c in ['Analysis','Backdoor']):eligible.append(row)
    promotions=[]
    for row in eligible:
        more=[fit(role,row['family'],row['mask']) for role in ['validation','group_validation']];rows.extend(more)
        good=True
        for r,gate in zip(more,[.6806223676856077,.652484154584042]):
            old=read_json(ARTIFACTS/'runs'/SOURCES[r['evaluation']]/'run.json');a={c['class']:c['f1'] for c in r['metrics']['per_class']};b={c['class']:c['f1'] for c in old['metrics']['per_class']}
            good=good and r['metrics']['macro_f1']>=gate and all(a[c]>=b[c] for c in ['Analysis','Backdoor'])
        if good:promotions.append({'family':row['family'],'mask':row['mask']})
    result={'status':'complete','total_development_recipes':len(rows),'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in rows if r['evaluation']=='order_validation'),
      'order_screening_passed':bool(eligible),'eligible_for_seed_confirmation':promotions,'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    write_json(RESEARCH/'compact_feature_focus_development.json',result);write_json(RESEARCH/'compact_feature_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.compact_feature_focus').run()

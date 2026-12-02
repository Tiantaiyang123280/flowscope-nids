"""Training-only class-conditional file-position reweighting for domain drift."""
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from .confusion_focus import SOURCES
from .data import CLASSES,load_development
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import features,make_preprocessor,make_estimator,ModelBundle
from .paths import ARTIFACTS,RESEARCH,DATA,resolve_record_path

PLAN=RESEARCH/'order_weight_focus_plan.json'


def position_weights(source_ids,y,recent):
    ids=np.asarray(source_ids);y=np.asarray(y);k=len(CLASSES)
    if len(np.unique(ids))!=len(ids):raise ValueError('Training source identifiers must be unique')
    counts=np.bincount(y,minlength=k)
    if np.any(counts==0):raise ValueError('Each class requires training support')
    weights=(len(y)/(k*counts))**.5;weights=weights[y]/weights[y].mean()
    if recent:
        for c in range(k):
            order=np.flatnonzero(y==c);order=order[np.argsort(ids[order],kind='stable')]
            relative=np.exp(np.log(4.)*np.linspace(0,1,len(order)));relative/=relative.mean()
            weights[order]*=relative
    return weights


def stage(role):
    train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');rows=[]
    for recent in [False,True]:
        run_id=f'order_weight_focus-v1-{role}-recent{recent}-42';dest=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(dest)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('File-order weighting plan changed')
            for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(p))!=digest:raise ValueError('File-order weighting artifact changed')
            rows.append(old);continue
        started=datetime.now(timezone.utc).isoformat();write_json(RESEARCH/'order_weight_focus_progress.json',{'status':'file_order_weight_training','outer':role,'recent':recent})
        built=features(train,schema['features'],True);prep=make_preprocessor(built);x=prep.fit_transform(built).astype(np.float32)
        estimator=make_estimator('lightgbm',42,{**reference.get('params',{}),'n_estimators':reference['best_iteration'],'n_jobs':4})
        weight=position_weights(train.id,y,recent);start=time.perf_counter();estimator.fit(x,y,sample_weight=weight);seconds=time.perf_counter()-start
        bundle=ModelBundle(estimator,prep,schema['features'],engineered=True,metadata={'recent_weighting':recent,'evaluation':role,'plan_sha256':sha256(PLAN)})
        start=time.perf_counter();p=bundle.predict_proba(val);inference=time.perf_counter()-start
        if not recent:
            original=pd.read_parquet(resolve_record_path(reference['prediction_path']));np.testing.assert_array_equal(original.source_id,val.id)
            np.testing.assert_allclose(p,original[['p_'+c for c in CLASSES]],atol=2e-7,rtol=0)
            np.testing.assert_array_equal(p.argmax(axis=1),original.prediction)
        model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_path,compress=3)
        np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],atol=2e-7,rtol=0)
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
        path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(path,index=False)
        weight_path=ARTIFACTS/'benchmarks/unsw-order-weight-focus-v1'/role/('recent'+str(recent)+'-weights.npz');weight_path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(weight_path,source_id=train.id.to_numpy(),sample_weight=weight)
        r={'id':run_id,'model':'file_order_weighted','study':'unsw-order-weight-focus-v1','status':'complete','evaluation':role,'seed':42,'recent':recent,
           'metrics':evaluate(truth,p,CLASSES),'train_seconds':seconds,'inference_seconds':inference,'raw_feature_count':42,'feature_count':55,'engineered':True,
           'params':reference.get('params',{}),'best_iteration':reference['best_iteration'],'weight_power':.5,'train_rows':len(train),'evaluation_rows':len(val),
           'sample_weights_path':str(weight_path),'sample_weights_sha256':sha256(weight_path),'source_run_ids':[reference['id']],
           'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,'prediction_path':str(path),'prediction_sha256':sha256(path),
           'plan_sha256':sha256(PLAN),'started_at':started,'finished_at':datetime.now(timezone.utc).isoformat(),
           'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-order-weight'}
        write_json(dest,r);rows.append(r);print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    return rows


def run():
    plan={'study':'unsw-order-weight-focus-v1','hypothesis':'Emphasize later within-class training file positions to assess forward-distribution drift, especially Normal/Fuzzers.',
      'method':'Inverse-square-root class weights multiplied by within-class mean-one exponential rank weights; fixed last/first ratio4.',
      'id_scope':'Training-only ordering proxy; no source identifiers or ranks become model inputs. File order is not claimed to be a timestamp.',
      'controls':SOURCES,'fixed_parameters':'Exactly each same-track LightGBM control, its fixed best tree count, four threads; neutral-control predictions must reproduce the source.',
      'screening_recipes':2,'maximum_development_recipes':6,'order_gate':'Recent recipe Macro-F1>.5678788218057896 and both rare F1>=fixed order control',
      'confirmation_gate':'Random>=.6806223676856077 and both rare F1>=retrieval reference; group>=.652484154584042 and rare F1>=group control-.005',
      'source_sha256':sha256(Path(__file__)),'processed_training_sha256':sha256(DATA/'processed/unsw-nb15/official_train.parquet'),
      'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('File-order weighting plan changed')
    else:write_json(PLAN,plan)
    rows=stage('order_validation');candidate=next(r for r in rows if r['recent']);control=next(r for r in rows if not r['recent']);a={c['class']:c['f1'] for c in candidate['metrics']['per_class']};b={c['class']:c['f1'] for c in control['metrics']['per_class']}
    passed=candidate['metrics']['macro_f1']>.5678788218057896 and all(a[c]>=b[c] for c in ['Analysis','Backdoor']);good=False
    if passed:
        more=stage('validation');rows.extend(more);r=next(r for r in more if r['recent']);ref=read_json(ARTIFACTS/'runs/retrieval_fusion-42-5840236/run.json')
        a={c['class']:c['f1'] for c in r['metrics']['per_class']};b={c['class']:c['f1'] for c in ref['metrics']['per_class']}
        if r['metrics']['macro_f1']>=.6806223676856077 and all(a[c]>=b[c] for c in ['Analysis','Backdoor']):
            more=stage('group_validation');rows.extend(more);r=next(r for r in more if r['recent']);ref=next(r for r in more if not r['recent']);a={c['class']:c['f1'] for c in r['metrics']['per_class']};b={c['class']:c['f1'] for c in ref['metrics']['per_class']}
            good=r['metrics']['macro_f1']>=.652484154584042 and all(a[c]>=b[c]-.005 for c in ['Analysis','Backdoor'])
    result={'status':'complete','total_development_recipes':len(rows),'order_screening_passed':passed,'eligible_for_seed_confirmation':good,
      'order_macro_f1':candidate['metrics']['macro_f1'],'control_macro_f1':control['metrics']['macro_f1'],'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    write_json(RESEARCH/'order_weight_focus_development.json',result);write_json(RESEARCH/'order_weight_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.order_weight_focus').run()

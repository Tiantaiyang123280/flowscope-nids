"""Fixed feature-semantics ablation: native categorical splits in LightGBM."""
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from .confusion_focus import SOURCES, WEAK
from .data import CLASSES, load_development
from .io import read_json, write_json, sha256
from .metrics import evaluate
from .modeling import ModelBundle, load_bundle, make_estimator
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN=RESEARCH/'native_categories_focus_plan.json'


def run():
    start=time.perf_counter()
    sources={t:read_json(ARTIFACTS/'runs'/i/'run.json') for t,i in SOURCES.items()}
    reference=read_json(ARTIFACTS/'runs/retrieval_fusion-42-5840236/run.json')
    plan={'study':'unsw-native-categories-focus-v1','source_run_ids':SOURCES,
        'source_model_sha256':{t:sha256(resolve_record_path(r['model_path'])) for t,r in sources.items()},
        'tracks':list(SOURCES),'changes':['Mark proto/service/state encoded columns categorical in LightGBM fitting'],
        'unchanged':'Existing training-only preprocessing, raw/engineered inputs, architecture, class weights, learning rate and source best iteration',
        'development_recipes':3,'new_boosting_parameter_search_trials':0,'stopping':'Fixed source iteration; no validation early stopping',
        'promotion':'Random Macro-F1>=.6795111418637143; order gain>=.005 and group gain>=-.002 over same-track source; random Analysis/Backdoor F1>=original reference',
        'official_test_opened_in_this_campaign':False,'first_official_test_previously_opened':True,
        'source_sha256':sha256(Path(__file__)),'reference_documentation':'https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html#categorical-feature-support',
        'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Native category plan changed')
    else:write_json(PLAN,plan)
    rows=[]
    for track,source in sources.items():
        run_id=f'native_categories_focus-v1-{track}-42';destination=ARTIFACTS/'runs'/run_id/'run.json'
        old=read_json(destination)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('Saved native-category plan changed')
            for p,checksum in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(p))!=checksum:raise ValueError('Saved native-category artifact changed')
            rows.append(old);continue
        train,val,schema=load_development(track)
        base=load_bundle(source['model_path'])
        if sha256(resolve_record_path(source['model_path']))!=plan['source_model_sha256'][track]:raise ValueError('Source model changed')
        columns=base.preprocessor.get_feature_names_out().tolist()
        categorical=[i for i,name in enumerate(columns) if name.startswith('cat__')]
        if [columns[i] for i in categorical]!=['cat__proto','cat__service','cat__state']:raise ValueError('Categorical mapping changed')
        x=base.transform(train)
        if not np.all(x[:,categorical]==np.floor(x[:,categorical])):raise ValueError('Categorical codes must be integers')
        y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts))**source.get('weight_power',0)
        estimator=make_estimator('lightgbm',42,{**source.get('params',{}),'n_estimators':source['best_iteration'],'n_jobs':4})
        write_json(RESEARCH/'native_categories_focus_progress.json',{'status':'native_category_training','track':track,'completed':len(rows),'total':3})
        fit_start=time.perf_counter()
        estimator.fit(x,y,sample_weight=weights[y]/weights[y].mean(),categorical_feature=categorical)
        seconds=time.perf_counter()-fit_start
        bundle=ModelBundle(estimator,base.preprocessor,schema['features'],selected=base.selected,engineered=base.engineered,
            metadata={'evaluation':track,'plan_sha256':sha256(PLAN)})
        p=bundle.predict_proba(val)
        model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_path,compress=3)
        np.testing.assert_array_equal(joblib.load(model_path).predict_proba(val.iloc[:131]),p[:131])
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
        prediction_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(prediction_path,index=False)
        r={'id':run_id,'model':'native_categorical_lightgbm','study':plan['study'],'status':'complete','evaluation':track,'seed':42,
            'metrics':evaluate(truth,p,CLASSES),'train_seconds':seconds,'categorical_encoded_columns':[columns[i] for i in categorical],
            'categorical_feature_indices':categorical,'source_run_ids':[source['id']],'plan_sha256':sha256(PLAN),
            'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,
            'prediction_path':str(prediction_path),'prediction_sha256':sha256(prediction_path),'raw_feature_count':42,
            'feature_count':source['feature_count'],'engineered':base.engineered,'train_rows':len(train),'evaluation_rows':len(val),
            'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','started_at':datetime.now(timezone.utc).isoformat(),
            'finished_at':datetime.now(timezone.utc).isoformat(),'reproduction':'python -m flowscope.native_categories_focus'}
        write_json(destination,r);rows.append(r)
        print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    tracks={r['evaluation']:r for r in rows}
    gains={t:r['metrics']['macro_f1']-sources[t]['metrics']['macro_f1'] for t,r in tracks.items()}
    before={r['class']:r['f1'] for r in reference['metrics']['per_class']}
    after={r['class']:r['f1'] for r in tracks['validation']['metrics']['per_class']}
    eligible=tracks['validation']['metrics']['macro_f1']>=.6795111418637143 and gains['order_validation']>=.005 and gains['group_validation']>=-.002 and all(after[c]>=before[c] for c in WEAK[:2])
    result={'status':'complete','development_recipes':3,'gains_over_numeric_category_controls':gains,
        'random_macro_f1':tracks['validation']['metrics']['macro_f1'],'eligible_for_seed_confirmation':eligible,
        'elapsed_seconds':time.perf_counter()-start,'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    write_json(RESEARCH/'native_categories_focus_development.json',result)
    write_json(RESEARCH/'native_categories_focus_progress.json',{'status':'complete',**result})
    return result


if __name__=='__main__':import_module('flowscope.native_categories_focus').run()

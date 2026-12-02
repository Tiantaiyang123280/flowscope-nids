"""Keep hard background context while reducing inconsistent training-label weight."""
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from .ambiguity_focus import AmbiguityExpert, AmbiguityFocusBundle, GROUP
from .confusion_focus import SOURCES, canonical
from .data import CLASSES, load_development
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .modeling import load_bundle, make_estimator
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN=RESEARCH/'consensus_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-consensus-focus-v1'


def training_reliability(frame,raw):
    built=canonical(frame,raw);keys=pd.util.hash_pandas_object(built,index=False).to_numpy()
    if built.assign(_key=keys).drop_duplicates()._key.duplicated().any():raise ValueError('Training feature hash collision')
    table=pd.crosstab(keys,frame.attack_cat.to_numpy()).reindex(columns=CLASSES,fill_value=0)
    positions=table.index.get_indexer(keys);labels=frame.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    values=table.to_numpy();observed=values[positions,labels];maximum=values.max(axis=1)[positions]
    return observed/maximum,(observed==maximum).astype(float)


def run():
    started=time.perf_counter()
    sources={t:read_json(ARTIFACTS/'runs'/i/'run.json') for t,i in SOURCES.items()}
    conflict_paths={t:ARTIFACTS/'benchmarks/unsw-ambiguity-focus-v1'/t/'conflicts.joblib' for t in SOURCES}
    plan={'study':'unsw-consensus-focus-v1','source_run_ids':SOURCES,
        'source_model_sha256':{t:sha256(resolve_record_path(r['model_path'])) for t,r in sources.items()},
        'conflict_index_sha256':{t:sha256(p) for t,p in conflict_paths.items()},'tracks':list(SOURCES),
        'training_policies':['relative_frequency','mode_only'],
        'reliability':'Training42-feature-group label count / largest label count; mode keeps all tied maximum labels',
        'expert_group':GROUP,'class_weight_power':.5,'class_frequency':'Effective class counts after reliability weighting',
        'fixed_expert':'Same300-tree31-leaf/min-child15 four-class expert used in ambiguity-filter controls',
        'fallback':[False,True],'mixes':[.25,.5,1.],'expert_fits':6,'development_recipes':36,
        'fit_scope':'Current-track training labels/features only, keep negative traffic contexts for majority labels',
        'promotion':'Random Macro-F1>=.6806223676856077, order gain>=.005, group gain>=-.002; both random Analysis/Backdoor F1>=original registered reference',
        'official_test_opened_in_this_campaign':False,'first_official_test_previously_opened':True,
        'new_boosting_hyperparameter_search_trials':0,'source_sha256':sha256(Path(__file__)),
        'bundle_source_sha256':sha256(Path(__file__).parent/'ambiguity_focus.py'),'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Consensus plan changed')
    else:write_json(PLAN,plan)
    rows=[]
    for track,source in sources.items():
        train,val,schema=load_development(track);relative,mode=training_reliability(train,schema['features'])
        base=load_bundle(source['model_path']);conflicts_path=conflict_paths[track]
        if sha256(conflicts_path)!=plan['conflict_index_sha256'][track]:raise ValueError('Training conflict index changed')
        index=joblib.load(conflicts_path);known=index.query(val,2,0)[1]
        cached=pd.read_parquet(resolve_record_path(source['prediction_path']))
        truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        np.testing.assert_array_equal(cached.source_id,val.id);np.testing.assert_array_equal(cached.truth,truth)
        base_p=cached[['p_'+c for c in CLASSES]].to_numpy();group=[CLASSES.index(c) for c in GROUP]
        for policy,reliability in [('relative_frequency',relative),('mode_only',mode)]:
            mask=train.attack_cat.isin(GROUP).to_numpy() & (reliability>0)
            subset=train.iloc[np.flatnonzero(mask)];y=subset.attack_cat.map({c:i for i,c in enumerate(GROUP)}).to_numpy()
            confidence=reliability[mask];effective=np.bincount(y,weights=confidence,minlength=4)
            if (effective<=0).any():raise ValueError('Consensus weighting removed a class')
            weights=confidence*(confidence.sum()/(4*effective[y]))**.5;weights/=weights.mean()
            folder=STUDY/track/policy;folder.mkdir(parents=True,exist_ok=True)
            expert_path,state_path=folder/'expert.joblib',folder/'fit.json';state=read_json(state_path)
            if state and state.get('status')=='complete':
                if state['plan_sha256']!=sha256(PLAN) or sha256(expert_path)!=state['model_sha256']:raise ValueError('Cached consensus expert changed')
                expert=joblib.load(expert_path)
            else:
                write_json(RESEARCH/'consensus_focus_progress.json',{'status':'training_consensus_weighted_expert','track':track,'policy':policy,
                    'training_rows':len(subset),'effective_class_counts':effective,'completed_recipes':len(rows),'total_recipes':36})
                estimator=make_estimator('lightgbm',42,{**source.get('params',{}),'n_estimators':300,'num_leaves':31,'min_child_samples':15,'n_jobs':4})
                fit_start=time.perf_counter();estimator.fit(base.transform(subset),y,sample_weight=weights)
                expert=AmbiguityExpert(base.preprocessor,estimator,schema['features'],base.selected,base.engineered)
                joblib.dump(expert,expert_path,compress=3)
                write_json(state_path,{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(expert_path),
                    'train_seconds':time.perf_counter()-fit_start,'train_rows':len(subset),'effective_class_counts':effective,
                    'minimum_reliability':float(confidence.min()),'maximum_reliability':float(confidence.max())})
            q=expert.predict_proba(val)
            for fallback in plan['fallback']:
                use=~known if fallback else np.ones(len(val),dtype=bool)
                for mix in plan['mixes']:
                    run_id=f'consensus_focus-v1-{track}-{policy}-backoff{fallback}-m{mix}-42';destination=ARTIFACTS/'runs'/run_id/'run.json'
                    old=read_json(destination)
                    if old and old.get('status')=='complete':
                        if old['plan_sha256']!=sha256(PLAN):raise ValueError('Saved consensus recipe plan changed')
                        for p,checksum in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                            if sha256(resolve_record_path(p))!=checksum:raise ValueError('Saved consensus artifact changed')
                        rows.append(old);continue
                    p=base_p.copy();original=p[:,group].copy();mass=original.sum(axis=1,keepdims=True)
                    update=(1-mix)*original+mix*mass*q;p[np.ix_(use,group)]=update[use]
                    bundle=AmbiguityFocusBundle(source['model_path'],plan['source_model_sha256'][track],str(expert_path),sha256(expert_path),
                        str(conflicts_path),sha256(conflicts_path),fallback,mix,schema['features'],metadata={'evaluation':track,'plan_sha256':sha256(PLAN)})
                    model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_path,compress=3)
                    np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:131]),p[:131],atol=2e-7,rtol=0)
                    pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
                    for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
                    prediction_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(prediction_path,index=False)
                    r={'id':run_id,'model':'consensus_weighted_expert','study':plan['study'],'status':'complete','evaluation':track,'seed':42,
                        'policy':policy,'fallback':fallback,'mix':mix,'metrics':evaluate(truth,p,CLASSES),'plan_sha256':sha256(PLAN),
                        'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,
                        'prediction_path':str(prediction_path),'prediction_sha256':sha256(prediction_path),'source_run_ids':[source['id']],
                        'raw_feature_count':42,'feature_count':source['feature_count'],'engineered':True,'train_rows':len(train),'expert_train_rows':len(subset),
                        'evaluation_rows':len(val),'official_test_opened_in_this_campaign':False,'sota_status':'not_verified',
                        'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),
                        'reproduction':'python -m flowscope.consensus_focus'}
                    write_json(destination,r);rows.append(r)
                    print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    best={t:max((r for r in rows if r['evaluation']==t),key=lambda r:r['metrics']['macro_f1']) for t in SOURCES}
    result={'status':'complete','development_recipes':len(rows),'best_per_track':{t:{'id':r['id'],'macro_f1':r['metrics']['macro_f1']} for t,r in best.items()},
        'plan_sha256':sha256(PLAN),'elapsed_seconds':time.perf_counter()-started,'official_test_opened_in_this_campaign':False}
    write_json(RESEARCH/'consensus_focus_development.json',result);write_json(RESEARCH/'consensus_focus_progress.json',{'status':'complete','development_recipes':len(rows)})
    return result


if __name__=='__main__':import_module('flowscope.consensus_focus').run()

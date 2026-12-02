"""Class-mass-preserving duplicate-density weighting, development tracks only."""
from datetime import datetime,timezone
import time
import numpy as np
from threadpoolctl import threadpool_limits
from .data import CLASSES,load_development
from .modeling import ModelBundle,load_bundle,make_estimator
from .ensembles import publish
from .paths import RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256


def duplicate_weights(y,groups,class_power,density_power):
    y=np.asarray(y);groups=np.asarray(groups)
    counts=np.bincount(y);base=(len(y)/(len(counts)*np.maximum(counts,1)))**class_power
    _,inverse,frequency=np.unique(groups,return_inverse=True,return_counts=True)
    weight=base[y]*frequency[inverse].astype(float)**(-density_power)
    for c in np.unique(y):
        mask=y==c;weight[mask]*=(base[y][mask].sum()/weight[mask].sum())
    return weight/weight.mean()


def run():
    control=next(x for x in read_json(RESEARCH/'semantic_masks_development.json')['ranking'] if x['mask']=='full')
    plan={'method':'Inverse exact-input-group frequency weighting, normalized within each class to preserve the control class mass',
          'density_powers':[.5,1.],'tracks':['validation','group_validation','order_validation'],'seed':42,
          'source_run_ids':{k:v['run_id'] for k,v in control['tracks'].items()},
          'grouping':'Exact pandas equality of current parsed 42 input fields, no label or ID; grouping only fitting rows',
          'parameters':'Existing source control parameters, class-weight exponent and best iteration; fixed rounds, no new validation stopping',
          'promotion':'Order gain >= .005 and random/group gains >= -.005, followed by separate three-seed confirmation',
          'official_test_used_for_this_campaign':False,'first_official_cohort_already_opened':True,
          'budget_seconds':3600,'declared_at':datetime.now(timezone.utc).isoformat()}
    file=RESEARCH/'duplicate_weighting_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Duplicate weighting plan differs')
    existing=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')];results=[];start=time.perf_counter()
    for track in plan['tracks']:
        fit,val,schema=load_development(track);source=read_json(ARTIFACTS/'runs'/plan['source_run_ids'][track]/'run.json');base=load_bundle(source['model_path'])
        x=base.transform(fit);y=fit.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        groups=fit.groupby(schema['features'],dropna=False,sort=False,observed=True).ngroup().to_numpy()
        power=source.get('weight_power',0);params={**source['params'],'n_estimators':source.get('best_iteration') or source['params'].get('n_estimators',600),'n_jobs':4}
        for density in plan['density_powers']:
            key=f'duplicate-density-v1-{sha256(file)[:12]}-{track}-d{density}'
            r=next((r for r in existing if r.get('research_key')==key and r['status']=='complete'),None)
            if r is None:
                if time.perf_counter()-start>plan['budget_seconds']:raise TimeoutError('Duplicate weighting campaign budget reached')
                write_json(RESEARCH/'duplicate_weighting_progress.json',{'status':'fitting','track':track,'density_power':density,'completed':len(results),'total':6,'official_test_used':False})
                weight=duplicate_weights(y,groups,power,density);estimator=make_estimator('lightgbm',42,params)
                stamp=datetime.now(timezone.utc).isoformat();t=time.perf_counter()
                with threadpool_limits(limits=4):estimator.fit(x,y,sample_weight=weight)
                seconds=time.perf_counter()-t
                bundle=ModelBundle(estimator,base.preprocessor,base.raw_features,engineered=base.engineered,selected=base.selected)
                meta={'plan_sha256':sha256(file),'density_power':density,'class_weight_power':power,'fitting_feature_groups':len(np.unique(groups)),
                      'weight_min':float(weight.min()),'weight_max':float(weight.max()),'fit_scope':'Only this track fitting rows; class totals preserved; preprocessing reused from the same training-only control',
                      'official_test_used_for_this_campaign':False,'fixed_params':params}
                r=publish(bundle,'duplicate_weighted',val,[source],meta,seconds,evaluation=track)
                r.update(research_key=key,started_at=stamp,weight_power=power,params=params,train_seconds=seconds,
                         train_seconds_scope='Incremental new estimator fit; reused preprocessing cost is not isolated in the historical control and is not claimed to be zero',
                         importance=sorted([{'feature':n,'importance':float(v)} for n,v in zip(base.feature_names(),estimator.feature_importances_)],key=lambda x:x['importance'],reverse=True),
                         reproduction='python -m flowscope.duplicate_weighting')
                write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
            results.append({'run_id':r['id'],'track':track,'density_power':density,'macro_f1':r['metrics']['macro_f1']});print(results[-1],flush=True)
    ranking=[]
    for density in plan['density_powers']:
        runs={r['track']:r for r in results if r['density_power']==density};gains={t:runs[t]['macro_f1']-control['tracks'][t]['macro_f1'] for t in plan['tracks']}
        ranking.append({'density_power':density,'tracks':runs,'gains':gains,'eligible_for_separate_seed_confirmation':gains['order_validation']>=.005 and all(gains[t]>=-.005 for t in ['validation','group_validation'])})
    ranking.sort(key=lambda r:(r['eligible_for_separate_seed_confirmation'],min(r['gains'].values())),reverse=True)
    result={'ranking':ranking,'completed_configurations':len(results),'plan_sha256':sha256(file),'elapsed_seconds':time.perf_counter()-start,'official_test_evaluated_for_this_campaign':False}
    write_json(RESEARCH/'duplicate_weighting_development.json',result);write_json(RESEARCH/'duplicate_weighting_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':print(run())

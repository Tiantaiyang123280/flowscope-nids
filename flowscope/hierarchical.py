"""Predeclared train-only binary gate and nine-attack conditional challenger."""
from datetime import datetime,timezone
import time
import numpy as np
from threadpoolctl import threadpool_limits
from .data import load_development,CLASSES
from .modeling import HierarchicalBundle,load_bundle,make_estimator
from .ensembles import publish
from .paths import RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256


def weighted_fit(estimator,x,y,power):
    counts=np.bincount(y);weights=(len(y)/(len(counts)*np.maximum(counts,1)))**power
    sample=weights[y];sample/=sample.mean()
    with threadpool_limits(limits=4):estimator.fit(x,y,sample_weight=sample)
    return estimator


def run():
    source=next(x for x in read_json(RESEARCH/'semantic_masks_development.json')['ranking'] if x['mask']=='full')
    plan={'method':'Normal/attack binary gate times nine-class conditional probabilities, mixed with the existing multiclass control',
          'tracks':['validation','group_validation','order_validation'],'weight_powers':[0,.5],'mixes':[.5,1.],
          'seed':42,'source_run_ids':{k:v['run_id'] for k,v in source['tracks'].items()},
          'fixed_params':{'n_estimators':400,'learning_rate':.03,'num_leaves':31,'min_child_samples':20,'reg_lambda':1.,'n_jobs':4},
          'new_unique_parameter_configurations':2,'stopping':'Fixed 400 trees; no outer validation early stopping',
          'promotion':'Order Macro-F1 gain >= .005, random and group Macro-F1 each no worse than control minus .005; then a separate three-seed confirmation is required',
          'official_test_used_for_this_campaign':False,'first_official_cohort_already_evaluated':True,
          'budget_seconds':3600,'declared_at':datetime.now(timezone.utc).isoformat()}
    file=RESEARCH/'hierarchical_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Hierarchical plan cannot change')
    existing=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')];results=[];start=time.perf_counter()
    for track in plan['tracks']:
        fit,val,_=load_development(track);record=read_json(ARTIFACTS/'runs'/plan['source_run_ids'][track]/'run.json')
        base=load_bundle(record['model_path']);x=base.transform(fit)
        labels=fit.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        normal=CLASSES.index('Normal');attack_indices=[i for i in range(len(CLASSES)) if i!=normal]
        gate_target=(labels!=normal).astype(int);mapping={i:j for j,i in enumerate(attack_indices)}
        mask=gate_target.astype(bool);attack_target=np.asarray([mapping[i] for i in labels[mask]])
        for power in plan['weight_powers']:
            keys={mix:f'hierarchy-v1-{sha256(file)[:12]}-{track}-w{power}-mix{mix}' for mix in plan['mixes']}
            old={mix:next((r for r in existing if r.get('research_key')==key and r['status']=='complete'),None) for mix,key in keys.items()}
            fitted=None
            if not all(old.values()):
                if time.perf_counter()-start>plan['budget_seconds']:raise TimeoutError('Hierarchical CPU campaign budget reached')
                write_json(RESEARCH/'hierarchical_progress.json',{'status':'fitting','track':track,'weight_power':power,'completed':len(results),'total':12,'official_test_used':False})
                stamp=datetime.now(timezone.utc).isoformat();t=time.perf_counter()
                gate=weighted_fit(make_estimator('lightgbm',42,plan['fixed_params']),x,gate_target,power)
                attack=weighted_fit(make_estimator('lightgbm',42,plan['fixed_params']),x[mask],attack_target,power)
                fitted=(gate,attack,time.perf_counter()-t,stamp)
            for mix in plan['mixes']:
                r=old[mix]
                if r is None:
                    gate,attack,seconds,stamp=fitted
                    bundle=HierarchicalBundle(base,gate,attack,mix,base.raw_features,engineered=base.engineered)
                    meta={'plan_sha256':sha256(file),'weight_power':power,'mix':mix,'gate_target':'0=Normal, 1=attack',
                          'attack_class_order':[CLASSES[i] for i in attack_indices],'shared_gate_attack_fit_seconds':seconds,
                          'fit_scope':'Only this track fitting rows; preprocessing reused from the same track training-only control',
                          'fixed_params':plan['fixed_params'],'official_test_used_for_this_campaign':False,
                          'probability_semantics':'Binary attack probability times conditional attack-class probability, then convex mixture'}
                    r=publish(bundle,'hierarchical',val,[record],meta,seconds,evaluation=track)
                    r.update(research_key=keys[mix],weight_power=power,started_at=stamp,train_rows=len(fit),
                             reproduction='python -m flowscope.hierarchical',train_seconds_scope='Control training plus shared binary/nine-class fit; the two mixture settings reuse identical fitted estimators')
                    write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
                results.append({'run_id':r['id'],'track':track,'weight_power':power,'mix':mix,'macro_f1':r['metrics']['macro_f1']})
                print(results[-1],flush=True)
    ranking=[]
    for power in plan['weight_powers']:
        for mix in plan['mixes']:
            runs={x['track']:x for x in results if x['weight_power']==power and x['mix']==mix}
            gains={track:runs[track]['macro_f1']-source['tracks'][track]['macro_f1'] for track in plan['tracks']}
            eligible=gains['order_validation']>=.005 and all(gains[t]>=-.005 for t in ['validation','group_validation'])
            ranking.append({'weight_power':power,'mix':mix,'tracks':runs,'gains':gains,'eligible_for_separate_seed_confirmation':eligible})
    ranking.sort(key=lambda r:(r['eligible_for_separate_seed_confirmation'],min(r['gains'].values()),r['gains']['order_validation']),reverse=True)
    result={'ranking':ranking,'completed_configurations':len(results),'plan_sha256':sha256(file),'elapsed_seconds':time.perf_counter()-start,'official_test_evaluated_for_this_campaign':False}
    write_json(RESEARCH/'hierarchical_development.json',result);write_json(RESEARCH/'hierarchical_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':print(run())

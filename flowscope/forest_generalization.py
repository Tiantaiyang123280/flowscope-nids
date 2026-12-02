"""Fixed-budget RF/ExtraTrees challenger selected jointly on three dev tracks."""
from datetime import datetime,timezone
from pathlib import Path
import time
from .experiments import train
from .io import read_json,write_json,sha256
from .paths import RESEARCH,ARTIFACTS


def run():
    params={'n_estimators':300,'max_features':.8,'min_samples_leaf':1,'n_jobs':4}
    control=next(x for x in read_json(RESEARCH/'semantic_masks_development.json')['ranking'] if x['mask']=='full')
    package=Path(__file__).parent
    plan={'families':['random_forest','extra_trees'],'weight_powers':[.25,.5,.75],
          'engineered_features':True,'params':params,'seed':42,'tracks':['validation','group_validation','order_validation'],
          'unique_parameter_recipes':6,'maximum_model_fits':18,'budget_seconds':5400,
          'selection':'Highest arithmetic mean Macro-F1 across the three fixed development tracks; no official-test use',
          'promotion':'Mean gain over the three LightGBM controls >= .005 AND order-track gain >= .005; then separate three-seed confirmation',
          'control_run_ids':{t:r['run_id'] for t,r in control['tracks'].items()},
          'code_sha256':{name:sha256(package/name) for name in ['forest_generalization.py','experiments.py','modeling.py','data.py','metrics.py']},
          'first_official_cohort_already_evaluated':True,'official_test_used_for_this_campaign':False,
          'declared_at':datetime.now(timezone.utc).isoformat()}
    file=RESEARCH/'forest_generalization_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Frozen forest campaign plan changed')
    existing=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')];start=time.perf_counter();results=[]
    for family in plan['families']:
        for power in plan['weight_powers']:
            for track in plan['tracks']:
                key=f'forest-generalization-v1-{sha256(file)[:12]}-{family}-w{power}-{track}'
                r=next((r for r in existing if r.get('research_key')==key and r['status']=='complete'),None)
                if r is None:
                    if time.perf_counter()-start>plan['budget_seconds']:raise TimeoutError('Forest CPU budget reached')
                    write_json(RESEARCH/'forest_generalization_progress.json',{'status':'fitting','family':family,'weight_power':power,'track':track,'completed':len(results),'total':18,'official_test_used':False})
                    r=train(family,42,True,params,evaluation=track,weight_power=power)
                    r.update(research_key=key,forest_campaign_plan_sha256=sha256(file),reproduction='python -m flowscope.forest_generalization')
                    write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
                results.append({'run_id':r['id'],'model':family,'weight_power':power,'track':track,'macro_f1':r['metrics']['macro_f1']})
                print(results[-1],flush=True)
    ranking=[]
    for family in plan['families']:
        for power in plan['weight_powers']:
            runs={r['track']:r for r in results if r['model']==family and r['weight_power']==power}
            gains={t:runs[t]['macro_f1']-control['tracks'][t]['macro_f1'] for t in plan['tracks']};mean=sum(r['macro_f1'] for r in runs.values())/3;gain=sum(gains.values())/3
            ranking.append({'model':family,'weight_power':power,'tracks':runs,'mean_macro_f1':mean,'mean_gain':gain,'gains':gains,'eligible_for_separate_seed_confirmation':gain>=.005 and gains['order_validation']>=.005})
    ranking.sort(key=lambda r:r['mean_macro_f1'],reverse=True)
    result={'ranking':ranking,'plan_sha256':sha256(file),'elapsed_seconds':time.perf_counter()-start,'completed_model_fits':len(results),'official_test_evaluated_for_this_campaign':False}
    write_json(RESEARCH/'forest_generalization_development.json',result);write_json(RESEARCH/'forest_generalization_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':print(run())

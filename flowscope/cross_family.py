"""Revalidate existing first-round parameter configurations on record-order holdout."""
import hashlib
import json
from datetime import datetime,timezone
from .paths import ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .experiments import train


def run():
    summary=read_json(RESEARCH/'official_confirmation.json');freeze=read_json(summary['freeze_path'])
    all_rows=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
    chosen=[]
    for family in ['lightgbm','xgboost','catboost']:
        rows=sorted([r for r in all_rows if r.get('status')=='complete' and r.get('evaluation')=='validation' and r['model']==family and r['started_at']<freeze['frozen_at']],key=lambda r:r['metrics']['macro_f1'],reverse=True)
        seen=set()
        for r in rows:
            unique={k:v for k,v in r.get('params',{}).items() if k not in ['n_estimators','iterations','n_jobs','thread_count','_early_stopping_metric']}
            key=json.dumps([unique,r.get('engineered'),r.get('weight_power',0),r.get('selected_features')],sort_keys=True)
            if key in seen:continue
            chosen.append(r);seen.add(key)
            if len(seen)==3:break
    plan={'first_frozen_cohort':freeze['cohort_id'],'source_run_ids':[r['id'] for r in chosen],'selection':'Top three distinct original development configurations per boosting family, all created before first official freeze',
          'new_unique_parameter_configurations':0,'additional_track':'Within-class final-20%-in-file-order validation, not an established chronological test',
          'fitting_seed':42,'stopping':'Reuse source best iteration as maximum; original family-specific validation stopping rules',
          'promotion_margin_over_full_lightgbm_control':.005,'official_test_used_for_revalidation':False,'earlier_official_cohort_already_opened':True,
          'declared_at':datetime.now(timezone.utc).isoformat()}
    file=RESEARCH/'cross_family_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Cross-family plan must not change')
    results=[]
    for source in chosen:
        key='cross-family-order-v1-'+hashlib.sha256((sha256(file)+source['id']).encode()).hexdigest()[:14]
        previous=next((r for r in all_rows if r.get('research_key')==key and r['status']=='complete'),None)
        write_json(RESEARCH/'cross_family_progress.json',{'status':'order_revalidation','model':source['model'],'source_run_id':source['id'],'completed':len(results),'total':len(chosen),'official_test_used':False})
        if previous:r=previous
        else:
            params=dict(source['params']);params['iterations' if source['model']=='catboost' else 'n_estimators']=source.get('best_iteration') or params.get('iterations' if source['model']=='catboost' else 'n_estimators',600)
            r=train(source['model'],42,source.get('engineered',False),params,evaluation='order_validation',selected=source.get('selected_features'),weight_power=source.get('weight_power',0))
            r.update(research_key=key,source_random_validation_run_id=source['id'],cross_family_plan_sha256=sha256(file));write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
        results.append({'run_id':r['id'],'source_run_id':source['id'],'model':source['model'],'order_macro_f1':r['metrics']['macro_f1'],'original_random_macro_f1':source['metrics']['macro_f1']})
    ranking=sorted(results,key=lambda r:r['order_macro_f1'],reverse=True)
    semantic=read_json(RESEARCH/'semantic_masks_development.json');control=next(x for x in semantic['ranking'] if x['mask']=='full')['tracks']['order_validation']['macro_f1']
    margin=ranking[0]['order_macro_f1']-control
    result={'ranking':ranking,'full_lightgbm_control_order_macro_f1':control,'promotion_margin':margin,'eligible_for_separate_seed_confirmation':margin>=.005,
            'plan_sha256':sha256(file),'official_test_evaluated_for_this_campaign':False}
    write_json(RESEARCH/'cross_family_development.json',result);write_json(RESEARCH/'cross_family_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))

"""Predeclared semantic feature masks on three training-only development tracks."""
import json
import hashlib
from datetime import datetime,timezone
from .paths import ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .data import load_development,ensure_order_split
from .modeling import features
from .experiments import train


def run():
    source=read_json(ARTIFACTS/'runs/lightgbm-fe-42-df2dd39/run.json')
    fit,_,schema=load_development();ensure_order_split()
    columns=features(fit.head(1),schema['features'],True).columns.tolist()
    seq={'stcpb','dtcpb'};ttl={'sttl','dttl','fe_ttl_gap'};context={c for c in columns if c.startswith('ct_')}|{'fe_context_locality'}
    exclusions={'full':set(),'without_tcp_sequence':seq,'without_tcp_sequence_ttl':seq|ttl,'without_context_counts':context,'stable_core':seq|ttl|context}
    masks={name:[c for c in columns if c not in excluded] for name,excluded in exclusions.items()}
    parameters={**source['params'],'n_estimators':source['best_iteration'],'n_jobs':4}
    plan={'source_run_id':source['id'],'masks':masks,'params':parameters,'weight_power':source['weight_power'],'screening_seed':42,
          'tracks':['validation','group_validation','order_validation'],'selection':'Maximize minimum Macro-F1 across the three declared development tracks',
          'promotion_margin_over_full_mask':.005,'fit_scope':'Official training partition only; preprocessing fit independently inside each track',
          'stopping':'Same Macro-F1 early stopping rule and fixed maximum boosting count in every mask/track',
          'official_test_used_for_screening':False,'earlier_official_cohort_already_opened':True,'not_added_to_existing_frozen_cohort':True,
          'declared_at':datetime.now(timezone.utc).isoformat()}
    file=RESEARCH/'semantic_masks_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Semantic mask plan must not change')
    records=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')];results={};done=0
    for name,selected in masks.items():
        results[name]={}
        for evaluation in plan['tracks']:
            key='semantic-mask-v1-'+hashlib.sha256((sha256(file)+name+evaluation).encode()).hexdigest()[:16]
            write_json(RESEARCH/'generalization_progress.json',{'status':'development_mask_screening','mask':name,'evaluation':evaluation,'completed':done,'total':15,'official_test_used_for_screening':False})
            r=next((r for r in records if r.get('research_key')==key and r['status']=='complete'),None)
            if not r:
                r=train('lightgbm',42,True,parameters,evaluation=evaluation,selected=None if name=='full' else selected,weight_power=source['weight_power'])
                r.update(research_key=key,semantic_mask=name,semantic_mask_plan_sha256=sha256(file))
                write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
            results[name][evaluation]={'run_id':r['id'],'macro_f1':r['metrics']['macro_f1'],'feature_count':r['feature_count']};done+=1
    ranking=sorted([{'mask':name,'minimum_macro_f1':min(r['macro_f1'] for r in tracks.values()),'tracks':tracks} for name,tracks in results.items()],key=lambda x:x['minimum_macro_f1'],reverse=True)
    control=next(r for r in ranking if r['mask']=='full');best=ranking[0]
    result={'plan_sha256':sha256(file),'ranking':ranking,'best_mask':best['mask'],'promotion_margin':best['minimum_macro_f1']-control['minimum_macro_f1'],
            'eligible_for_separate_seed_confirmation':best['mask']!='full' and best['minimum_macro_f1']-control['minimum_macro_f1']>=.005,
            'official_test_evaluated_in_this_campaign':False,'finished_at':datetime.now(timezone.utc).isoformat()}
    write_json(RESEARCH/'semantic_masks_development.json',result);write_json(RESEARCH/'generalization_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))

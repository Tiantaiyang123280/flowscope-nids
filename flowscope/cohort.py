"""Configuration-bound, predeclared multi-seed official confirmation cohort.

The outer development set chooses candidates. Frozen OOF decision biases were
learned only inside development training. No test labels enter fitting or selection.
"""
import argparse
from .modeling import load_bundle
import json
import time
import uuid
import traceback
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import psutil
from .paths import ROOT,DATA,ARTIFACTS,RESEARCH,ensure_dirs
from .io import read_json,write_json,sha256
from .data import CLASSES
from .experiments import train
from .selection import select_and_evaluate
from .modeling import VotingBundle,AdjustedBundle,input_feature_counts
from .metrics import evaluate,paired_bootstrap,paired_feature_group_bootstrap

SEEDS=[42,2025,2026]
FAMILIES=['logistic','mlp','random_forest','extra_trees','lightgbm','xgboost','catboost']
TRAIN_KEYS=['name','seed','engineered','params','selected','weight_power']
def now():return datetime.now(timezone.utc).isoformat()
def all_runs():return [read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]

def config(source,seed):
    params=dict(source.get('params') or {})
    if source['model'] in FAMILIES[2:] and source.get('best_iteration'):
        params['iterations' if source['model']=='catboost' else 'n_estimators']=source['best_iteration']
    if source['model']=='tabm' and source.get('best_iteration'):params['epochs']=source['best_iteration']
    return {'name':source['model'],'seed':seed,'engineered':source.get('engineered',False),'params':params,
            'selected':source.get('selected_features'),'weight_power':source.get('weight_power',0)}

def development_confirmation(source,seed,evaluation):
    key=f'candidate-confirmation-v2-{source["id"]}-{seed}-{evaluation}'
    legacy=f'group-confirmation-v1-{source["id"]}-{seed}' if evaluation=='group_validation' else None
    existing=next((r for r in all_runs() if r.get('research_key') in [key,legacy] and r.get('research_key') is not None and r['status']=='complete'),None)
    if existing:return existing
    r=train(source['model'],seed,source.get('engineered',False),source.get('params'),evaluation=evaluation,selected=source.get('selected_features'),weight_power=source.get('weight_power',0))
    r['research_key']=key;write_json(ARTIFACTS/'runs'/r['id']/'run.json',r);return r

def wait_for_research(pid):
    try:
        process=psutil.Process(pid);created=process.create_time()
        if 'flowscope.research' not in ' '.join(process.cmdline()):raise RuntimeError('Research process identity differs')
    except psutil.NoSuchProcess:process=None;created=None
    while process:
        try:
            if process.create_time()!=created or not process.is_running() or process.status()==psutil.STATUS_ZOMBIE:break
        except psutil.NoSuchProcess:break
        write_json(RESEARCH/'confirmation_progress.json',{'status':'waiting_for_verified_research_process','pid':pid,'process_created_at':created,'checked_at':now()})
        time.sleep(10)
    if read_json(RESEARCH/'research_progress.json',{}).get('status')!='cycle_complete':
        raise RuntimeError('Research ended without successful completion; test remains sealed')
    while True:
        additional=read_json(RESEARCH/'additional_research.json',{})
        if not additional:break
        if additional.get('status')=='complete':break
        if additional.get('status')!='running':raise RuntimeError('Additional declared research needs review; test remains sealed')
        try:
            extra=psutil.Process(additional['pid'])
            if abs(extra.create_time()-additional['created_at'])>.001 or not extra.is_running():raise RuntimeError('Additional research process identity differs')
        except psutil.NoSuchProcess:raise RuntimeError('Additional research process stopped without completion')
        write_json(RESEARCH/'confirmation_progress.json',{'status':'waiting_for_additional_research','name':additional['name'],'pid':additional['pid'],'checked_at':now()})
        time.sleep(10)

def make_freeze(replay=None):
    ensure_dirs()
    if replay:
        freeze=read_json(replay)
        if freeze.get('schema_version')!=2:raise ValueError('Only schema-v2 cohort replay is supported')
        old_id=freeze['cohort_id'];new_id='official-v2-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:5]
        def remap(value):
            if isinstance(value,str):return value.replace(old_id,new_id)
            if isinstance(value,list):return [remap(v) for v in value]
            if isinstance(value,dict):return {remap(k):remap(v) for k,v in value.items()}
            return value
        freeze=remap(freeze);freeze.update(frozen_at=now(),replay_of_sha256=sha256(replay))
    else:
        completed=[r for r in all_runs() if r['status']=='complete' and r['evaluation']=='validation']
        candidate=max([r for r in completed if r['model'] in FAMILIES[2:]],key=lambda r:r['metrics']['macro_f1'])
        write_json(RESEARCH/'confirmation_progress.json',{'status':'train_only_feature_selection','source_run_id':candidate['id']})
        select_and_evaluate(candidate)
        completed=[r for r in all_runs() if r['status']=='complete' and r['evaluation']=='validation']
        candidate=max([r for r in completed if r['model'] in FAMILIES[2:]],key=lambda r:r['metrics']['macro_f1'])
        confirmations=[candidate]
        for seed in SEEDS[1:]:
            write_json(RESEARCH/'confirmation_progress.json',{'status':'development_seed_confirmation','seed':seed,'source_run_id':candidate['id']})
            confirmations.append(development_confirmation(candidate,seed,'validation'))
        values=[r['metrics']['macro_f1'] for r in confirmations]
        write_json(RESEARCH/'validation_seed_confirmation.json',{'source_run_id':candidate['id'],'run_ids':[r['id'] for r in confirmations],
                   'macro_f1_mean':float(np.mean(values)),'macro_f1_sample_std':float(np.std(values,ddof=1)),'official_test_used':False})
        for seed in SEEDS:
            write_json(RESEARCH/'confirmation_progress.json',{'status':'strict_group_confirmation','seed':seed})
            development_confirmation(candidate,seed,'group_validation')
        baselines=[]
        for family in FAMILIES:
            eligible=[r for r in completed if r['model']==family and not r.get('engineered') and not r.get('weight_power',0) and not r.get('selected_features')]
            if not eligible:raise RuntimeError('Missing baseline '+family)
            baselines.append(min(eligible,key=lambda r:r['started_at']))
        reference=max(baselines,key=lambda r:r['metrics']['macro_f1'])
        derived=[r for r in completed if r['model'] in ['decision_adjusted','minority_expert'] and r.get('ensemble_metadata')]
        derived=max(derived,key=lambda r:r['metrics']['macro_f1']) if derived else None
        cohort='official-v2-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:5]
        configs={};lookup={};sources=set()
        def add(source,seed,role):
            cfg=config(source,seed);key=json.dumps(cfg,sort_keys=True)
            if key not in lookup:
                id=f'{cohort}-{len(configs):02d}-{source["model"]}-{seed}'
                lookup[key]=id;configs[id]={**cfg,'roles':[],'source_run_ids':[]}
            id=lookup[key]
            if role not in configs[id]['roles']:configs[id]['roles'].append(role)
            if source['id'] not in configs[id]['source_run_ids']:configs[id]['source_run_ids'].append(source['id'])
            sources.add(source['id']);return id
        for source in baselines:
            for seed in SEEDS:add(source,seed,'baseline')
        tree_ids=[add(r,r['seed'],'challenger') for r in confirmations]
        neural_rows=[r for r in completed if r['model']=='tabm']
        neural=max(neural_rows,key=lambda r:r['metrics']['macro_f1']) if neural_rows else None
        neural_ids=[add(neural,seed,'neural_challenger') for seed in SEEDS] if neural else []
        robust_rows=[r for r in completed if r['model']=='prior_robust' and r.get('ensemble_metadata',{}).get('predeclaration_sha256')]
        robust=max(robust_rows,key=lambda r:r['metrics']['macro_f1']) if robust_rows else None
        specs=[];derived_groups={}
        def add_derived(source,design):
            source_records=[read_json(ARTIFACTS/'runs'/id/'run.json') for id in source['source_run_ids']]
            if any(r['evaluation']!='validation' or r['status']!='complete' for r in source_records):raise ValueError('Fusion components must be completed developer-only models')
            meta=source['ensemble_metadata']
            if source['model'] in ['decision_adjusted','prior_robust'] and meta.get('decision_tuning_uses_outer_validation_labels') is not False:raise ValueError('Fusion bias provenance is not training-only')
            members=[]
            for seed in SEEDS:
                spec={'id':f'{cohort}-{source["model"].replace("_","-")}-{seed}','seed':seed,'model':source['model'],'design':design,
                              'member_run_ids':[add(r,seed,'fusion_component') for r in source_records],
                              'source_validation_run_id':source['id']}
                if source['model'] in ['decision_adjusted','prior_robust']:spec.update({'bias':meta['bias'],
                              'decision_bias_fit':'Frozen three-fold OOF predictions of 140272 development-training records, seed42; held fixed across final fitting seeds',
                              'oof_sha256':meta['oof_sha256'],'shared_oof_fit_seconds':meta.get('oof_fit_seconds')})
                else:spec.update({k:meta[k] for k in ['group_classes','expert_params','weight_power','mix','fit_scope']})
                if source['model']=='prior_robust':spec.update({k:meta[k] for k in ['synthetic_normal_priors','predeclaration_sha256','fit_scope']})
                specs.append(spec);members.append(spec['id'])
            sources.add(source['id']);derived_groups[design]=members
        if derived:add_derived(derived,'fusion-seed-voting')
        if robust:add_derived(robust,'prior-robust-seed-voting')
        ensemble_ids={name:cohort+'-'+name for name in ['tree-seed-voting','reference-seed-voting']+list(derived_groups)+(['tabm-seed-voting'] if neural_ids else [])}
        validation_scores={'tree-seed-voting':candidate['metrics']['macro_f1']}
        if derived:validation_scores['fusion-seed-voting']=derived['metrics']['macro_f1']
        if robust:validation_scores['prior-robust-seed-voting']=robust['metrics']['macro_f1']
        if neural:validation_scores['tabm-seed-voting']=neural['metrics']['macro_f1']
        primary=max(validation_scores,key=validation_scores.get)
        schema=read_json(DATA/'processed/unsw-nb15/manifest.json')
        freeze={'schema_version':2,'cohort_id':cohort,'frozen_at':now(),'dataset':'UNSW-NB15','task':'official 10-class','train_rows':175341,'test_rows':82332,
                'seeds':SEEDS,'classes':CLASSES.copy(),'raw_features':schema['features'],'configs':configs,'derived_specs':specs,'derived_groups':derived_groups,'ensemble_ids':ensemble_ids,'tree_run_ids':tree_ids,'neural_run_ids':neural_ids,
                'primary_design':primary,'primary_ensemble_id':ensemble_ids[primary],
                'selection_validation_scores':validation_scores,
                'allowed_run_ids':list(configs)+[s['id'] for s in specs]+list(ensemble_ids.values()),
                'reference_model':reference['model'],'candidate_model':candidate['model'],'validation_source_run_ids':sorted(sources),
                'selection_rule':'Best tree after train-only feature selections; strongest training-only conditional expert or OOF decision-adjusted candidate, plus the synthetic-prior stress candidate, predeclared. Primary chosen only by ordinary development macro-F1 before test. All seven baselines and candidates use three fitting seeds. Synthetic prior grid is not measured test-label prevalence.',
                'raw_data_checksums':{k:v['sha256'] for k,v in schema['source_manifest']['files'].items()},
                'processed_checksums':{role:sha256(DATA/'processed/unsw-nb15'/f'official_{role}.parquet') for role in ['train','test']},
                'replay_of_sha256':None,'sota_claim_allowed':False}
    file=RESEARCH/'freezes'/(freeze['cohort_id']+'.json')
    if file.exists():raise ValueError('Freeze manifests must not be overwritten')
    write_json(file,freeze);return file,freeze

def validate_freeze(freeze):
    if freeze.get('schema_version')!=2 or not freeze.get('frozen_at'):raise ValueError('Frozen schema-v2 cohort required')
    configured=set(freeze.get('configs',{}));derived=freeze.get('derived_specs',[])
    for spec in derived:
        if any(id not in configured for id in spec['member_run_ids']):raise ValueError('Derived component is absent from frozen configurations')
        if spec.get('model','decision_adjusted') in ['decision_adjusted','prior_robust']:
            if len(spec.get('bias',[]))!=len(CLASSES) or not np.isfinite(spec['bias']).all():raise ValueError('Invalid frozen class-decision biases')
        elif spec['model']=='minority_expert':
            if len(spec['member_run_ids'])!=1 or not 0<=spec['mix']<=1 or len(set(spec['group_classes']))<2 or not set(spec['group_classes']).issubset(CLASSES):raise ValueError('Invalid frozen conditional expert')
        else:raise ValueError('Unsupported derived model')
    if freeze.get('classes')!=CLASSES:raise ValueError('Frozen class mapping differs')
    if freeze.get('derived_groups'):
        grouped=[id for ids in freeze['derived_groups'].values() for id in ids]
        if len(grouped)!=len(set(grouped)) or set(grouped)!={s['id'] for s in derived}:raise ValueError('Derived design membership differs from frozen candidates')
        for name,ids in freeze['derived_groups'].items():
            if name not in freeze['ensemble_ids'] or sorted(s['seed'] for s in derived if s['id'] in ids)!=SEEDS:raise ValueError('Each derived design requires three declared seeds')
    ids=list(configured)+[s['id'] for s in derived]+list(freeze.get('ensemble_ids',{}).values())
    if len(ids)!=len(set(ids)) or set(ids)!=set(freeze.get('allowed_run_ids',[])):raise ValueError('Frozen evaluation IDs differ from the complete predeclared cohort')
    if freeze.get('primary_ensemble_id') not in freeze.get('ensemble_ids',{}).values():raise ValueError('Primary design was not predeclared')
    if freeze.get('neural_run_ids'):
        neural=[freeze['configs'].get(id,{}) for id in freeze['neural_run_ids']]
        if sorted(r.get('seed',-1) for r in neural)!=SEEDS or any(r.get('name')!='tabm' or 'neural_challenger' not in r.get('roles',[]) for r in neural):raise ValueError('Neural challenger requires three declared fitting seeds')
    for family in FAMILIES:
        seeds=[cfg['seed'] for cfg in freeze['configs'].values() if cfg['name']==family and 'baseline' in cfg['roles']]
        if sorted(seeds)!=SEEDS:raise ValueError('Every baseline requires three frozen fitting seeds')

def official(file):
    freeze=read_json(file);validate_freeze(freeze)
    cohort_start=time.perf_counter()
    frozen_sha=sha256(file)
    for role in ['train','test']:
        if sha256(DATA/'processed/unsw-nb15'/f'official_{role}.parquet')!=freeze['processed_checksums'][role]:raise ValueError('Data changed after candidate freeze')
    results=[]
    for id,cfg in freeze['configs'].items():
        write_json(RESEARCH/'confirmation_progress.json',{'status':'official_test_frozen_cohort','cohort_id':freeze['cohort_id'],'current_run':id,'completed':len(results),'total':len(freeze['allowed_run_ids'])})
        existing=read_json(ARTIFACTS/'runs'/id/'run.json')
        if existing and existing['status']=='complete':
            if existing.get('freeze_sha256')!=frozen_sha:raise ValueError('Existing test result is bound to another freeze')
            r=existing
        else:r=train(**{k:cfg[k] for k in TRAIN_KEYS},run_id=id,evaluation='official_test',frozen=file)
        r.update(cohort_id=freeze['cohort_id'],confirmation_roles=cfg['roles'],confirmation_role=cfg['roles'][0])
        write_json(ARTIFACTS/'runs'/id/'run.json',r);results.append(r)
    test=pd.read_parquet(DATA/'processed/unsw-nb15/official_test.parquet');y=np.array([CLASSES.index(c) for c in test.attack_cat])
    records={r['id']:r for r in results}
    def publish(model,id,kind,seed,members,metadata=None):
        if id not in freeze['allowed_run_ids']:raise ValueError('Derived evaluation is not predeclared')
        old=read_json(ARTIFACTS/'runs'/id/'run.json')
        if old and old.get('status')=='complete':
            if old.get('freeze_sha256')!=frozen_sha:raise ValueError('Derived result freeze mismatch')
            records[id]=old;results.append(old);return old
        model.metadata={'run_id':id,'evaluation':'official_test','cohort_id':freeze['cohort_id'],'freeze_sha256':frozen_sha,**(metadata or {})}
        start=time.perf_counter();proba=model.predict_proba(test);seconds=time.perf_counter()-start
        m=ARTIFACTS/'models'/(id+'.joblib');joblib.dump(model,m,compress=3)
        prediction=pd.DataFrame({'source_id':test.id.to_numpy(),'truth':y,'prediction':proba.argmax(axis=1),'confidence':proba.max(axis=1)})
        for i,c in enumerate(CLASSES):prediction['p_'+c]=proba[:,i]
        p=ARTIFACTS/'predictions'/(id+'.parquet');prediction.to_parquet(p,index=False)
        r={'id':id,'model':kind,'seed':seed,'evaluation':'official_test','status':'complete','started_at':now(),'finished_at':now(),
           'engineered':any(records[x].get('engineered') for x in members),'feature_count':max(input_feature_counts(model)),
           'raw_feature_count':len(model.raw_features),'feature_count_scope':'Selected raw/engineered columns before encoding; ensembles report maximum across components','train_rows':175341,'evaluation_rows':len(test),
           'metrics':evaluate(y,proba,CLASSES),'importance':[],'model_path':str(m),'prediction_path':str(p),'model_bytes':m.stat().st_size,
           'inference_seconds':seconds,'rows_per_second':len(test)/max(seconds,1e-9),'train_seconds':sum(records[x].get('train_seconds') or 0 for x in members)+(metadata or {}).get('additional_fit_seconds',0),
           'train_seconds_scope':'Full-data base refits and conditional expert fit; shared earlier OOF cost, if any, is disclosed separately in ensemble_metadata',
           'sota_status':'not_verified','cohort_id':freeze['cohort_id'],'confirmation_role':metadata.get('confirmation_role') if metadata else 'seed_ensemble',
           'freeze_sha256':frozen_sha,'source_run_ids':members,'reproduction':f'python -m flowscope.finalize --replay "{file}"',
           'ensemble_metadata':metadata or {}}
        write_json(ARTIFACTS/'runs'/id/'run.json',r);records[id]=r;results.append(r);return r
    for spec in freeze['derived_specs']:
        if spec['model'] in ['decision_adjusted','prior_robust']:
            vote=VotingBundle([load_bundle(records[x]['model_path']) for x in spec['member_run_ids']],load_bundle(records[spec['member_run_ids'][0]]['model_path']).raw_features)
            model=AdjustedBundle(vote,np.asarray(spec['bias']),vote.raw_features);extra={}
        else:
            from .specialists import fit_expert
            base=load_bundle(records[spec['member_run_ids'][0]]['model_path'])
            full_train=pd.read_parquet(DATA/'processed/unsw-nb15/official_train.parquet')
            model,seconds=fit_expert(base,full_train,spec['seed'],spec['expert_params'],spec['weight_power'],spec['mix'],spec['group_classes'])
            extra={'additional_fit_seconds':seconds,'fit_scope':'Full official training partition only, frozen conditional-expert parameters'}
        publish(model,spec['id'],spec['model'],spec['seed'],spec['member_run_ids'],{**spec,**extra,'confirmation_role':'fusion_challenger','probability_semantics':'Normalized combined scores; inspect independent calibration'})
    reference_ids=[r['id'] for r in results if r.get('model')==freeze['reference_model'] and 'baseline' in r.get('confirmation_roles',[])]
    ensembles={'tree-seed-voting':freeze['tree_run_ids'],'reference-seed-voting':reference_ids}
    if freeze['derived_specs']:ensembles.update(freeze.get('derived_groups') or {'fusion-seed-voting':[s['id'] for s in freeze['derived_specs']]})
    if freeze.get('neural_run_ids'):ensembles['tabm-seed-voting']=freeze['neural_run_ids']
    for name,members in ensembles.items():
        if len(members)!=3:raise ValueError('Exactly three fitting seeds required for '+name)
        models=[load_bundle(records[x]['model_path']) for x in members];model=VotingBundle(models,models[0].raw_features)
        publish(model,freeze['ensemble_ids'][name],'soft_voting',42,members,{'design':name,'confirmation_role':'reference_seed_ensemble' if name=='reference-seed-voting' else 'candidate_seed_ensemble','primary_predeclared':name==freeze['primary_design'],'seed_ensemble':SEEDS})
    primary=records[freeze['primary_ensemble_id']];reference=records[freeze['ensemble_ids']['reference-seed-voting']]
    first=pd.read_parquet(primary['prediction_path']);ref=pd.read_parquet(reference['prediction_path'])
    if not np.array_equal(first.source_id,ref.source_id) or not np.array_equal(first.truth,ref.truth):raise ValueError('Paired comparison row identity differs')
    paired=paired_bootstrap(y,first.prediction.to_numpy(),ref.prediction.to_numpy(),CLASSES)
    features=read_json(DATA/'processed/unsw-nb15/manifest.json')['features']
    groups=pd.util.hash_pandas_object(test[features],index=False).to_numpy()
    grouped=paired_feature_group_bootstrap(y,first.prediction.to_numpy(),ref.prediction.to_numpy(),groups,CLASSES)
    seed_stats={}
    for family in FAMILIES:
        rows=[r for r in results if r.get('model')==family and 'baseline' in r.get('confirmation_roles',[])]
        values=[r['metrics']['macro_f1'] for r in rows]
        seed_stats[family]={'run_ids':[r['id'] for r in rows],'macro_f1_mean':float(np.mean(values)),'macro_f1_sample_std':float(np.std(values,ddof=1))}
    for name,members in ensembles.items():
        values=[records[id]['metrics']['macro_f1'] for id in members]
        seed_stats[name]={'run_ids':members,'macro_f1_mean':float(np.mean(values)),'macro_f1_sample_std':float(np.std(values,ddof=1))}
    summary={'cohort_id':freeze['cohort_id'],'freeze_path':str(file),'freeze_sha256':frozen_sha,'run_ids':[r['id'] for r in results],
             'predeclared_primary_design':freeze['primary_design'],'primary_run_id':primary['id'],'primary_macro_f1':primary['metrics']['macro_f1'],
             'reference_run_id':reference['id'],'paired_bootstrap':paired,'paired_feature_group_bootstrap':grouped,'seed_statistics':seed_stats,
             'evaluation_rounds':[{'cohort_id':p.stem,'freeze_sha256':sha256(p)} for p in (RESEARCH/'freezes').glob('*.json')],
             'cohort_elapsed_seconds':time.perf_counter()-cohort_start,'sota_status':'pending_same_protocol_public_best_review','sota_claim_allowed':False,'finished_at':now()}
    write_json(RESEARCH/'official_confirmation.json',summary)
    write_json(RESEARCH/'confirmation_progress.json',{'status':'official_cohort_complete_sota_review_pending',**summary})
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--replay');p.add_argument('--resume-freeze');a=p.parse_args()
    try:
        if a.wait_pid:wait_for_research(a.wait_pid)
        file=Path(a.resume_freeze) if a.resume_freeze else make_freeze(a.replay)[0]
        print(json.dumps(official(file),ensure_ascii=False,indent=2))
    except Exception as exc:
        previous=read_json(RESEARCH/'confirmation_progress.json',{})
        failure={'status':'confirmation_failed','failed_at':now(),'last_stage':previous,'error':str(exc),'traceback':traceback.format_exc(),
                 'official_evaluation_scope':'Only predeclared frozen IDs are permitted; partial results, if any, remain preserved'}
        write_json(RESEARCH/'confirmation_failures'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:5]+'.json'),failure)
        write_json(RESEARCH/'confirmation_progress.json',failure)
        raise

if __name__=='__main__':main()

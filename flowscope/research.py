"""Resumable, validation-only feature and hyperparameter research. No test access."""
import argparse
import json
import time
from datetime import datetime,timezone
import psutil
import optuna
from .paths import RESEARCH,ARTIFACTS,ensure_dirs
from .io import write_json,read_json
from .experiments import train


def wait_for_existing_training():
    while True:
        others=[]
        for p in psutil.process_iter(['pid','name','cmdline']):
            try:
                command=' '.join(p.info['cmdline'] or [])
                if p.pid!=psutil.Process().pid and p.info['name']=='python.exe' and 'flowscope.experiments train' in command:others.append(p.pid)
            except psutil.Error:pass
        if not others:return
        write_json(RESEARCH/'research_progress.json',{'status':'waiting_for_live_training','live_pids':others,'updated_at':datetime.now(timezone.utc).isoformat()})
        time.sleep(5)


def execute_once(key,**kwargs):
    records=list((ARTIFACTS/'runs').glob('*/run.json'))
    for p in records:
        r=read_json(p)
        if r.get('research_key')==key and r['status']=='complete':return r
    # Stable identity makes a terminated incomplete attempt visible; do not remove it.
    r=train(**kwargs)
    r['research_key']=key
    write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
    return r


def cycle(trials=30,timeout=28800,families=None):
    ensure_dirs();wait_for_existing_training()
    started=datetime.now(timezone.utc).isoformat()
    # Predefined ablations separate the effects of semantic features and class weighting.
    for family,engineered,power in [('lightgbm',True,0),('lightgbm',False,.5),('lightgbm',True,.5),('xgboost',True,0),('xgboost',False,.5),('xgboost',True,.5)]:
        key=f'ablation-v1-{family}-fe{int(engineered)}-w{power}'
        write_json(RESEARCH/'research_progress.json',{'status':'ablation','current':key,'started_at':started,'official_test_used':False})
        try:execute_once(key,name=family,seed=42,engineered=engineered,weight_power=power)
        except Exception as e:print(key,'FAILED',str(e),flush=True)
    for family in families or ['lightgbm','xgboost','catboost']:
        store='sqlite:///'+str(RESEARCH/'optuna.sqlite').replace('\\','/')
        study=optuna.create_study(study_name=f'unsw-validation-v1-{family}',storage=store,load_if_exists=True,direction='maximize',sampler=optuna.samplers.TPESampler(seed=42))
        def objective(trial):
            params={}
            if family=='lightgbm':
                params={'n_estimators':trial.suggest_int('n_estimators',400,1200,step=200),'learning_rate':trial.suggest_float('learning_rate',.015,.09,log=True),
                        'num_leaves':trial.suggest_categorical('num_leaves',[31,63,95,127]),'min_child_samples':trial.suggest_int('min_child_samples',4,80),
                        'reg_lambda':trial.suggest_float('reg_lambda',.1,15,log=True),'colsample_bytree':trial.suggest_float('colsample_bytree',.65,1)}
            elif family=='xgboost':
                params={'n_estimators':trial.suggest_int('n_estimators',400,1200,step=200),'learning_rate':trial.suggest_float('learning_rate',.025,.1,log=True),
                        'max_depth':trial.suggest_int('max_depth',4,10),'min_child_weight':trial.suggest_float('min_child_weight',.5,12,log=True),
                        'reg_lambda':trial.suggest_float('reg_lambda',.5,20,log=True),'colsample_bytree':trial.suggest_float('colsample_bytree',.7,1)}
            else:
                params={'iterations':trial.suggest_int('iterations',400,1000,step=200),'learning_rate':trial.suggest_float('learning_rate',.025,.12,log=True),
                        'depth':trial.suggest_int('depth',5,8),'l2_leaf_reg':trial.suggest_float('l2_leaf_reg',1,15,log=True)}
            engineered=trial.suggest_categorical('engineered',[False,True]);power=trial.suggest_categorical('weight_power',[0,.25,.5,.75])
            write_json(RESEARCH/'research_progress.json',{'status':'tuning','family':family,'trial':trial.number,'budget_trials':trials,'official_test_used':False,'started_at':started})
            r=execute_once(f'tune-v1-{family}-{trial.number}',name=family,seed=42,engineered=engineered,params=params,weight_power=power)
            trial.set_user_attr('run_id',r['id'])
            return r['metrics']['macro_f1']
        remaining=max(0,trials-len(study.trials))
        if remaining:study.optimize(objective,n_trials=remaining,timeout=timeout,catch=(ValueError,RuntimeError))
        if len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE])):
            write_json(RESEARCH/f'tuning_{family}.json',{'best_validation_macro_f1':study.best_value,'params':study.best_params,'run_id':study.best_trial.user_attrs.get('run_id'),'trials':len(study.trials),'official_test_used':False})
    completed=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
    eligible=[r for r in completed if r['status']=='complete' and r['evaluation']=='validation' and r['model'] in ['lightgbm','xgboost']]
    if eligible:
        best=max(eligible,key=lambda r:r['metrics']['macro_f1'])
        # Independent hashes define this confirmation track; no tuning on its validation scores.
        for seed in [42,2025,2026]:
            execute_once(f'group-confirmation-v1-{best["id"]}-{seed}',name=best['model'],seed=seed,engineered=best['engineered'],params=best.get('params'),weight_power=best.get('weight_power',0),evaluation='group_validation',selected=best.get('selected_features'))
    write_json(RESEARCH/'research_progress.json',{'status':'cycle_complete','started_at':started,'finished_at':datetime.now(timezone.utc).isoformat(),'official_test_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trials',type=int,default=30);p.add_argument('--timeout',type=int,default=28800);p.add_argument('--families',default='lightgbm,xgboost,catboost')
    a=p.parse_args();cycle(a.trials,a.timeout,a.families.split(','))

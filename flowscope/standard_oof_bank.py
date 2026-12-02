"""Uniform three-fold training OOF banks, independently inside each outer split."""
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import hashlib,time
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold

from .blocked_oof_focus import fit_source
from .context_stack_focus import get_bank
from .data import CLASSES,load_development
from .ensembles import fixed_fold_fit
from .io import read_json,write_json,sha256
from .paths import ARTIFACTS,RESEARCH,DATA

PLAN=RESEARCH/'standard_oof_bank_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-standard-oof-bank-v1'


def establish():
    evidence=read_json(RESEARCH/'ensemble_development.json')
    parents=[read_json(ARTIFACTS/'runs'/i/'run.json') for i in evidence['source_run_ids']]
    plan={'study':'unsw-standard-oof-bank-v1','source_run_ids':evidence['source_run_ids'],
        'source_records_sha256':[sha256(ARTIFACTS/'runs'/i/'run.json') for i in evidence['source_run_ids']],
        'inner_split':'StratifiedKFold3,shuffleTrue,random_state42 in every outer training partition',
        'source_parameters':'Original selected source parameters, original best tree counts, fixed four threads, no validation stopping',
        'random_bank_reused_sha256':evidence['oof_sha256'],'outer_roles':['validation','order_validation','group_validation'],
        'max_new_source_fits':21,'random_sources_reused':True,'existing_order_full_sources_reused':True,
        'processed_training_sha256':sha256(DATA/'processed/unsw-nb15/official_train.parquet'),
        'source_sha256':sha256(Path(__file__)),'source_fit_helper_sha256':sha256(Path(__file__).parent/'blocked_oof_focus.py'),
        'official_test_opened_in_this_campaign':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Uniform OOF bank plan changed')
    else:write_json(PLAN,plan)
    return parents


def bank(role):
    parents=establish()
    if role=='validation':return get_bank(role)
    started=time.perf_counter();train,val,schema=load_development(role)
    y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(train,y))
    folder=STUDY/role;folder.mkdir(parents=True,exist_ok=True);split_path=folder/'folds.npz'
    values={'source_id':train.id.to_numpy(),'truth':y}
    for f,(fit,hold) in enumerate(folds):values[f'fit{f}']=fit;values[f'hold{f}']=hold
    if split_path.exists():
        saved=np.load(split_path)
        for key,value in values.items():np.testing.assert_array_equal(saved[key],value)
    else:np.savez_compressed(split_path,**values)
    oof=np.zeros((len(train),3,10));full=[];paths=[];records=[]
    for m,parent in enumerate(parents):
        for f,(fit,hold) in enumerate(folds):
            write_json(RESEARCH/'standard_oof_bank_progress.json',{'status':'uniform_inner_oof_training','outer':role,
                'source_model':parent['model'],'fold':f+1,'folds':3,'completed_oof_fits':m*3+f,'oof_fits':9})
            p,record=fit_source(parent,train,y,fit,hold,folder/f'source{m}/fold{f}',sha256(PLAN))
            oof[hold,m]=p;records.append(record)
        old_full=ARTIFACTS/'benchmarks/unsw-blocked-oof-focus-v1'/role/f'source{m}/full'
        if role=='order_validation' and (old_full/'fit.json').exists():
            original=ARTIFACTS/'benchmarks/unsw-blocked-oof-focus-v1'/role
            np.testing.assert_array_equal(np.load(original/'folds.npz')['source_id'],train.id)
            record=read_json(old_full/'fit.json');model_path=old_full/'model.joblib';pred_path=old_full/'validation.npz'
            if record['source_run_id']!=parent['id'] or record['fit_rows']!=len(train) or sha256(model_path)!=record['model_sha256'] or sha256(pred_path)!=record['predictions_sha256']:
                raise ValueError('Existing order full-source model cannot be reused')
            saved=np.load(pred_path);np.testing.assert_array_equal(saved['source_id'],val.id);np.testing.assert_array_equal(saved['truth'],truth)
            p=saved['probabilities']
        else:
            current=folder/f'source{m}/full';current.mkdir(parents=True,exist_ok=True);record=read_json(current/'fit.json')
            model_path,pred_path=current/'model.joblib',current/'validation.npz'
            if record and record.get('status')=='complete':
                if record['plan_sha256']!=sha256(PLAN) or sha256(model_path)!=record['model_sha256'] or sha256(pred_path)!=record['predictions_sha256']:raise ValueError('Uniform full-source cache changed')
                saved=np.load(pred_path);np.testing.assert_array_equal(saved['source_id'],val.id);np.testing.assert_array_equal(saved['truth'],truth);p=saved['probabilities']
            else:
                t=time.perf_counter();bundle=fixed_fold_fit(parent,train,y,schema['features']);p=bundle.predict_proba(val)
                joblib.dump(bundle,model_path,compress=3);np.savez_compressed(pred_path,source_id=val.id.to_numpy(),truth=truth,probabilities=p)
                record={'status':'complete','plan_sha256':sha256(PLAN),'source_run_id':parent['id'],'model_sha256':sha256(model_path),
                    'predictions_sha256':sha256(pred_path),'fit_rows':len(train),'held_rows':len(val),'fit_and_score_seconds':time.perf_counter()-t}
                write_json(current/'fit.json',record)
        full.append(p);paths.append(str(model_path));records.append(record)
        print('Uniform OOF source complete',role,parent['model'],flush=True)
    write_json(folder/'bank.json',{'status':'complete','outer':role,'plan_sha256':sha256(PLAN),'split_sha256':sha256(split_path),
        'training_source_id_sha256':hashlib.sha256(train.id.to_numpy().tobytes()).hexdigest(),'source_paths':paths,
        'fit_receipts':records,'elapsed_seconds':time.perf_counter()-started})
    write_json(RESEARCH/'standard_oof_bank_progress.json',{'status':'complete','outer':role,'oof_fits':9,'full_sources':3})
    return train,val,schema,y,truth,oof,np.stack(full,axis=1),paths


if __name__=='__main__':
    import sys
    role=sys.argv[1] if len(sys.argv)>1 else 'order_validation'
    if role not in ['validation','order_validation','group_validation']:raise ValueError('Unknown outer split')
    import_module('flowscope.standard_oof_bank').bank(role)

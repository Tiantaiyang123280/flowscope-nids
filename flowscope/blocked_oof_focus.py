"""Purged class-ordered OOF and worst-block affine decisions, order-screen first."""
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import psutil
from scipy.special import softmax

from .confusion_focus import SOURCES,canonical
from .data import CLASSES,load_development
from .ensembles import fixed_fold_fit,macro_fast
from .io import read_json,write_json,sha256
from .macro_decoder import MacroDecisionBundle,affine_fit,fit_calibrator,log_features,temperature_fit
from .metrics import evaluate
from .paths import ARTIFACTS,RESEARCH,DATA,resolve_record_path

PLAN=RESEARCH/'blocked_oof_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-blocked-oof-focus-v1'


def purged_class_blocks(frame,raw):
    y=frame.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    built=canonical(frame,raw);groups=pd.util.hash_pandas_object(built,index=False).to_numpy()
    if built.assign(_key=groups).drop_duplicates()._key.duplicated().any():raise ValueError('Training feature hash collision')
    block=np.empty(len(frame),dtype=int)
    for c in range(10):
        for b,positions in enumerate(np.array_split(np.flatnonzero(y==c),3)):block[positions]=b
    folds=[]
    for b in range(3):
        hold=np.flatnonzero(block==b)
        fit=np.flatnonzero((block!=b)&~np.isin(groups,np.unique(groups[hold])))
        if len(np.unique(y[fit]))!=10 or len(np.unique(y[hold]))!=10:raise ValueError('Purging removed a class from a training fold')
        if np.intersect1d(groups[fit],groups[hold]).size:raise ValueError('OOF exact feature group overlap')
        folds.append((fit,hold))
    return folds,block,groups


def worst_block_affine_fit(y,p,blocks,max_iterations=20):
    k=p.shape[1];a=np.ones(k);b=np.zeros(k)
    masks=[blocks==i for i in range(3)]
    def scores(aa,bb):
        pred=(p*aa+bb).argmax(axis=1)
        return np.array([macro_fast(y[m],pred[m]) for m in masks]),pred
    values,pred=scores(a,b);initial=values.copy();history=[]
    for iteration in range(max_iterations):
        mask=masks[int(values.argmin())];yy=y[mask];pp=pred[mask];n=len(yy)
        pi=np.bincount(yy,minlength=k)/n;rho=np.bincount(pp,minlength=k)/n
        tp=np.bincount(yy[yy==pp],minlength=k)/n
        proposed_a=1/np.maximum(pi+rho,1e-12);proposed_b=-tp/np.maximum(pi+rho,1e-12)**2
        scale=np.exp(np.log(proposed_a).mean());proposed_a/=scale;proposed_b/=scale
        best_key=(float(values.min()),float(values.mean()));winner=None
        for step in [1.,.5,.25,.125,.0625]:
            aa=(1-step)*a+step*proposed_a;bb=(1-step)*b+step*proposed_b
            vv,pr=scores(aa,bb);key=(float(vv.min()),float(vv.mean()))
            if key[0]>best_key[0]+1e-7 or (abs(key[0]-best_key[0])<=1e-7 and key[1]>best_key[1]+1e-7):
                best_key=key;winner=(aa,bb,vv,pr,step)
        if winner is None:break
        a,b,values,pred,step=winner
        history.append({'iteration':iteration,'step':step,'training_block_macro_f1':values.tolist()})
    return a,b,{'initial_training_block_macro_f1':initial,'final_training_block_macro_f1':values,'history':history}


def establish_plan():
    ensemble=read_json(RESEARCH/'ensemble_development.json')
    parents=[read_json(ARTIFACTS/'runs'/i/'run.json') for i in ensemble['source_run_ids']]
    controls={t:read_json(ARTIFACTS/'runs'/i/'run.json') for t,i in SOURCES.items()}
    all_rows=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
    prior_order=max((r for r in all_rows if r.get('status')=='complete' and r.get('evaluation')=='order_validation'
        and r.get('study')!='unsw-blocked-oof-focus-v1'),key=lambda r:r['metrics']['macro_f1'])
    plan={'study':'unsw-blocked-oof-focus-v1','parent_random_run_ids':ensemble['source_run_ids'],
        'parent_models_sha256':[sha256(resolve_record_path(r['model_path'])) for r in parents],
        'outer_controls':SOURCES,'outer_control_sha256':{t:sha256(resolve_record_path(r['model_path'])) for t,r in controls.items()},
        'processed_training_sha256':sha256(DATA/'processed/unsw-nb15/official_train.parquet'),
        'folds':'Three contiguous segments within each TRAINING class in original file order; purge all matching42-feature groups from the other two segments',
        'fold_identifiers_are_prediction_inputs':False,'full_source_refits_per_outer':3,'source_oof_refits_per_outer':9,
        'base_parameters':'Reuse original source configuration and best tree count; no validation early stopping',
        'calibration':'Log-probability logistic C1, purged block cross-calibration plus full training-OOF refit',
        'decoders':['calibrated_argmax','mean_affine','worst_block_affine'],'mixes':[.5,1.],
        'affine_iterations':20,'screening_outer':'order_validation','screening_recipes':6,
        'prior_best_order_id':prior_order['id'],'prior_best_order_macro_f1':prior_order['metrics']['macro_f1'],
        'screen_gate':'Order Macro-F1>=fixed LightGBM control+.005 and >prior best order, with both Analysis/Backdoor F1>=fixed order control',
        'conditional_next_stages':'Freeze one screened decoder/mix, then refit independently on random and grouped outer tracks; no retuning',
        'final_development_gate':'Random Macro-F1>=.6806223676856077; group no worse than fixed control-.002; random Analysis/Backdoor F1>=registered retrieval reference',
        'maximum_full_source_and_oof_fits':36,'maximum_development_recipes':8,'boosting_hyperparameter_search_trials_added':0,
        'source_sha256':{n:sha256(Path(__file__).parent/n) for n in ['blocked_oof_focus.py','macro_decoder.py','ensembles.py']},
        'campaign_seconds_limit':3600,'process_tree_rss_gib_limit':20,
        'official_test_opened_in_this_campaign':False,'first_official_test_previously_opened':True,
        'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Blocked OOF plan changed')
    else:write_json(PLAN,plan)
    return read_json(PLAN),parents,controls


def fit_source(source,train,y,fit,hold,folder,plan_sha):
    folder.mkdir(parents=True,exist_ok=True);state_path=folder/'fit.json'
    weights_path,pred_path=folder/'model.joblib',folder/'held.npz';state=read_json(state_path)
    if state and state.get('status')=='complete':
        if state['plan_sha256']!=plan_sha or sha256(weights_path)!=state['model_sha256'] or sha256(pred_path)!=state['predictions_sha256']:
            raise ValueError('Cached blocked source artifacts changed')
        saved=np.load(pred_path)
        np.testing.assert_array_equal(saved['fit_indices'],fit);np.testing.assert_array_equal(saved['held_indices'],hold)
        np.testing.assert_array_equal(saved['source_id'],train.id.to_numpy()[hold])
        np.testing.assert_array_equal(saved['truth'],y[hold])
        return saved['probabilities'],state
    fit_start=time.perf_counter();raw=read_json(DATA/'processed/unsw-nb15/manifest.json')['features']
    bundle=fixed_fold_fit(source,train.iloc[fit],y[fit],raw)
    probabilities=bundle.predict_proba(train.iloc[hold])
    joblib.dump(bundle,weights_path,compress=3)
    np.savez_compressed(pred_path,fit_indices=fit,held_indices=hold,source_id=train.id.to_numpy()[hold],truth=y[hold],probabilities=probabilities)
    memory=psutil.Process().memory_info()
    state={'status':'complete','plan_sha256':plan_sha,'source_run_id':source['id'],'model_sha256':sha256(weights_path),
        'predictions_sha256':sha256(pred_path),'fit_rows':len(fit),'held_rows':len(hold),'fit_and_score_seconds':time.perf_counter()-fit_start,
        'peak_process_rss_mb':getattr(memory,'peak_wset',memory.rss)/1024**2}
    write_json(state_path,state);return probabilities,state


def outer_stage(role,parents,control,recipes):
    stage_start=time.perf_counter();train,val,schema=load_development(role)
    y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    folds,block,groups=purged_class_blocks(train,schema['features'])
    folder=STUDY/role;folder.mkdir(parents=True,exist_ok=True);split_path=folder/'folds.npz'
    split_values={'source_id':train.id.to_numpy(),'block':block,'groups':groups}
    for f,(fit,hold) in enumerate(folds):split_values[f'fit{f}']=fit;split_values[f'hold{f}']=hold
    if split_path.exists():
        saved=np.load(split_path)
        for key,value in split_values.items():np.testing.assert_array_equal(saved[key],value)
    else:np.savez_compressed(split_path,**split_values)
    oof=np.zeros((len(train),3,10));full_probabilities=[];paths=[];digests=[];fit_receipts=[]
    for m,parent in enumerate(parents):
        for f,(fit,hold) in enumerate(folds):
            write_json(RESEARCH/'blocked_oof_focus_progress.json',{'status':'purged_ordered_oof_training','outer':role,
                'source_model':parent['model'],'fold':f+1,'folds':3,'fit_rows':len(fit),'held_rows':len(hold),
                'completed_source_fits':len(fit_receipts),'source_fits_in_stage':12,'pid':psutil.Process().pid})
            probability,receipt=fit_source(parent,train,y,fit,hold,folder/f'source{m}'/f'fold{f}',sha256(PLAN))
            oof[hold,m]=probability;fit_receipts.append(receipt)
        full=folder/f'source{m}/full';full.mkdir(parents=True,exist_ok=True)
        record=read_json(full/'fit.json');weights_path=full/'model.joblib';pred_path=full/'validation.npz'
        if record and record.get('status')=='complete':
            if record['plan_sha256']!=sha256(PLAN) or sha256(weights_path)!=record['model_sha256'] or sha256(pred_path)!=record['predictions_sha256']:
                raise ValueError('Cached full outer model changed')
            saved=np.load(pred_path);np.testing.assert_array_equal(saved['source_id'],val.id);np.testing.assert_array_equal(saved['truth'],truth)
            probability=saved['probabilities']
        else:
            t=time.perf_counter();bundle=fixed_fold_fit(parent,train,y,schema['features']);probability=bundle.predict_proba(val)
            joblib.dump(bundle,weights_path,compress=3);np.savez_compressed(pred_path,source_id=val.id.to_numpy(),truth=truth,probabilities=probability)
            record={'status':'complete','plan_sha256':sha256(PLAN),'source_run_id':parent['id'],'model_sha256':sha256(weights_path),
                'predictions_sha256':sha256(pred_path),'fit_and_score_seconds':time.perf_counter()-t,'fit_rows':len(train),'held_rows':len(val)}
            write_json(full/'fit.json',record)
        full_probabilities.append(probability);paths.append(str(weights_path));digests.append(sha256(weights_path));fit_receipts.append(record)
        print('Completed purged OOF/full source',role,parent['model'],flush=True)
    p=oof.mean(axis=1);meta_path=folder/'meta.joblib';meta_state=read_json(folder/'meta.json')
    if meta_state and meta_state.get('status')=='complete':
        if meta_state['plan_sha256']!=sha256(PLAN) or sha256(meta_path)!=meta_state['model_sha256']:raise ValueError('Cached block meta-learner changed')
        meta=joblib.load(meta_path)
    else:
        write_json(RESEARCH/'blocked_oof_focus_progress.json',{'status':'purged_block_calibration','outer':role,'completed_source_fits':12})
        t=time.perf_counter();calibrated=np.zeros_like(p)
        for fit,hold in folds:
            calibrator=fit_calibrator(p[fit],y[fit]);calibrated[hold]=calibrator.predict_proba(log_features(p[hold]))
        calibrator=fit_calibrator(p,y);mean_a,mean_b,mean_details=affine_fit(y,calibrated)
        robust_a,robust_b,robust_details=worst_block_affine_fit(y,calibrated,block)
        meta={'calibrator':calibrator,'calibrated_training_oof':calibrated,'decoders':{
            'calibrated_argmax':{'slope':np.ones(10),'intercept':np.zeros(10),'temperature':1.,'affine':False,'details':{}},
            'mean_affine':{'slope':mean_a,'intercept':mean_b,'temperature':temperature_fit(y,calibrated*mean_a+mean_b),'affine':True,'details':mean_details},
            'worst_block_affine':{'slope':robust_a,'intercept':robust_b,'temperature':temperature_fit(y,calibrated*robust_a+robust_b),'affine':True,'details':robust_details}}}
        joblib.dump(meta,meta_path,compress=3);meta_state={'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(meta_path),'fit_seconds':time.perf_counter()-t}
        write_json(folder/'meta.json',meta_state)
    raw_val=np.mean(full_probabilities,axis=0);posterior=meta['calibrator'].predict_proba(log_features(raw_val))
    reference=pd.read_parquet(resolve_record_path(control['prediction_path']))
    np.testing.assert_array_equal(reference.source_id,val.id);np.testing.assert_array_equal(reference.truth,truth)
    reference_p=reference[['p_'+c for c in CLASSES]].to_numpy();rows=[]
    for decoder,mix in recipes:
        run_id=f'blocked_oof_focus-v1-{role}-{decoder}-m{mix}-42';destination=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(destination)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('Saved blocked recipe plan changed')
            for path,checksum in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(path))!=checksum:raise ValueError('Saved blocked recipe artifact changed')
            rows.append(old);continue
        decision=meta['decoders'][decoder];candidate=posterior
        if decision['affine']:candidate=softmax((posterior*decision['slope']+decision['intercept'])/decision['temperature'],axis=1)
        expected=(1-mix)*reference_p+mix*candidate
        bundle=MacroDecisionBundle(paths,digests,meta['calibrator'],decision['slope'],decision['intercept'],decision['temperature'],
            decision['affine'],control['model_path'],sha256(resolve_record_path(control['model_path'])),mix,schema['features'],
            metadata={'evaluation':role,'plan_sha256':sha256(PLAN),'source_kind':'purged_ordered_training_oof'})
        model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_path,compress=3)
        restored=joblib.load(model_path);t=time.perf_counter();actual=restored.predict_proba(val);infer=time.perf_counter()-t
        np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=0)
        np.testing.assert_array_equal(actual.argmax(axis=1),expected.argmax(axis=1))
        np.testing.assert_allclose(restored.predict_proba(val.iloc[:131].iloc[::-1]),actual[:131][::-1],atol=2e-7,rtol=0)
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':actual.argmax(axis=1),'confidence':actual.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=actual[:,c]
        prediction_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(prediction_path,index=False)
        memory=psutil.Process().memory_info()
        record={'id':run_id,'model':'blocked_robust_decoder','study':'unsw-blocked-oof-focus-v1','status':'complete','evaluation':role,'seed':42,
            'decoder':decoder,'mix':mix,'metrics':evaluate(truth,actual,CLASSES),'plan_sha256':sha256(PLAN),'split_sha256':sha256(split_path),
            'training_decision_details':decision['details'],'train_seconds':sum(r['fit_and_score_seconds'] for r in fit_receipts)+meta_state['fit_seconds'],
            'training_cost_scope':'Shared12 source/full/fold fits plus meta-calibration; six recipes reuse fitting',
            'inference_seconds':infer,'inference_cost_scope':'Cold deserialized composite, full raw validation frame, includes dependency loading',
            'peak_rss_mb':getattr(memory,'peak_wset',memory.rss)/1024**2,'memory_scope':'Process lifetime including previous source fits in this campaign',
            'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,
            'prediction_path':str(prediction_path),'prediction_sha256':sha256(prediction_path),'source_run_ids':[r['id'] for r in parents]+[control['id']],
            'raw_feature_count':42,'feature_count':55,'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),
            'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','started_at':datetime.now(timezone.utc).isoformat(),
            'finished_at':datetime.now(timezone.utc).isoformat(),'reproduction':'python scripts/research_tree_guard.py unsw-blocked'}
        write_json(destination,record);rows.append(record);print({'id':run_id,'macro_f1':record['metrics']['macro_f1']},flush=True)
    write_json(folder/'stage.json',{'status':'complete','role':role,'runs':[r['id'] for r in rows],
        'elapsed_seconds':time.perf_counter()-stage_start,'plan_sha256':sha256(PLAN)})
    return rows


def run():
    started=time.perf_counter();plan,parents,controls=establish_plan()
    recipes=[(d,m) for d in plan['decoders'] for m in plan['mixes']]
    order=outer_stage('order_validation',parents,controls['order_validation'],recipes)
    reference=controls['order_validation'];before={r['class']:r['f1'] for r in reference['metrics']['per_class']}
    eligible=[]
    for r in order:
        after={c['class']:c['f1'] for c in r['metrics']['per_class']}
        if (r['metrics']['macro_f1']>=reference['metrics']['macro_f1']+.005 and r['metrics']['macro_f1']>plan['prior_best_order_macro_f1']
            and all(after[c]>=before[c] for c in ['Analysis','Backdoor'])):eligible.append(r)
    result={'status':'complete','order_screening_recipes':len(order),'screening_passed':bool(eligible),
        'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in order),'prior_best_order_macro_f1':plan['prior_best_order_macro_f1'],
        'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    if eligible:
        chosen=max(eligible,key=lambda r:r['metrics']['macro_f1'])
        selection={'decoder':chosen['decoder'],'mix':chosen['mix'],'selected_from_order_id':chosen['id'],'plan_sha256':sha256(PLAN)}
        selection_path=STUDY/'selection.json'
        if selection_path.exists():
            if read_json(selection_path)!=selection:raise ValueError('Selected blocked recipe changed')
        else:write_json(selection_path,selection)
        chosen_recipes=[(chosen['decoder'],chosen['mix'])]
        random=outer_stage('validation',parents,controls['validation'],chosen_recipes)[0]
        group=outer_stage('group_validation',parents,controls['group_validation'],chosen_recipes)[0]
        reference=read_json(ARTIFACTS/'runs/retrieval_fusion-42-5840236/run.json')
        before={r['class']:r['f1'] for r in reference['metrics']['per_class']};after={r['class']:r['f1'] for r in random['metrics']['per_class']}
        final=(random['metrics']['macro_f1']>=.6806223676856077 and group['metrics']['macro_f1']>=controls['group_validation']['metrics']['macro_f1']-.002
            and all(after[c]>=before[c] for c in ['Analysis','Backdoor']))
        result.update(selected=selection,random_macro_f1=random['metrics']['macro_f1'],group_macro_f1=group['metrics']['macro_f1'],
            eligible_for_seed_confirmation=final,total_development_recipes=8)
    else:result.update(eligible_for_seed_confirmation=False,total_development_recipes=6)
    result['elapsed_seconds']=time.perf_counter()-started
    write_json(RESEARCH/'blocked_oof_focus_development.json',result);write_json(RESEARCH/'blocked_oof_focus_progress.json',result)
    return result


if __name__=='__main__':import_module('flowscope.blocked_oof_focus').run()

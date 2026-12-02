"""Smooth worst-block risk within each class, using training-only file blocks."""
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logsumexp,softmax
from .confusion_focus import SOURCES
from .data import CLASSES,load_development
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import load_bundle
from .weak_loss_focus import WeakLossBundle
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'group_risk_focus_plan.json'


def training_blocks(ids,y):
    blocks=np.empty(len(y),dtype=int)
    for c in np.unique(y):
        positions=np.flatnonzero(y==c);positions=positions[np.argsort(np.asarray(ids)[positions],kind='stable')]
        for b,indices in enumerate(np.array_split(positions,3)):blocks[indices]=3*int(c)+b
    return blocks


def robust_loss(raw,y,weights,groups,strength):
    n,k=raw.shape;p=softmax(raw,axis=1);gradient=p-np.eye(k)[y]
    ce=logsumexp(raw,axis=1)-raw[np.arange(n),y]
    if not strength:
        return float(np.mean(weights*ce)),weights[:,None]*gradient,2*weights[:,None]*p*(1-p)
    effective=np.empty(n);additional=np.empty(n);total=0.
    for c in np.unique(y):
        mask=y==c;unique=np.unique(groups[mask]);members=[np.flatnonzero(groups==g) for g in unique]
        if any(np.any(y[index]!=c) for index in members):raise ValueError('Risk groups must remain inside one training class')
        masses=np.array([weights[index].sum() for index in members]);class_mass=masses.sum()
        losses=np.array([np.average(ce[index],weights=weights[index]) for index in members])
        logits=np.log(masses/class_mass)+strength*losses;probability=softmax(logits)
        total+=class_mass*logsumexp(logits)/strength
        for index,mass,alpha in zip(members,masses,probability):
            effective[index]=class_mass*alpha*weights[index]/mass
            additional[index]=strength*effective[index]*(1-alpha)*weights[index]/mass
    # Twice the exact diagonal; cross-row and cross-class terms are not passed to the tree solver.
    curvature=2*(effective[:,None]*p*(1-p)+additional[:,None]*gradient**2)
    return float(total/n),effective[:,None]*gradient,np.maximum(curvature,1e-12)


def stage(role):
    train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');base=load_bundle(reference['model_path']);x=base.transform(train);groups=training_blocks(train.id,y)
    counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts))**.5;weights=weights[y]/weights[y].mean()
    params=dict(base.estimator.booster_.params)
    for key in ['num_iterations','n_estimators','num_boost_round','early_stopping_round','early_stopping_rounds','objective','metric']:params.pop(key,None)
    params.update(num_class=10,metric='None',verbosity=-1,num_threads=4,learning_rate=base.estimator.learning_rate*.5,seed=42)
    rows=[]
    for strength in [0.,1.]:
        run_id=f'group_risk_focus-v1-{role}-strength{strength}-42';dest=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(dest)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('Group-risk plan changed')
            for path,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(path))!=digest:raise ValueError('Group-risk artifact changed')
            rows.append(old);continue
        stamp=datetime.now(timezone.utc).isoformat();write_json(RESEARCH/'group_risk_focus_progress.json',{'status':'class_block_risk_training','outer':role,'strength':strength})
        def objective(raw,dataset):
            _,gradient,curvature=robust_loss(raw,y,weights,groups,strength);return gradient,curvature
        start=time.perf_counter();booster=lgb.train({**params,'objective':objective},lgb.Dataset(x,label=y,free_raw_data=False),num_boost_round=100,init_model=base.estimator.booster_);seconds=time.perf_counter()-start
        assert booster.num_trees()==base.estimator.booster_.num_trees()+1000
        bundle=WeakLossBundle(booster,base.preprocessor,schema['features'],selected=base.selected,engineered=True,metadata={'evaluation':role,'plan_sha256':sha256(PLAN)})
        start=time.perf_counter();p=bundle.predict_proba(val);inference=time.perf_counter()-start
        if not strength:
            old=read_json(ARTIFACTS/'runs'/f'weak_loss_focus-v1-{role}-soft0.0-42/run.json');saved=pd.read_parquet(resolve_record_path(old['prediction_path']))
            np.testing.assert_array_equal(saved.source_id,val.id);np.testing.assert_allclose(p,saved[['p_'+c for c in CLASSES]],atol=2e-7,rtol=0);np.testing.assert_array_equal(p.argmax(axis=1),saved.prediction)
        model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_path,compress=3)
        np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],atol=2e-7,rtol=0)
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
        path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(path,index=False)
        r={'id':run_id,'model':'class_block_robust_loss','study':'unsw-group-risk-focus-v1','status':'complete','evaluation':role,'seed':42,'strength':strength,
           'metrics':evaluate(truth,p,CLASSES),'train_seconds':seconds,'inference_seconds':inference,'raw_feature_count':42,'feature_count':55,'engineered':True,
           'train_rows':len(train),'evaluation_rows':len(val),'source_run_ids':[reference['id']],'training_blocks':30,
           'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,'prediction_path':str(path),'prediction_sha256':sha256(path),
           'plan_sha256':sha256(PLAN),'started_at':stamp,'finished_at':datetime.now(timezone.utc).isoformat(),'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-group-risk'}
        write_json(dest,r);rows.append(r);print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    return rows


def run():
    plan={'study':'unsw-group-risk-focus-v1','objective':'Class-mass-weighted logsumexp of three within-class file-block mean cross-entropies; block prior proportional to training weight mass; fixed temperature1.',
      'scientific_target':'Improve the weakest development split while maintaining random and group performance; distinct from the earlier random-score-maximization campaigns.',
      'blocks':'Three source-id-ordered contiguous blocks within each current training class; neither block nor id enters inference features. File order is not a timestamp.',
      'strengths':[0.,1.],'curvature':'Twice exact diagonal, omitting off-diagonal curvature; finite differences verify gradient and diagonal.',
      'fixed_training':'Same-track source warm start;100additional trees per class;half source learning rate; four threads; unchanged other parameters.',
      'controls':SOURCES,'screening_recipes':2,'maximum_development_recipes':6,
      'order_gate':'>=.5698788218057896 and both rare F1>=fixed order control-.005',
      'random_gate':'>=.6738266717224057 (registered reference-.002) and both rare F1>=fixed random LightGBM control-.005',
      'group_gate':'>=.6491016071673437 (fixed group control-.002) and both rare F1>=fixed group control-.005',
      'next_step':'If all gates pass, separate fixed three-seed development confirmation before any further official-test cohort.',
      'source_sha256':sha256(Path(__file__)),'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Group-risk plan changed')
    else:write_json(PLAN,plan)
    rows=stage('order_validation');result={'status':'complete','order_screening_passed':False,'eligible_for_seed_confirmation':False,'official_test_opened_in_this_campaign':False,'plan_sha256':sha256(PLAN)}
    for role,threshold in [('order_validation',.5698788218057896),('validation',.6738266717224057),('group_validation',.6491016071673437)]:
        if role!='order_validation':rows.extend(stage(role))
        candidate=next(r for r in rows if r['evaluation']==role and r['strength']==1.)
        ref=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');a={c['class']:c['f1'] for c in candidate['metrics']['per_class']};b={c['class']:c['f1'] for c in ref['metrics']['per_class']}
        good=candidate['metrics']['macro_f1']>=threshold and all(a[c]>=b[c]-.005 for c in ['Analysis','Backdoor'])
        result[role+'_macro_f1']=candidate['metrics']['macro_f1']
        if not good:break
        if role=='order_validation':result['order_screening_passed']=True
        if role=='group_validation':result['eligible_for_seed_confirmation']=True
    result['total_development_recipes']=len(rows);write_json(RESEARCH/'group_risk_focus_development.json',result);write_json(RESEARCH/'group_risk_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.group_risk_focus').run()

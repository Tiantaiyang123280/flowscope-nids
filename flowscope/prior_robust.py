"""Training-OOF decision learning under a predeclared normal-traffic prior grid.

The grid is a synthetic operating-condition stress test, not measured test-label
priors. Official benchmark scoring remains the ordinary unweighted Macro-F1.
"""
import hashlib
from datetime import datetime,timezone
import time
import numpy as np
from .paths import ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .data import load_development,CLASSES
from .modeling import AdjustedBundle,load_bundle
from .ensembles import publish

PRIORS=[.2,.4,.6,.8]

def stress_scores(y,pred):
    k=len(CLASSES);cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k).astype(float)
    current=float((y==0).mean());out=[]
    for normal_prior in PRIORS:
        weights=np.full(k,(1-normal_prior)/(1-current));weights[0]=normal_prior/current
        weighted=cm*weights[:,None];denominator=weighted.sum(axis=0)+weighted.sum(axis=1)
        f1=np.divide(2*np.diag(weighted),denominator,out=np.zeros(k),where=denominator>0)
        out.append({'synthetic_normal_prior':normal_prior,'macro_f1':float(f1.mean())})
    return out

def develop():
    if any(read_json(p).get('evaluation')=='official_test' for p in (ARTIFACTS/'runs').glob('*/run.json')):
        raise ValueError('This first-round stress design must be fixed before official-test evaluation')
    plan=RESEARCH/'prior_robust_predeclaration.json'
    if not plan.exists():write_json(plan,{'created_at':datetime.now(timezone.utc).isoformat(),'normal_prior_grid':PRIORS,
       'fit_role':'Development-training OOF only','hypothesis':'Learning decisions for a range of normal-traffic proportions can reduce sensitivity to class-prevalence change',
       'not_test_label_priors':True,'official_metric_unchanged':'unweighted fixed 10-class Macro-F1','official_test_used':False})
    evidence=read_json(RESEARCH/'ensemble_development.json');sources=evidence['source_run_ids'];key='-'.join(sources)
    path=ARTIFACTS/'predictions'/('oof-'+hashlib.sha256(key.encode()).hexdigest()[:12]+'.npz')
    fit,val,_=load_development();saved=np.load(path);y=np.array([CLASSES.index(c) for c in fit.attack_cat])
    if not np.array_equal(saved['source_id'],fit.id.to_numpy()) or not np.array_equal(saved['truth'],y):raise ValueError('OOF evidence identity differs')
    probability=saved['probabilities'].reshape(len(fit),len(sources),len(CLASSES)).mean(axis=1)
    logp=np.log(np.clip(probability,1e-12,1));bias=np.zeros(len(CLASSES))
    objective=lambda b:np.mean([r['macro_f1'] for r in stress_scores(y,(logp+b).argmax(axis=1))])-.0001*np.square(b).sum()
    initial=objective(bias);best=initial;start=time.perf_counter()
    for _ in range(3):
        changed=False
        for c in range(1,len(CLASSES)):
            original=bias[c];chosen=original
            for value in [-2,-1.5,-1,-.6,-.3,0,.3,.6,1,1.5,2]:
                bias[c]=value;score=objective(bias)
                if score>best+1e-7:best=score;chosen=value
            bias[c]=chosen;changed|=chosen!=original
        if not changed:break
    seconds=time.perf_counter()-start
    records=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
    source=next(r for r in records if r['model']=='soft_voting' and r['status']=='complete' and r.get('source_run_ids')==sources)
    voting=load_bundle(source['model_path']);model=AdjustedBundle(voting,bias,voting.raw_features,engineered=source.get('engineered',False))
    metadata={'base_run_ids':sources,'bias':bias.tolist(),'oof_sha256':sha256(path),'oof_fit_seconds':float(saved['fit_seconds']),
              'decision_tuning_uses_outer_validation_labels':False,'fit_scope':'Training-only OOF mean Macro-F1 across synthetic normal prior grid',
              'synthetic_normal_priors':PRIORS,'training_oof_stress_before':initial,'training_oof_stress_after':best,'predeclaration_sha256':sha256(plan),
              'probability_semantics':'Class-adjusted normalized decision scores; not independently calibrated'}
    source_records=[next(r for r in records if r['id']==id) for id in sources]
    r=publish(model,'prior_robust',val,source_records,metadata,float(saved['fit_seconds'])+seconds)
    r['reproduction']='python -m flowscope.prior_robust';write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
    truth=np.array([CLASSES.index(c) for c in val.attack_cat]);before=voting.predict_proba(val).argmax(axis=1);after=model.predict_proba(val).argmax(axis=1)
    write_json(RESEARCH/'prior_robust_development.json',{'run_id':r['id'],'source_run_id':source['id'],'raw_development_macro_f1':r['metrics']['macro_f1'],
              'development_stress_before':stress_scores(truth,before),'development_stress_after':stress_scores(truth,after),**metadata,'official_test_used':False})
    return r

if __name__=='__main__':develop()

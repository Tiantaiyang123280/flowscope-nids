"""Fit scalar temperature using cached training-only out-of-fold predictions."""
import hashlib
import time
import numpy as np
from scipy.optimize import minimize_scalar
from .paths import ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .data import load_development,CLASSES
from .modeling import TemperatureBundle,load_bundle
from .ensembles import publish

def develop():
    evidence=read_json(RESEARCH/'ensemble_development.json')
    sources=evidence['source_run_ids']
    key='-'.join(sources)
    path=ARTIFACTS/'predictions'/('oof-'+hashlib.sha256(key.encode()).hexdigest()[:12]+'.npz')
    fit,val,_=load_development();saved=np.load(path)
    if not np.array_equal(saved['source_id'],fit.id.to_numpy()):raise ValueError('OOF source row identity differs')
    y=np.array([CLASSES.index(c) for c in fit.attack_cat])
    if not np.array_equal(saved['truth'],y):raise ValueError('OOF truth differs from training data')
    probabilities=saved['probabilities'].reshape(len(fit),len(sources),len(CLASSES)).mean(axis=1)
    logp=np.log(np.clip(probabilities,1e-12,1))
    def loss(temperature):
        z=logp/temperature;z-=z.max(axis=1,keepdims=True)
        return float(np.mean(np.log(np.exp(z).sum(axis=1))-z[np.arange(len(y)),y]))
    start=time.perf_counter();optimization=minimize_scalar(loss,bounds=(.25,4),method='bounded',options={'xatol':1e-3});fit_seconds=time.perf_counter()-start
    if not optimization.success:raise ValueError('Temperature fitting did not converge')
    candidates=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
    source=next(r for r in candidates if r['model']=='soft_voting' and r['status']=='complete' and r.get('source_run_ids')==sources)
    model=TemperatureBundle(load_bundle(source['model_path']),float(optimization.x),load_bundle(source['model_path']).raw_features,engineered=source.get('engineered',False))
    metadata={'temperature':float(optimization.x),'fit_scope':'Three-fold OOF predictions of development training only',
              'oof_sha256':sha256(path),'oof_fit_seconds':float(saved['fit_seconds']),'temperature_fit_seconds':fit_seconds,
              'training_oof_log_loss_before':loss(1),'training_oof_log_loss_after':loss(optimization.x),
              'argmax_preserved':True,'outer_validation_labels_used_for_fitting':False,'source_voting_run_id':source['id']}
    r=publish(model,'temperature_calibrated',val,[source],metadata,float(saved['fit_seconds'])+fit_seconds)
    r['reproduction']='python -m flowscope.calibration';write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
    write_json(RESEARCH/'temperature_ablation.json',{'source_run_id':source['id'],'calibrated_run_id':r['id'],
               'development_before':{k:source['metrics'][k] for k in ['macro_f1','log_loss','ece']},
               'development_after':{k:r['metrics'][k] for k in ['macro_f1','log_loss','ece']},**metadata,'official_test_used':False})
    return r

if __name__=='__main__':develop()

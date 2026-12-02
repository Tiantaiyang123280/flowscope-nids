"""A conditional four-class expert for overlapping rare UNSW attacks.

The expert redistributes probability inside a predeclared class group while
preserving its total mass. Only training labels fit the conditional classifier.
"""
import argparse
from .modeling import load_bundle
import time
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from .data import CLASSES,load_development
from .modeling import make_estimator,MinorityExpertBundle
from .ensembles import publish
from .io import read_json,write_json
from .paths import ARTIFACTS,RESEARCH

GROUP=['Analysis','Backdoor','DoS','Exploits']

def fit_expert(base,frame,seed,params,weight_power=.5,mix=1.,group_classes=None):
    group=[CLASSES.index(c) for c in (group_classes or GROUP)]
    mapping={CLASSES[i]:j for j,i in enumerate(group)}
    mask=frame.attack_cat.isin(mapping)
    subset=frame.loc[mask]
    y=subset.attack_cat.map(mapping).to_numpy()
    x=base.transform(subset)
    estimator=make_estimator('lightgbm',seed,{**params,'n_jobs':4})
    counts=np.bincount(y,minlength=len(group));weights=(len(y)/(len(group)*np.maximum(counts,1)))**weight_power
    weights/=weights[y].mean()
    start=time.perf_counter()
    with threadpool_limits(limits=4):estimator.fit(x,y,sample_weight=weights[y])
    seconds=time.perf_counter()-start
    return MinorityExpertBundle(base,estimator,group,mix,base.raw_features,engineered=base.engineered),seconds

def develop(source_id=None):
    rows=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
    if source_id:source=next(r for r in rows if r['id']==source_id)
    else:source=max([r for r in rows if r['model']=='lightgbm' and r['status']=='complete' and r['evaluation']=='validation'],key=lambda r:r['metrics']['macro_f1'])
    fit,val,_=load_development();base=load_bundle(source['model_path'])
    # One fixed architecture and a small predeclared method ablation grid.
    parameters={**source.get('params',{}),'n_estimators':300,'num_leaves':31,'min_child_samples':15}
    published=[]
    for power in [0,.5]:
        for mix in [.5,1.]:
            key=f'conditional-expert-v1-{source["id"]}-w{power}-mix{mix}'
            old=next((r for r in rows if r.get('research_key')==key and r['status']=='complete'),None)
            if old:published.append(old);continue
            model,seconds=fit_expert(base,fit,42,parameters,power,mix)
            meta={'group_classes':GROUP,'expert_params':parameters,'weight_power':power,'mix':mix,
                  'fit_scope':'Development training rows belonging to the four predeclared classes; no validation labels fit the expert',
                  'probability_semantics':'Conditional subgroup probabilities; total subgroup mass and probabilities of all other classes preserved'}
            r=publish(model,'minority_expert',val,[source],meta,seconds)
            r['research_key']=key;r['reproduction']='python -m flowscope.specialists --source-id '+source['id']
            write_json(ARTIFACTS/'runs'/r['id']/'run.json',r);published.append(r)
    write_json(RESEARCH/'minority_expert_development.json',{'source_run_id':source['id'],'run_ids':[r['id'] for r in published],
              'predeclared_grid':{'class_weight_power':[0,.5],'mix':[.5,1.]},'official_test_used':False})
    return published

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-id');a=p.parse_args();develop(a.source_id)

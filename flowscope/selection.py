"""Train-only mutual-information ranking with numeric redundancy filtering."""
import numpy as np
import pandas as pd
from joblib import parallel_backend
from threadpoolctl import threadpool_limits
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from .data import load_development,CLASSES,CATEGORICAL
from .modeling import features,make_preprocessor
from .experiments import train
from .io import write_json,read_json
from .paths import RESEARCH,ARTIFACTS


def select_and_evaluate(source):
    train_df,_,schema=load_development()
    frame=features(train_df,schema['features'],source.get('engineered',False))
    y=np.array([CLASSES.index(x) for x in train_df.attack_cat])
    sample_idx,_=train_test_split(np.arange(len(frame)),train_size=min(40000,len(frame)-1),stratify=y,random_state=42)
    prep=make_preprocessor(frame);x=prep.fit_transform(frame.iloc[sample_idx]).astype(np.float32)
    names=[n.split('__',1)[-1] for n in prep.get_feature_names_out()]
    discrete=np.array([n in CATEGORICAL for n in names])
    # Loky's process resource tracker requires ASCII temp names on this Windows
    # runtime. Threads keep arrays in memory and support the user's Chinese root.
    with parallel_backend('threading',n_jobs=4),threadpool_limits(limits=4):
        mi=mutual_info_classif(x,y[sample_idx],discrete_features=discrete,random_state=42,n_neighbors=5,n_jobs=4)
    ranking=sorted(zip(names,mi),key=lambda item:item[1],reverse=True)
    numeric=[c for c in frame if c not in CATEGORICAL]
    corr=frame.iloc[sample_idx][numeric].corr().fillna(0).abs()
    retained=[]
    for name,_ in ranking:
        if name in CATEGORICAL or not any(other in numeric and corr.loc[name,other]>.98 for other in retained):retained.append(name)
    write_json(RESEARCH/'feature_selection.json',{'source_run_id':source['id'],'fit_role':'development_train_only','sample_rows':len(sample_idx),'sample_seed':42,
              'ranking':[{'feature':n,'mutual_information':float(v)} for n,v in ranking],'parallel_backend':'threading','workers':4,
              'redundancy_threshold':.98,'retained_order':retained,'official_test_used':False})
    published=[];seen=set()
    for budget in [20,30,40]:
        selected=retained[:budget]
        if len(selected) in seen:continue
        seen.add(len(selected));key=f'mi-selection-v1-{source["id"]}-{len(selected)}'
        previous=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
        existing=next((r for r in previous if r.get('research_key')==key and r['status']=='complete'),None)
        if existing:published.append(existing);continue
        r=train(name=source['model'],seed=42,engineered=source.get('engineered',False),params=source.get('params'),weight_power=source.get('weight_power',0),selected=selected)
        r['research_key']=key;r['selection_source']='research/feature_selection.json'
        write_json(ARTIFACTS/'runs'/r['id']/'run.json',r);published.append(r)
    return published

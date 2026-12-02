"""Predeclared fixed mixtures of the neural retriever and conditional tree expert."""
from datetime import datetime,timezone
import numpy as np,pandas as pd
from .io import read_json,write_json,sha256
from .paths import ARTIFACTS,RESEARCH
from .data import load_development,CLASSES
from .modeling import VotingBundle,load_bundle
from .ensembles import publish


def run():
    tree_id='minority_expert-42-571548a';neural_id=read_json(RESEARCH/'tabr_development.json')['best_development_run_id']
    sources=[read_json(ARTIFACTS/'runs'/id/'run.json') for id in [tree_id,neural_id]]
    plan={'source_run_ids':[tree_id,neural_id],'source_model_sha256':[sha256(__import__('pathlib').Path(r['model_path'])) for r in sources],
          'retriever_weights':[.05,.1,.2,.5],'weight_definition':'Fixed convex coefficients stated before evaluating any mixture; no learned meta-classifier or OOF claim',
          'selection_scope':'One fixed random development holdout only; no official-test access',
          'promotion':'Development Macro-F1 >= strongest existing random-development result plus .002, then independent group/order training and separate seed confirmation before a new test cohort',
          'first_official_cohort_already_opened':True,'official_test_used_for_this_campaign':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    file=RESEARCH/'retrieval_fusion_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Retrieval fusion plan differs')
    _,val,_=load_development();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    for record in sources:
        p=pd.read_parquet(record['prediction_path']);np.testing.assert_array_equal(p.source_id,val.id);np.testing.assert_array_equal(p.truth,truth)
    rows=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
    existing_best=max(r['metrics']['macro_f1'] for r in rows if r.get('status')=='complete' and r.get('evaluation')=='validation' and r.get('model')!='retrieval_fusion')
    models=[load_bundle(r['model_path']) for r in sources];results=[]
    for weight in plan['retriever_weights']:
        key=f'retrieval-fusion-v1-{sha256(file)[:12]}-w{weight}'
        r=next((r for r in rows if r.get('research_key')==key and r['status']=='complete'),None)
        if r is None:
            bundle=VotingBundle(models,models[0].raw_features,[1-weight,weight],engineered=True)
            metadata={'plan_sha256':sha256(file),'retriever_weight':weight,'weights_fitted':False,'oof_used':False,
                      'scope':'Fixed-mixture development ablation; no claim of learned OOF fusion','official_test_used_for_this_campaign':False}
            r=publish(bundle,'retrieval_fusion',val,sources,metadata,0.)
            r.update(research_key=key,reproduction='python -m flowscope.retrieval_fusion');write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
        results.append({'run_id':r['id'],'retriever_weight':weight,'macro_f1':r['metrics']['macro_f1']});print(results[-1],flush=True)
    ranking=sorted(results,key=lambda r:r['macro_f1'],reverse=True);result={'ranking':ranking,'strongest_existing_development_macro_f1':existing_best,
        'promotion_margin':ranking[0]['macro_f1']-existing_best,'eligible_for_group_order_and_seed_confirmation':ranking[0]['macro_f1']>=existing_best+.002,
        'plan_sha256':sha256(file),'official_test_evaluated_for_this_campaign':False}
    write_json(RESEARCH/'retrieval_fusion_development.json',result);return result


if __name__=='__main__':print(run())

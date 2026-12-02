"""Service-contained endpoint contrast and explicit flow/neighborhood residuals."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_cic2018_paper20_prepare import NAME,PROCESSED,BENCHMARK,IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_graph_challenge import endpoint_codes
from .nf_cic2018_graph_moments import graph_profiles
from .nf_cic2018_rank_calibration import RankFusionBundle,empirical_percentile
from .nf_extension import threshold_500,binary_metrics
from .io import read_json,write_json,sha256
from .paths import RESEARCH

PLAN=RESEARCH/'nf_cic2018_context_plan.json'
STUDY=BENCHMARK/'context'
KINDS=['mean_flow','relative_mean_flow']
PARAMS={'n_estimators':256,'max_depth':20,'min_samples_leaf':10,'max_features':.7,'n_jobs':4}
RECIPES=[('raw',0.)]+[(scale,w) for scale in ['raw','percentile'] for w in [.05,.1,.2]]


def features(source,destination,x,kind):
    raw=np.column_stack([source,destination,x]).astype(np.float32)
    if kind=='relative_mean_flow':
        d=x.shape[1]
        raw=np.column_stack([raw,x-source[:,:d],x-destination[:,d:2*d]]).astype(np.float32)
    return raw


@dataclass
class ConditionalContextBundle:
    estimator:object
    numeric_features:list
    scaler:object
    representation:str
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        src,dst,nodes=endpoint_codes(frame)
        x=np.clip(self.scaler.transform(frame[self.numeric_features]),-10,10).astype(np.float32)
        profiles=graph_profiles(src,dst,x,nodes)[:,:2*len(self.numeric_features)]
        result=np.empty(len(frame),dtype=np.float32)
        with threadpool_limits(limits=4):
            for start in range(0,len(frame),50000):
                sl=slice(start,start+50000)
                z=features(profiles[src[sl]],profiles[dst[sl]],x[sl],self.representation)
                result[sl]=self.estimator.predict_proba(z)[:,1]
        return result


def progress(phase,**values):
    write_json(RESEARCH/'nf_cic2018_context_progress.json',{'status':phase,'new_test_evaluations':0,**values})
    print(phase,values,flush=True)


def fit(seed,kind):
    folder=STUDY/f'aux-{kind}-{seed}';folder.mkdir(parents=True,exist_ok=True)
    old=read_json(folder/'training.json')
    if old:
        assert old['plan_sha256']==sha256(PLAN) and old['model_sha256']==sha256(old['model_path'])
        return old
    names=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    bank_path=BENCHMARK/'graph_moments'/f'bank-{seed}'/'bank.npz'
    bank=np.load(bank_path)
    assert sha256(bank_path)==read_json(PLAN)['training_banks_sha256'][str(seed)]
    sample_rows=bank['training_sample_source_rows']
    normal=read_rows(sample_rows,['Label','PROTOCOL','L4_DST_PORT'])
    assert normal.Label.eq(0).all() and len(normal)==50000
    split=np.load(PROCESSED/f'split-{seed}.npz')
    assert np.isin(sample_rows,split['train_benign']).all()
    profiles=bank['training_profiles'][:,:2*len(names)]
    positive=[profiles[bank['training_src']],profiles[bank['training_dst']],bank['sample_x']]
    groups=normal.groupby(['PROTOCOL','L4_DST_PORT'],observed=True,sort=True).indices
    rng=np.random.default_rng(seed)
    permutations={}
    for k in range(3):
        p=np.arange(len(normal),dtype=np.int32)
        for group in groups.values():p[group]=rng.permutation(group)
        permutations[f'permutation{k}']=p
    negative=[part[permutations[f'permutation{k}']] for k,part in enumerate(positive)]
    sample=STUDY/f'training-{seed}.npz'
    if sample.exists():
        prior=np.load(sample)
        np.testing.assert_array_equal(prior['source_row'],sample_rows)
        for key,value in permutations.items():np.testing.assert_array_equal(prior[key],value)
    else:
        np.savez_compressed(sample,source_row=sample_rows,**permutations)
    x=np.r_[features(*positive,kind),features(*negative,kind)]
    y=np.r_[np.zeros(50000,dtype=np.int8),np.ones(50000,dtype=np.int8)]
    progress('fitting_service_conditional_graph',seed=seed,representation=kind,feature_count=x.shape[1])
    started=time.perf_counter()
    estimator=ExtraTreesClassifier(**PARAMS,random_state=seed)
    with threadpool_limits(limits=4):estimator.fit(x,y)
    seconds=time.perf_counter()-started
    model=ConditionalContextBundle(estimator,names,joblib.load(PROCESSED/f'scaler-{seed}.joblib'),kind)
    model.metadata={'protocol':NAME,'seed':seed,'plan_sha256':sha256(PLAN),'normal_sample_rows':50000,
                    'service_contained_corruption':True,'persistent_ip_lookup':False}
    weights=folder/'graph.joblib';joblib.dump(model,weights,compress=3)
    record={'seed':seed,'representation':kind,'feature_count':x.shape[1],'model_path':str(weights),'model_sha256':sha256(weights),
            'training_sample_sha256':sha256(sample),'bank_sha256':sha256(bank_path),'normal_sample_rows':50000,
            'plan_sha256':sha256(PLAN),'train_seconds':seconds,'new_test_evaluations':0,'finished_at':datetime.now(timezone.utc).isoformat()}
    write_json(folder/'training.json',record)
    return record


def evaluate(seed,kind,recipes):
    trained=fit(seed,kind);graph=joblib.load(trained['model_path'])
    frame=read_rows(np.load(PROCESSED/f'split-{seed}.npz')['validation'],['Label','Attack']+IPS+graph.numeric_features)
    stat=read_json(BENCHMARK/'runs'/f'normal_service_density-{seed}'/'run.json')
    assert stat['model_sha256']==sha256(stat['model_path'])
    statistic=joblib.load(stat['model_path'])
    gs=graph.anomaly_score(frame);ss=statistic.anomaly_score(frame)
    rows=[]
    for scale,weight in recipes:
        folder=STUDY/f'{kind}-{scale}-w{weight}-{seed}';folder.mkdir(parents=True,exist_ok=True)
        old=read_json(folder/'run.json')
        if old:
            assert old['plan_sha256']==sha256(PLAN) and old['model_sha256']==sha256(old['model_path']) and old['prediction_sha256']==sha256(old['prediction_path'])
            rows.append(old);continue
        scores=np.asarray((1-weight)*(empirical_percentile(gs) if scale=='percentile' else gs)+weight*ss,dtype=np.float32)
        model=RankFusionBundle(graph,statistic,scale,weight,graph.numeric_features)
        model.threshold,_=threshold_500(frame.Label,scores)
        model.metadata={'protocol':NAME,'seed':seed,'representation':kind,'plan_sha256':sha256(PLAN),'persistent_ip_lookup':bool(weight)}
        weights=folder/'model.joblib';joblib.dump(model,weights,compress=3)
        progress('cold_replaying_service_graph',seed=seed,representation=kind,scale=scale,weight=weight)
        actual=joblib.load(weights).anomaly_score(frame[IPS+graph.numeric_features])
        np.testing.assert_array_equal(actual,scores)
        prediction=pd.DataFrame({'source_row':frame.source_row,'truth':frame.Label,'attack':frame.Attack.astype(str),'anomaly_score':scores,'prediction':(scores>model.threshold).astype(np.int8)})
        output=folder/'validation_predictions.parquet';prediction.to_parquet(output,index=False)
        mask=prediction.attack.eq('Infilteration');assert int(mask.sum())==3763
        record={'id':f'context-{kind}-{scale}-w{weight}-{seed}','benchmark':NAME,'model':'service_conditional_graph_context',
                'seed':seed,'representation':kind,'feature_count':trained['feature_count'],'graph_scale':scale,'statistic_weight':weight,
                'evaluation':'validation','status':'complete','evaluation_rows':len(frame),'threshold':model.threshold,
                'metrics':binary_metrics(frame.Label,scores,model.threshold),'infiltration_detection_fraction':float(prediction.loc[mask,'prediction'].mean()),
                'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(output),'prediction_sha256':sha256(output),
                'training_source':trained,'statistic_source_model_sha256':stat['model_sha256'],'plan_sha256':sha256(PLAN),
                'cold_full_model_replay_equal':True,'new_test_evaluations':0,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
        write_json(folder/'run.json',record);rows.append(record)
        print(record['id'],record['metrics']['macro_f1'],record['infiltration_detection_fraction'],flush=True)
    return rows


def run():
    pa.set_cpu_count(4)
    audit=RESEARCH/'nf_cic2018_graph_models_validation.json';assert read_json(audit)['passed']
    plan={'benchmark':NAME,'study':'post-first-test-service-conditional-endpoint-contrast-v1','screening_seed':42,
          'representations':KINDS,'feature_counts':[245,343],'normal_sample_rows':50000,
          'sampling':'Reuse independently audited Normal samples and all-Normal graph profiles; three new independently seeded block permutations within identical Normal training protocol/destinationport groups.',
          'negative_blocks':['source98means','destination98means','own49scaledflow'],'relative_features':'Add own49minus-source49outgoing means and own49minus-destination49incoming means; recompute from the selected positive or corrupted blocks.',
          'estimator':PARAMS,'graph_score_scales':['raw','percentile'],'statistic_weights':[.05,.1,.2],
          'screening_recipes':14,'maximum_validation_recipes':17,'maximum_auxiliary_fits':5,
          'selection':'Screen both graphrepresentations and sixstatisticalfusions each. Select maximumMacro-F1 thenAP among12fusions whose seed42Macro-F1>=original+.0005 and Infilterationrecall>=original+.03. If none stop after14recipes.',
          'confirmation_seeds':[2025,2026,24],'main_freeze_gate':'Project3seedmean>=originalfusionmean+.001, everymatchingseedgain>=-.0005, meanInfilterationrecallgain>=.05. Noautomatic test evaluation.',
          'normal_training_only':True,'threshold':'Fixed500float32 validation min/max grid; strictgreater, firstmaximum binaryMacro-F1.',
          'prior_test_rounds':1,'prior_test_metric_records':14,'resource_budget':'CPU4threads,22GiB tree RSS,2hours, no new boosting trials.',
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'graph_bank_verification_sha256':sha256(audit),
          'training_banks_sha256':{str(seed):sha256(BENCHMARK/'graph_moments'/f'bank-{seed}'/'bank.npz') for seed in [42,2025,2026,24]},
          'source_sha256':sha256(Path(__file__)),'dependencies_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ['nf_cic2018_graph_moments.py','nf_cic2018_graph_challenge.py','nf_cic2018_rank_calibration.py','nf_extension.py']},
          'declared_at':datetime.now(timezone.utc).isoformat(),'new_test_evaluations':0,'sota_claim_allowed':False}
    if PLAN.exists():
        old=read_json(PLAN);assert all(old.get(k)==v for k,v in plan.items() if k!='declared_at')
    else:write_json(PLAN,plan)
    rows=[]
    for kind in KINDS:rows.extend(evaluate(42,kind,RECIPES))
    reference=read_json(BENCHMARK/'graph_fusion'/'w0.2-42'/'run.json');p=pd.read_parquet(reference['prediction_path'])
    old_recall=float(p.loc[p.attack.eq('Infilteration'),'prediction'].mean())
    passing=[r for r in rows if r['statistic_weight']>0 and r['metrics']['macro_f1']>=reference['metrics']['macro_f1']+.0005 and r['infiltration_detection_fraction']>=old_recall+.03]
    if not passing:
        result={'status':'screen_rejected','validation_recipes':14,'run_ids':[r['id'] for r in rows],'freeze_eligible':False,'reason':'No fused recipe passed both predeclared seed42Macro-F1 and infiltration gates.'}
    else:
        chosen=max(passing,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']))
        selected={k:chosen[k] for k in ['id','representation','graph_scale','statistic_weight']}
        write_json(STUDY/'selection.json',{**selected,'plan_sha256':sha256(PLAN)})
        for seed in [2025,2026,24]:rows.extend(evaluate(seed,chosen['representation'],[(chosen['graph_scale'],chosen['statistic_weight'])]))
        project=[r for r in rows if r['seed'] in [42,2025,2026] and all(r[k]==selected[k] for k in ['representation','graph_scale','statistic_weight'])]
        gains=[];recall_gains=[];old_scores=[]
        for r in project:
            prior=read_json(BENCHMARK/'graph_fusion'/f"w0.2-{r['seed']}"/'run.json');old_scores.append(prior['metrics']['macro_f1'])
            pp=pd.read_parquet(prior['prediction_path']);gains.append(r['metrics']['macro_f1']-prior['metrics']['macro_f1'])
            recall_gains.append(r['infiltration_detection_fraction']-float(pp.loc[pp.attack.eq('Infilteration'),'prediction'].mean()))
        scores=[r['metrics']['macro_f1'] for r in project];assert len(project)==3 and len(rows)==17
        result={'status':'complete','selected_recipe':selected,'validation_recipes':17,'run_ids':[r['id'] for r in rows],
                'project_mean_macro_f1':float(np.mean(scores)),'project_sample_std_macro_f1':float(np.std(scores,ddof=1)),
                'matching_seed_gains':gains,'mean_infiltration_recall_gain':float(np.mean(recall_gains)),
                'freeze_eligible':bool(min(gains)>=-.0005 and np.mean(scores)>=np.mean(old_scores)+.001 and np.mean(recall_gains)>=.05)}
    result.update(plan_sha256=sha256(PLAN),new_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESEARCH/'nf_cic2018_context_validation.json',result);progress(result['status'],**{k:v for k,v in result.items() if k!='status'})
    return result


if __name__=='__main__':
    from flowscope.nf_cic2018_context import run
    run()

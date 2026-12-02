"""Finite validation-only graph/copula fusion for missed infiltration traffic."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from .nf_cic2018_paper20_prepare import NAME,PROCESSED,BENCHMARK,IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_rank_calibration import empirical_percentile
from .nf_extension import binary_metrics,threshold_500
from .io import read_json,write_json,sha256
from .paths import RESEARCH

PLAN=RESEARCH/'nf_cic2018_copula_fusion_plan.json'
STUDY=BENCHMARK/'copula_fusion'
WEIGHTS=[.01,.025,.05,.1,.2]
BASES=['original','expanded']
SCALES=['raw','percentile']


@dataclass
class GraphCopulaFusion:
    base:object
    copula:object
    copula_scale:str
    copula_weight:float
    numeric_features:list
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        base=self.base.anomaly_score(frame)
        auxiliary=self.copula.anomaly_score(frame)
        if self.copula_scale=='percentile':
            auxiliary=empirical_percentile(auxiliary)
        w=self.copula_weight
        return np.asarray((1-w)*base+w*auxiliary,dtype=np.float32)


def progress(phase,**values):
    write_json(RESEARCH/'nf_cic2018_copula_fusion_progress.json',{'status':phase,'new_test_evaluations':0,**values})
    print(phase,values,flush=True)


def sources(seed,base):
    relative=f'graph_fusion/w0.2-{seed}' if base=='original' else f'graph_scale/n250000-percentile-w0.1-{seed}'
    paths=[BENCHMARK/relative/'run.json',BENCHMARK/'runs'/f'numeric_copula_extra_trees-{seed}'/'run.json']
    records=[read_json(p) for p in paths]
    for record in records:
        assert record['status']=='complete' and record['evaluation']=='validation' and record['seed']==seed
        assert sha256(record['model_path'])==record['model_sha256']
        assert sha256(record['prediction_path'])==record['prediction_sha256']
    return records


def infiltration_fraction(predictions):
    mask=predictions.attack.astype(str).eq('Infilteration')
    assert int(mask.sum())==3763
    return float(predictions.loc[mask,'prediction'].mean())


def publish(seed,base_name,scale,weight,frame,base_record,copula_record,base_model,copula_model):
    folder=STUDY/f'{base_name}-{scale}-w{weight}-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    old=read_json(folder/'run.json')
    if old:
        assert old['plan_sha256']==sha256(PLAN)
        assert sha256(old['model_path'])==old['model_sha256'] and sha256(old['prediction_path'])==old['prediction_sha256']
        return old
    b=pd.read_parquet(base_record['prediction_path'])
    c=pd.read_parquet(copula_record['prediction_path'])
    np.testing.assert_array_equal(b.source_row,c.source_row)
    np.testing.assert_array_equal(b.truth,c.truth)
    np.testing.assert_array_equal(b.source_row,frame.source_row)
    aux=empirical_percentile(c.anomaly_score) if scale=='percentile' else c.anomaly_score.to_numpy()
    expected=np.asarray((1-weight)*b.anomaly_score.to_numpy()+weight*aux,dtype=np.float32)
    model=GraphCopulaFusion(base_model,copula_model,scale,weight,base_model.numeric_features)
    model.threshold,_=threshold_500(b.truth,expected)
    model.metadata={'protocol':NAME,'seed':seed,'plan_sha256':sha256(PLAN),'base_family':base_name,
                    'normal_only_training':True,'new_estimator_fits':0,'requires_whole_graph':True,
                    'score_semantics':'Convex graph/statistical base and normal-column-corruption score; not attack probability.'}
    path=folder/'model.joblib'
    joblib.dump(model,path,compress=3)
    progress('cold_replaying_graph_copula_fusion',seed=seed,base=base_name,scale=scale,weight=weight)
    actual=joblib.load(path).anomaly_score(frame[IPS+model.numeric_features])
    np.testing.assert_array_equal(actual,expected)
    prediction=b.assign(anomaly_score=actual,prediction=(actual>model.threshold).astype(np.int8))
    output=folder/'validation_predictions.parquet'
    prediction.to_parquet(output,index=False)
    record={'id':f'copula_fusion-{base_name}-{scale}-w{weight}-{seed}','benchmark':NAME,'model':'graph_copula_fusion',
            'seed':seed,'base_family':base_name,'copula_scale':scale,'copula_weight':weight,'evaluation':'validation','status':'complete',
            'threshold':model.threshold,'metrics':binary_metrics(prediction.truth,actual,model.threshold),
            'infiltration_detection_fraction':infiltration_fraction(prediction),'evaluation_rows':len(prediction),
            'model_path':str(path),'model_sha256':sha256(path),'prediction_path':str(output),'prediction_sha256':sha256(output),
            'source_runs':{r['id']:{'model_sha256':r['model_sha256'],'prediction_sha256':r['prediction_sha256']} for r in [base_record,copula_record]},
            'plan_sha256':sha256(PLAN),'cold_full_graph_replay_equal':True,'new_estimator_fits':0,'new_test_evaluations':0,
            'finished_at':datetime.now(timezone.utc).isoformat(),'sota_claim_allowed':False}
    write_json(folder/'run.json',record)
    print(record['id'],record['metrics']['macro_f1'],record['infiltration_detection_fraction'],flush=True)
    return record


def evaluate(seed,recipes):
    names=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    split=np.load(PROCESSED/f'split-{seed}.npz')
    frame=read_rows(split['validation'],['Label','Attack']+IPS+names)
    records=[]
    for base_name in BASES:
        selected=[r for r in recipes if r[0]==base_name]
        if not selected:
            continue
        base_record,copula_record=sources(seed,base_name)
        base_model,copula_model=[joblib.load(r['model_path']) for r in [base_record,copula_record]]
        for _,scale,weight in selected:
            records.append(publish(seed,base_name,scale,weight,frame,base_record,copula_record,base_model,copula_model))
        del base_model,copula_model
    return records


def run():
    pa.set_cpu_count(4)
    assert read_json(RESEARCH/'nf_cic2018_scale_models_validation.json')['passed']
    assert read_json(RESEARCH/'nf_cic2018_paper20_models_validation.json')['passed']
    source_records={}
    for seed in [42,2025,2026,24]:
        for base in BASES:
            for record in sources(seed,base):
                source_records[record['id']]={'model_sha256':record['model_sha256'],'prediction_sha256':record['prediction_sha256']}
    plan={'benchmark':NAME,'study':'post-first-test-missed-infiltration-copula-fusion-v1','screening_seed':42,
          'bases':BASES,'copula_scales':SCALES,'copula_weights':WEIGHTS,
          'formula':'float32((1-w)*fixed_base_score+w*copula_score). Optional copula upper empiricalCDF over the complete unlabeled input graph.',
          'training':'Reuse independently verified Normal-only graph/statistical and numeric-column-corruption models. No real attack training examples and no new estimator fits.',
          'screening':'All2bases*2scales*5weights=20seed42recipes. Highest validationMacro-F1 thenAP; freeze recipe before2025/2026/24.',
          'threshold':'Published500float32 min/max validation grid; strictgreater and first maximum binary Macro-F1.',
          'maximum_new_estimator_fits':0,'maximum_validation_recipes':23,'confirmation_seeds':[2025,2026,24],
          'main_freeze_gate':'Project3seed mean>=original fusionvalidationmean+.001 and all matchingseed gains>=-.0005; mean Infilteration recall gain>=.05. Noautomatic test evaluation.',
          'prior_test_rounds':1,'prior_test_metric_records':14,
          'prior_exposure':'First-test instability motivated earlier rank/scale work. This study is motivated by validation-only infiltration diagnostics and complementary frozen-validation errors. Prior scores stay unchanged.',
          'resource_budget':'CPU4threads,22GiB process tree,2hours; zero boosting trials; save each model and every prediction.',
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'diagnosis_sha256':sha256(RESEARCH/'nf_cic2018_weak_class_diagnosis.json'),
          'source_models':source_records,'scale_verification_sha256':sha256(RESEARCH/'nf_cic2018_scale_models_validation.json'),
          'source_sha256':sha256(Path(__file__)),
          'dependencies_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ['nf_cic2018_graph_moments.py','nf_cic2018_graph_fusion.py','nf_cic2018_graph_scale.py','nf_cic2018_rank_calibration.py','nf_copula.py','nf_extension.py']},
          'declared_at':datetime.now(timezone.utc).isoformat(),'new_test_evaluations':0,'sota_claim_allowed':False}
    if PLAN.exists():
        old=read_json(PLAN)
        assert all(old.get(k)==v for k,v in plan.items() if k!='declared_at')
    else:
        write_json(PLAN,plan)
    screen=evaluate(42,[(base,scale,weight) for base in BASES for scale in SCALES for weight in WEIGHTS])
    chosen=max(screen,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']))
    selection={k:chosen[k] for k in ['id','base_family','copula_scale','copula_weight']}
    write_json(STUDY/'selection.json',{**selection,'plan_sha256':sha256(PLAN)})
    recipe=(selection['base_family'],selection['copula_scale'],selection['copula_weight'])
    rows=screen.copy()
    for seed in [2025,2026,24]:
        rows.extend(evaluate(seed,[recipe]))
    project=[r for r in rows if r['seed'] in [42,2025,2026] and all(r[k]==selection[k] for k in ['base_family','copula_scale','copula_weight'])]
    assert len(rows)==23 and len(project)==3
    baseline={seed:read_json(BENCHMARK/'graph_fusion'/f'w0.2-{seed}'/'run.json') for seed in [42,2025,2026]}
    values=[r['metrics']['macro_f1'] for r in project]
    gains={str(r['seed']):r['metrics']['macro_f1']-baseline[r['seed']]['metrics']['macro_f1'] for r in project}
    recall_gains=[]
    for record in project:
        prior=pd.read_parquet(baseline[record['seed']]['prediction_path'])
        recall_gains.append(record['infiltration_detection_fraction']-infiltration_fraction(prior))
    result={'status':'complete','selected_recipe':selection,'validation_recipes':23,'run_ids':[r['id'] for r in rows],
            'project_mean_macro_f1':float(np.mean(values)),'project_sample_std_macro_f1':float(np.std(values,ddof=1)),
            'matching_seed_gains':gains,'mean_infiltration_recall_gain':float(np.mean(recall_gains)),
            'freeze_eligible':bool(min(gains.values())>=-.0005 and np.mean(values)>=np.mean([r['metrics']['macro_f1'] for r in baseline.values()])+.001 and np.mean(recall_gains)>=.05),
            'plan_sha256':sha256(PLAN),'new_test_evaluations':0,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_cic2018_copula_fusion_validation.json',result)
    progress('complete',**{k:v for k,v in result.items() if k!='status'})
    return result


if __name__=='__main__':
    from flowscope.nf_cic2018_copula_fusion import run
    run()

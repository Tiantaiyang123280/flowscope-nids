"""Normal-only service-conditioned contrastive flow specialist for CIC20."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits
from .nf_cic2018_paper20_prepare import NAME,PROCESSED,BENCHMARK,IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_rank_calibration import empirical_percentile
from .nf_extension import threshold_500,binary_metrics
from .io import read_json,write_json,sha256
from .paths import RESEARCH

PLAN=RESEARCH/'nf_cic2018_conditional_plan.json'
STUDY=BENCHMARK/'conditional'
KINDS=['raw','semantic']
WEIGHTS=[.025,.05,.1,.2]
PARAMS={'n_estimators':256,'max_depth':20,'min_samples_leaf':10,'max_features':.7,'n_jobs':4}
SEMANTIC=['total_bytes','total_packets','byte_balance','packet_balance','in_bytes_per_packet','out_bytes_per_packet',
          'duration_per_packet','out_in_byte_logratio','out_in_packet_logratio','in_retransmitted_byte_fraction',
          'out_retransmitted_byte_fraction','in_retransmitted_packet_fraction','out_retransmitted_packet_fraction',
          'in_out_duration_balance','packet_length_spread','packet_length_ratio']


def semantic_frame(frame):
    def v(name):
        return pd.to_numeric(frame[name],errors='raise').to_numpy(dtype=np.float64)
    ib,ob,ip,op=[v(n) for n in ['IN_BYTES','OUT_BYTES','IN_PKTS','OUT_PKTS']]
    ti,to=v('DURATION_IN'),v('DURATION_OUT')
    shortest,longest=v('SHORTEST_FLOW_PKT'),v('LONGEST_FLOW_PKT')
    values=[ib+ob,ip+op,(ib-ob)/(ib+ob+1),(ip-op)/(ip+op+1),ib/(ip+1),ob/(op+1),
            v('FLOW_DURATION_MILLISECONDS')/(ip+op+1),np.log1p(ob)-np.log1p(ib),np.log1p(op)-np.log1p(ip),
            v('RETRANSMITTED_IN_BYTES')/(ib+1),v('RETRANSMITTED_OUT_BYTES')/(ob+1),
            v('RETRANSMITTED_IN_PKTS')/(ip+1),v('RETRANSMITTED_OUT_PKTS')/(op+1),
            (ti-to)/(ti+to+1),longest-shortest,longest/(shortest+1)]
    result=np.column_stack(values)
    assert result.shape[1]==16 and np.isfinite(result).all()
    return pd.DataFrame(result,columns=SEMANTIC,index=frame.index)


@dataclass
class ConditionalNormalBundle:
    estimator:object
    numeric_features:list
    scaler:object
    kind:str
    semantic_scaler:object=None
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=False

    def representation(self,frame):
        x=np.clip(self.scaler.transform(frame[self.numeric_features]),-10,10).astype(np.float32)
        if self.kind=='semantic':
            extra=np.clip(self.semantic_scaler.transform(semantic_frame(frame)),-10,10).astype(np.float32)
            x=np.column_stack([x,extra]).astype(np.float32)
        return x

    def anomaly_score(self,frame):
        with threadpool_limits(limits=4):
            return self.estimator.predict_proba(self.representation(frame))[:,1].astype(np.float32)


@dataclass
class ConditionalGraphFusion:
    base:object
    conditional:object
    scale:str
    weight:float
    numeric_features:list
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        auxiliary=self.conditional.anomaly_score(frame)
        if self.scale=='percentile':
            auxiliary=empirical_percentile(auxiliary)
        return np.asarray((1-self.weight)*self.base.anomaly_score(frame)+self.weight*auxiliary,dtype=np.float32)


def progress(phase,**values):
    write_json(RESEARCH/'nf_cic2018_conditional_progress.json',{'status':phase,'new_test_evaluations':0,**values})
    print(phase,values,flush=True)


def fraction(frame,prediction):
    mask=frame.Attack.astype(str).eq('Infilteration')
    assert int(mask.sum())==3763
    return float(np.asarray(prediction)[mask].mean())


def training_data(seed,names):
    folder=STUDY/f'training-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    split=np.load(PROCESSED/f'split-{seed}.npz')
    rng=np.random.default_rng(seed)
    positions=rng.choice(len(split['train_benign']),size=80000,replace=False)
    rows=split['train_benign'][positions]
    assert not np.intersect1d(rows,np.r_[split['validation'],split['test']]).size
    frame=read_rows(rows,['Label']+names)
    assert frame.Label.eq(0).all()
    raw=frame[names].copy()
    synthetic=raw.copy()
    groups=raw.groupby(['PROTOCOL','L4_DST_PORT'],sort=True,observed=True).indices
    permutations={}
    for column in names:
        if column in ['PROTOCOL','L4_DST_PORT']:
            continue
        index=np.arange(len(raw),dtype=np.int32)
        for group in groups.values():
            index[group]=rng.permutation(group)
        synthetic[column]=raw[column].to_numpy()[index]
        permutations[column]=index
    sample_path=folder/'training_sample.npz'
    if sample_path.exists():
        old=np.load(sample_path)
        np.testing.assert_array_equal(old['source_row'],rows)
        for k,v in permutations.items():
            np.testing.assert_array_equal(old[k],v)
    else:
        np.savez_compressed(sample_path,source_row=rows,training_position=positions,**permutations)
    return raw,synthetic,sample_path,len(groups)


def train(seed,kind):
    folder=STUDY/f'aux-{kind}-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    old=read_json(folder/'training.json')
    if old:
        assert old['plan_sha256']==sha256(PLAN) and old['model_sha256']==sha256(old['model_path'])
        assert old['training_sample_sha256']==sha256(STUDY/f'training-{seed}'/'training_sample.npz')
        return old
    names=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    progress('creating_service_conditioned_normal_corruption',seed=seed,kind=kind)
    normal,synthetic,sample,group_count=training_data(seed,names)
    semantic_scaler=MinMaxScaler().fit(semantic_frame(normal)) if kind=='semantic' else None
    model=ConditionalNormalBundle(ExtraTreesClassifier(**PARAMS,random_state=seed),names,
                                  joblib.load(PROCESSED/f'scaler-{seed}.joblib'),kind,semantic_scaler)
    positive=model.representation(normal)
    negative=model.representation(synthetic)
    y=np.r_[np.zeros(len(normal),dtype=np.int8),np.ones(len(normal),dtype=np.int8)]
    progress('fitting_service_conditional_classifier',seed=seed,kind=kind,normal_rows=len(normal),features=positive.shape[1])
    started=time.perf_counter()
    with threadpool_limits(limits=4):
        model.estimator.fit(np.r_[positive,negative],y)
    seconds=time.perf_counter()-started
    model.metadata={'protocol':NAME,'seed':seed,'kind':kind,'normal_sample_rows':80000,'plan_sha256':sha256(PLAN),
                    'conditional_keys':['PROTOCOL','L4_DST_PORT'],'synthetic_scope':'Per-column permutations inside each identical training protocol/destination-port group.'}
    weights=folder/'model.joblib'
    joblib.dump(model,weights,compress=3)
    record={'seed':seed,'kind':kind,'training_sample_sha256':sha256(sample),'normal_sample_rows':80000,
            'conditional_groups':group_count,'feature_count':positive.shape[1],'train_seconds':seconds,
            'model_path':str(weights),'model_sha256':sha256(weights),'plan_sha256':sha256(PLAN),
            'new_test_evaluations':0,'finished_at':datetime.now(timezone.utc).isoformat()}
    write_json(folder/'training.json',record)
    return record


def publish(seed,kind,scale,weight,frame,auxiliary_record,base_record,auxiliary_score,base_score):
    folder=STUDY/f'{kind}-{scale}-w{weight}-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    old=read_json(folder/'run.json')
    if old:
        assert old['plan_sha256']==sha256(PLAN) and old['model_sha256']==sha256(old['model_path']) and old['prediction_sha256']==sha256(old['prediction_path'])
        return old
    transformed=empirical_percentile(auxiliary_score) if scale=='percentile' else auxiliary_score
    expected=np.asarray((1-weight)*base_score+weight*transformed,dtype=np.float32)
    auxiliary=joblib.load(auxiliary_record['model_path'])
    model=auxiliary if weight==1 else ConditionalGraphFusion(joblib.load(base_record['model_path']),auxiliary,scale,weight,auxiliary.numeric_features)
    model.threshold,_=threshold_500(frame.Label,expected)
    model.metadata={**model.metadata,'plan_sha256':sha256(PLAN),'seed':seed,'kind':kind,'scale':scale,'weight':weight}
    weights=folder/'model.joblib'
    joblib.dump(model,weights,compress=3)
    progress('cold_replaying_conditional_model',seed=seed,kind=kind,scale=scale,weight=weight)
    actual=joblib.load(weights).anomaly_score(frame[IPS+auxiliary.numeric_features])
    np.testing.assert_array_equal(actual,expected)
    pred=(actual>model.threshold).astype(np.int8)
    prediction=pd.DataFrame({'source_row':frame.source_row,'truth':frame.Label,'attack':frame.Attack.astype(str),'anomaly_score':actual,'prediction':pred})
    output=folder/'validation_predictions.parquet'
    prediction.to_parquet(output,index=False)
    record={'id':f'conditional-{kind}-{scale}-w{weight}-{seed}','benchmark':NAME,'model':'service_conditional_specialist' if weight==1 else 'service_conditional_graph_fusion',
            'seed':seed,'kind':kind,'conditional_scale':scale,'conditional_weight':weight,'evaluation':'validation','status':'complete',
            'metrics':binary_metrics(frame.Label,actual,model.threshold),'threshold':model.threshold,'infiltration_detection_fraction':fraction(frame,pred),
            'evaluation_rows':len(frame),'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(output),'prediction_sha256':sha256(output),
            'training_source':auxiliary_record,'graph_base_model_sha256':base_record['model_sha256'],
            'plan_sha256':sha256(PLAN),'cold_full_model_replay_equal':True,'new_test_evaluations':0,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
    write_json(folder/'run.json',record)
    print(record['id'],record['metrics']['macro_f1'],record['infiltration_detection_fraction'],flush=True)
    return record


def evaluate(seed,recipes):
    names=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    frame=read_rows(np.load(PROCESSED/f'split-{seed}.npz')['validation'],['Label','Attack']+IPS+names)
    base=read_json(BENCHMARK/'graph_fusion'/f'w0.2-{seed}'/'run.json')
    assert sha256(base['model_path'])==base['model_sha256'] and sha256(base['prediction_path'])==base['prediction_sha256']
    b=pd.read_parquet(base['prediction_path'])
    np.testing.assert_array_equal(b.source_row,frame.source_row)
    result=[]
    for kind in KINDS:
        selected=[r for r in recipes if r[0]==kind]
        if not selected:
            continue
        auxiliary=train(seed,kind)
        a=joblib.load(auxiliary['model_path']).anomaly_score(frame[names])
        for _,scale,weight in selected:
            result.append(publish(seed,kind,scale,weight,frame,auxiliary,base,a,b.anomaly_score.to_numpy()))
    return result


def run():
    pa.set_cpu_count(4)
    assert read_json(RESEARCH/'nf_cic2018_graph_models_validation.json')['passed']
    plan={'benchmark':NAME,'study':'post-first-test-service-conditional-normal-corruption-v1','screening_seed':42,
          'normal_sample_size':80000,'conditional_keys':['PROTOCOL','L4_DST_PORT'],
          'corruption':'Keep protocol and destinationport unchanged. Independently permute each other numeric column within each exact protocol/destinationport Normal training group; retain singleton groups. Recompute semantic fields from the resulting raw columns.',
          'representations':KINDS,'raw_features':49,'derived_features':SEMANTIC,'derived_feature_count':16,'estimator':PARAMS,
          'scaling':'Verified all-Normal training raw49MinMax. Additional16featureMinMax fit only to the sampled Normal training flows. Clip both[-10,10].',
          'fusion':'Fixed original0.8graph+0.2communication-statistics base. Linear auxiliary weights .025/.05/.1/.2; raw or whole-unlabeled-graph upperCDF scale.',
          'screening_recipes':18,'maximum_total_validation_recipes':21,'maximum_auxiliary_fits':5,
          'screening_selection':'Among16fusion recipes with seed42Infilteration recall>=original+.03, maximum validationMacro-F1 thenAP. If none, stop after18screening records; standalone2recipes are diagnostics only.',
          'confirmation_seeds':[2025,2026,24],'threshold':'Published500float32 min/max validation thresholds, strictgreater, firstmaximum binaryMacro-F1.',
          'main_freeze_gate':'Project3seed mean>=original fusionvalidationmean+.001; every matchingseed gain>=-.0005; meanInfilteration recallgain>=.05. Noautomatic test evaluation.',
          'resource_budget':'Four CPUthreads,22GiB process-tree RSS and2hours, no new boosting trials.',
          'prior_test_rounds':1,'prior_test_metric_records':14,'motivation':'Validation diagnosis: most missed infiltration flows use common DNS/HTTPS/RDP services. Global column corruption often distinguishes services rather than dependencies inside services.',
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'diagnosis_sha256':sha256(RESEARCH/'nf_cic2018_weak_class_diagnosis.json'),
          'graph_verification_sha256':sha256(RESEARCH/'nf_cic2018_graph_models_validation.json'),'source_sha256':sha256(Path(__file__)),
          'dependencies_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ['nf_cic2018_graph_moments.py','nf_cic2018_graph_fusion.py','nf_cic2018_rank_calibration.py','nf_extension.py']},
          'declared_at':datetime.now(timezone.utc).isoformat(),'new_test_evaluations':0,'sota_claim_allowed':False}
    if PLAN.exists():
        old=read_json(PLAN)
        assert all(old.get(k)==v for k,v in plan.items() if k!='declared_at')
    else:
        write_json(PLAN,plan)
    recipes=[(k,'raw',1.) for k in KINDS]+[(k,s,w) for k in KINDS for s in ['raw','percentile'] for w in WEIGHTS]
    rows=evaluate(42,recipes)
    baseline=read_json(BENCHMARK/'graph_fusion'/'w0.2-42'/'run.json')
    reference=pd.read_parquet(baseline['prediction_path'])
    baseline_recall=float(reference.loc[reference.attack.eq('Infilteration'),'prediction'].mean())
    passing=[r for r in rows if r['conditional_weight']<1 and r['infiltration_detection_fraction']>=baseline_recall+.03]
    if not passing:
        result={'status':'screen_rejected','validation_recipes':18,'run_ids':[r['id'] for r in rows],'freeze_eligible':False,
                'reason':'None of16fusion recipes improved seed42infiltration recall by .03.','plan_sha256':sha256(PLAN),'new_test_evaluations':0,'sota_claim_allowed':False}
    else:
        chosen=max(passing,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']))
        selection={k:chosen[k] for k in ['id','kind','conditional_scale','conditional_weight']}
        write_json(STUDY/'selection.json',{**selection,'plan_sha256':sha256(PLAN)})
        for seed in [2025,2026,24]:
            rows.extend(evaluate(seed,[(chosen['kind'],chosen['conditional_scale'],chosen['conditional_weight'])]))
        project=[r for r in rows if r['seed'] in [42,2025,2026] and all(r[k]==selection[k] for k in ['kind','conditional_scale','conditional_weight'])]
        assert len(project)==3 and len(rows)==21
        gains=[];recall_gains=[];old_values=[]
        for record in project:
            old=read_json(BENCHMARK/'graph_fusion'/f"w0.2-{record['seed']}"/'run.json')
            old_values.append(old['metrics']['macro_f1'])
            gains.append(record['metrics']['macro_f1']-old['metrics']['macro_f1'])
            p=pd.read_parquet(old['prediction_path'])
            recall_gains.append(record['infiltration_detection_fraction']-float(p.loc[p.attack.eq('Infilteration'),'prediction'].mean()))
        values=[r['metrics']['macro_f1'] for r in project]
        result={'status':'complete','selected_recipe':selection,'validation_recipes':21,'run_ids':[r['id'] for r in rows],
                'project_mean_macro_f1':float(np.mean(values)),'project_sample_std_macro_f1':float(np.std(values,ddof=1)),
                'matching_seed_gains':gains,'mean_infiltration_recall_gain':float(np.mean(recall_gains)),
                'freeze_eligible':bool(min(gains)>=-.0005 and np.mean(values)>=np.mean(old_values)+.001 and np.mean(recall_gains)>=.05),
                'plan_sha256':sha256(PLAN),'new_test_evaluations':0,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_cic2018_conditional_validation.json',result)
    progress(result['status'],**{k:v for k,v in result.items() if k!='status'})
    return result


if __name__=='__main__':
    from flowscope.nf_cic2018_conditional import run
    run()

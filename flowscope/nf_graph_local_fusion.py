"""Normal-only inductive graph/local-flow complementarity, validation-only finite study."""
from pathlib import Path
from dataclasses import dataclass,field
from datetime import datetime,timezone
import time
import joblib,numpy as np,pandas as pd
from .nf_direction_challenge import DirectionBundle
from .nf_service_density import feature_keys
from .nf_extension import NAME,PROCESSED,BENCHMARK,IPS,threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256


@dataclass
class JointFrequency:
    counts:dict
    features:list
    normal_rows:int
    def anomaly_score(self,frame):
        count=feature_keys(frame,self.features).map(self.counts).fillna(0).to_numpy(dtype=float);z=self.normal_rows+len(self.counts)+1
        return np.asarray(-np.log((count+1)/z)/np.log(z),dtype=np.float32)


@dataclass
class GraphLocalFusion:
    graph:object
    local:object
    local_weight:float
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True
    def anomaly_score(self,frame):return np.asarray((1-self.local_weight)*self.graph.anomaly_score(frame)+self.local_weight*self.local.anomaly_score(frame),dtype=np.float32)


def develop():
    graph_record=next(r for r in read_json(RESEARCH/'nf_direction_confirmation_validation.json')['runs'] if r['seed']==42)
    copula_record=read_json(BENCHMARK/'runs/normal_copula_extra_trees_50000-42/run.json');stat_record=read_json(BENCHMARK/'service_confirmation/seed-42/validation.json');weights=[.01,.025,.05,.1,.2,.4]
    plan={'benchmark':NAME,'phase':'post_second_test_validation_development','seed':42,'local_families':['numeric_copula','joint_protocol_service_ttl_frequency'],'local_weights':weights,
          'graph':'Fixed bidirectional normal graph ExtraTrees512; no IP-name lookup',
          'local':'Normal-only numeric-vs-column-permutation ExtraTrees256, or smoothed normal joint PROTOCOL/L4_DST_PORT/MIN_TTL/MAX_TTL frequency. Joint-frequency copy excludes all IP-pair counts.',
          'fitting':'No new base fits. Fixed convex score mixtures, float32; score is not calibrated attack probability. No host-specific or self-loop exceptions.',
          'threshold':'500float32 validation min/max grid, first maximum Macro-F1, score>threshold',
          'selection':'Validation Macro-F1 then AP among12recipes; screening requires >=0.00002 Macro-F1 gain or tie with>=0.0001 AP gain over fixed graph. Any new tests require separate three-seed mean gain>=0.00002, no seed loss>0.0001.',
          'base_model_sha256':{'graph':graph_record['model_sha256'],'copula':copula_record['model_sha256'],'joint_source':stat_record['model_sha256']},
          'source_sha256':sha256(Path(__file__)),'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'first_and_second_test_already_opened':True,
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    file=RESEARCH/'nf_graph_local_fusion_plan.json'
    if not file.exists():write_json(file,plan)
    elif any(read_json(file).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Graph/local fusion plan changed')
    for r in [graph_record,copula_record,stat_record]:assert sha256(Path(r['model_path']))==r['model_sha256']
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');val=frame.iloc[ix['validation']]
    graph=joblib.load(graph_record['model_path']);copula=joblib.load(copula_record['model_path']);stat=joblib.load(stat_record['model_path']);joint=JointFrequency(stat.feature_counts.copy(),stat.feature_names.copy(),stat.normal_rows);del stat
    assert not hasattr(joint,'pair_counts');graph_score=graph.anomaly_score(val);rows=[]
    for family,local in [('numeric_copula',copula),('joint_protocol_service_ttl_frequency',joint)]:
        local_score=local.anomaly_score(val)
        for weight in weights:
            id=f'graph_local_{family}_{weight}-42';dest=BENCHMARK/'graph_local_fusion'/id;dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
            if old and old['plan_sha256']==sha256(file):rows.append(old);continue
            started=time.perf_counter();model=GraphLocalFusion(graph,local,weight);score=np.asarray((1-weight)*graph_score+weight*local_score,dtype=np.float32);model.threshold,_=threshold_500(val.Label,score);metrics=binary_metrics(val.Label,score,model.threshold)
            model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(file),'host_id_lookup':False,'local_family':family,'first_and_second_test_already_opened':True,'score_semantics':'Convex auxiliary anomaly score, not attack probability'}
            path=dest/'model.joblib';joblib.dump(model,path,compress=3);np.testing.assert_array_equal(joblib.load(path).anomaly_score(val),score)
            renamed=val.copy();mapping={h:'different-'+str(i) for i,h in enumerate(pd.unique(pd.concat([val[c].astype(str) for c in IPS])))}
            for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
            np.testing.assert_array_equal(model.anomaly_score(renamed),score)
            prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':val.source_row.to_numpy(),'truth':val.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
            r={'id':id,'model':'inductive_graph_local_fusion','benchmark':NAME,'seed':42,'status':'complete','evaluation':'validation','local_family':family,'local_weight':weight,'threshold':model.threshold,'metrics':metrics,
               'model_path':str(path),'model_sha256':sha256(path),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(file),'elapsed_seconds':time.perf_counter()-started,
               'host_renaming_scores_bitwise_equal':True,'whole_graph_reload_bitwise_equal':True,'first_and_second_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
            write_json(dest/'run.json',r);rows.append(r);print(family,weight,metrics['macro_f1'],metrics['pr_auc_average_precision'],flush=True)
    best=max(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']));gain=best['metrics']['macro_f1']-graph_record['metrics']['macro_f1'];ap=best['metrics']['pr_auc_average_precision']-graph_record['metrics']['pr_auc_average_precision']
    result={'status':'complete','runs':rows,'selected_development_id':best['id'],'screening_qualified':gain>=.00002 or(abs(gain)<1e-12 and ap>=.0001),'macro_f1_gain':gain,'average_precision_gain':ap,'first_and_second_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_graph_local_fusion_validation.json',result);return result


if __name__=='__main__':
    from flowscope.nf_graph_local_fusion import develop
    develop()

"""Fixed-weight normal-support/learned-flow anomaly fusion, validation only."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,pandas as pd
from .nf_extension import PROCESSED,BENCHMARK,NAME,threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256


@dataclass
class FlowFusionBundle:
    support:object
    flow:object
    flow_weight:float
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=False

    def anomaly_score(self,frame):
        return np.asarray(self.support.anomaly_score(frame).astype(float)+self.flow_weight*self.flow.anomaly_score(frame).astype(float),dtype=np.float32)


def develop():
    primary=read_json(BENCHMARK/'runs/normal_density_novelty_0.05-42/run.json')
    flow=read_json(BENCHMARK/'runs/normal_copula_extra_trees_50000-42/run.json')
    plan={'benchmark':NAME,'seed':42,'support_model_sha256':primary['model_sha256'],'flow_model_sha256':flow['model_sha256'],
          'flow_weights':[.01,.02,.05,.1,.2,.5],
          'score':'Fixed sum of normal pair/TTL support score and auxiliary ExtraTrees feature-dependence anomaly score. No fitted meta-classifier or OOF claim.',
          'selection':'Validation Macro-F1, AP tie break; disclosed six fixed weights','threshold':'Published500float32 validation min/max grid, first maximum Macro-F1',
          'limitations':'Normal communication support retains IP identities; 49 numeric flow classifier excludes identities. Dataset TTL/topology artifacts still apply.',
          'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    p=RESEARCH/'nf_flow_fusion_plan.json'
    if not p.exists():write_json(p,plan)
    else:
        old=read_json(p)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Flow fusion plan changed')
    support=joblib.load(primary['model_path']);numeric=joblib.load(flow['model_path']);ix=np.load(PROCESSED/'split-42.npz');v=pd.read_parquet(PROCESSED/'raw_rows.parquet').iloc[ix['validation']];rows=[]
    for weight in plan['flow_weights']:
        id=f'normal_flow_fusion_{weight}-42';dest=BENCHMARK/'runs'/id;dest.mkdir(parents=True,exist_ok=True);model=FlowFusionBundle(support,numeric,weight)
        score=model.anomaly_score(v);model.threshold,_=threshold_500(v.Label,score);metrics=binary_metrics(v.Label,score,model.threshold)
        model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(p),'limitations':plan['limitations'],'identity_invariant':False}
        weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);np.testing.assert_allclose(joblib.load(weights).anomaly_score(v.iloc[:64]),score[:64],rtol=2e-5,atol=1e-7)
        prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':v.source_row.to_numpy(),'truth':v.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
        r={'id':id,'model':'normal_flow_fusion','flow_weight':weight,'status':'complete','benchmark':NAME,'seed':42,'evaluation':'validation','metrics':metrics,'threshold':model.threshold,
           'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(p),
           'identity_invariant':False,'limitations':plan['limitations'],'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'run.json',r);rows.append(r);print(weight,metrics['macro_f1'],metrics['pr_auc_average_precision'],metrics['confusion_matrix'],flush=True)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']),reverse=True)
    result={'selected_run_id':ranking[0]['id'],'runs':rows,'test_performance_evaluated':False,'sota_claim_allowed':False};write_json(RESEARCH/'nf_flow_fusion_development.json',result);return result


if __name__=='__main__':
    from flowscope.nf_flow_fusion import develop
    print('Selected',develop()['selected_run_id'])

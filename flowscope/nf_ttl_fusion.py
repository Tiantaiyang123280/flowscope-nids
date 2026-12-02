"""Predeclared normal-only graph/TTL anomaly fusion and artifact audit."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import time
import numpy as np,pandas as pd,joblib
from .nf_extension import PROCESSED,BENCHMARK,NAME,threshold_500,binary_metrics,IPS
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def ttl_keys(frame):
    return frame[['MIN_TTL','MAX_TTL']].astype(str).agg('>'.join,axis=1)


@dataclass
class GraphTTLBundle:
    graph:object
    ttl_counts:dict
    normal_rows:int
    graph_weight:float
    mode:str='arithmetic'
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        g=self.graph.anomaly_score(frame).astype(float)
        f=ttl_keys(frame).map(self.ttl_counts).fillna(0).to_numpy(dtype=float)
        z=float(self.normal_rows+len(self.ttl_counts)+1)
        t=-np.log((f+1)/z)/np.log(z)
        if self.mode=='arithmetic':score=self.graph_weight*g+(1-self.graph_weight)*t
        elif self.mode=='geometric':score=np.power(np.maximum(g,1e-12),self.graph_weight)*np.power(np.maximum(t,1e-12),1-self.graph_weight)
        else:raise ValueError('Unknown fusion mode')
        return np.asarray(score,dtype=np.float32)


def develop():
    path=RESEARCH/'nf_ttl_fusion_plan.json'
    plan={'benchmark':NAME,'development_seed':42,'graph_model':'graph_role_logistic_aug0',
          'weights':[.1,.25,.5,.75,.9],'modes':['arithmetic','geometric'],
          'ttl_features':['MIN_TTL','MAX_TTL'],'ttl_score':'-log((normal-training TTL-pair frequency+1)/(normal rows+distinct pairs+1))/log(normal rows+distinct pairs+1)',
          'selection':'Validation Macro-F1, AP tie break. All ten candidates disclosed. No feature fits or fusion weights learned from validation labels.',
          'threshold':'Exactly500float32 min/max validation thresholds; score>threshold, first best binary Macro-F1',
          'motivation':'Check complementary failure modes of numeric graph-role compatibility and TTL support. TTL is an acknowledged benchmark artifact; no real-world generalization claim.',
          'source_sha256':sha256(Path(__file__)),'graph_confirmation_sha256':sha256(RESEARCH/'nf_confirmation_validation.json'),
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    if path.exists():
        old=read_json(path)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('TTL fusion plan changed')
    else:write_json(path,plan)
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');fit=frame.iloc[ix['train_benign']];v=frame.iloc[ix['validation']]
    record=read_json(BENCHMARK/'confirmation/seed-42/validation.json');graph=joblib.load(record['items']['primary']['model_path'])
    counts={str(k):int(n) for k,n in ttl_keys(fit).value_counts().items()};rows=[]
    for mode in plan['modes']:
        for weight in plan['weights']:
            id=f'graph_ttl_{mode}_{weight}-42';dest=BENCHMARK/'runs'/id;dest.mkdir(parents=True,exist_ok=True);file=dest/'run.json'
            old=read_json(file)
            if old and old.get('status')=='complete' and old['plan_sha256']==sha256(path):rows.append(old);continue
            start=time.perf_counter();model=GraphTTLBundle(graph,counts,len(fit),weight,mode)
            score=model.anomaly_score(v);model.threshold,_=threshold_500(v.Label,score);metrics=binary_metrics(v.Label,score,model.threshold)
            model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(path),'scope':'Normal training graph statistics and normal TTL frequencies only; no persistent host identifiers','known_limitation':'TTL extraction artifacts and full evaluation-partition graph context'}
            weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);np.testing.assert_array_equal(joblib.load(weights).anomaly_score(v),score)
            prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':v.source_row.to_numpy(),'truth':v.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
            r={'id':id,'benchmark':NAME,'seed':42,'status':'complete','model':'graph_ttl_fusion','mode':mode,'graph_weight':weight,'evaluation':'validation',
               'plan_sha256':sha256(path),'metrics':metrics,'threshold':model.threshold,'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),
               'prediction_sha256':sha256(prediction),'elapsed_seconds':time.perf_counter()-start,'finished_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
            write_json(file,r);rows.append(r);print({'mode':mode,'weight':weight,'macro_f1':metrics['macro_f1'],'AP':metrics['pr_auc_average_precision']},flush=True)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']),reverse=True)
    result={'benchmark':NAME,'development_seed':42,'selected_run_id':ranking[0]['id'],'ranking':[{'id':r['id'],'macro_f1':r['metrics']['macro_f1'],'AP':r['metrics']['pr_auc_average_precision']} for r in ranking],
            'plan_sha256':sha256(path),'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_ttl_fusion_development.json',result);return result


if __name__=='__main__':
    from flowscope.nf_ttl_fusion import develop
    print(develop())

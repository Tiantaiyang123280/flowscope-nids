"""Protocol/service-conditioned normal statistics, with no hand-written host exception."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,pandas as pd
from .nf_extension import PROCESSED,BENCHMARK,NAME,IPS,threshold_500,binary_metrics
from .nf_density import pair_keys
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def feature_keys(frame,features):
    return frame[features].apply(pd.to_numeric,errors='raise').fillna(0).astype(float).astype(str).agg('>'.join,axis=1)


@dataclass
class ServiceDensityBundle:
    pair_counts:dict
    feature_counts:dict
    feature_names:list
    normal_rows:int
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=False

    def anomaly_score(self,frame):
        p=pair_keys(frame).map(self.pair_counts).fillna(0).to_numpy(dtype=float)
        f=feature_keys(frame,self.feature_names).map(self.feature_counts).fillna(0).to_numpy(dtype=float)
        z=self.normal_rows+len(self.feature_counts)+1
        return np.asarray((p==0).astype(float)+.05*(-np.log((f+1)/z)/np.log(z)),dtype=np.float32)


def fit_service(frame,features):
    return ServiceDensityBundle(pair_keys(frame).value_counts().to_dict(),feature_keys(frame,features).value_counts().to_dict(),features,len(frame))


def develop():
    recipes=[['MIN_TTL','MAX_TTL'],['PROTOCOL','MIN_TTL','MAX_TTL'],['PROTOCOL','L4_DST_PORT','MIN_TTL','MAX_TTL'],['PROTOCOL','L4_SRC_PORT','L4_DST_PORT','MIN_TTL','MAX_TTL']]
    plan={'benchmark':NAME,'seed':42,'feature_recipes':recipes,'normal_feature_surprisal_weight':.05,
          'training':'Benign training only; normal directed-IP-pair support plus smoothed normal protocol/service/TTL joint counts',
          'selection':'Validation Macro-F1 then AP, four fixed feature sets; no host-specific rules or labeled attack training',
          'threshold':'500float32 min/max validation thresholds; first maximum Macro-F1',
          'motivation':'Study whether protocol/service context can distinguish rare normal communication from anomalous topology with similar marginal TTL',
          'limitations':'Persistent normal IP pair identities, coarse statistical support, dataset feature artifacts; no cross-network claim',
          'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    p=RESEARCH/'nf_service_density_plan.json'
    if not p.exists():write_json(p,plan)
    else:
        old=read_json(p)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Service density plan changed')
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet',columns=IPS+sorted(set(sum(recipes,[])))+['source_row','Label']);ix=np.load(PROCESSED/'split-42.npz');fit=frame.iloc[ix['train_benign']];v=frame.iloc[ix['validation']];rows=[]
    for number,features in enumerate(recipes):
        id=f'normal_service_density_{number}-42';dest=BENCHMARK/'runs'/id;dest.mkdir(parents=True,exist_ok=True);model=fit_service(fit,features);score=model.anomaly_score(v)
        model.threshold,_=threshold_500(v.Label,score);metrics=binary_metrics(v.Label,score,model.threshold);model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(p),'limitations':plan['limitations'],'identity_invariant':False}
        weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);np.testing.assert_array_equal(joblib.load(weights).anomaly_score(v.iloc[:64]),score[:64])
        pred=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':v.source_row.to_numpy(),'truth':v.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(pred,index=False)
        r={'id':id,'model':'normal_service_density','status':'complete','benchmark':NAME,'seed':42,'evaluation':'validation','feature_names':features,'feature_recipe':number,'metrics':metrics,'threshold':model.threshold,
           'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(pred),'prediction_sha256':sha256(pred),'plan_sha256':sha256(p),'identity_invariant':False,'limitations':plan['limitations'],
           'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'run.json',r);rows.append(r);print(number,metrics['macro_f1'],metrics['pr_auc_average_precision'],metrics['confusion_matrix'],flush=True)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']),reverse=True)
    result={'selected_run_id':ranking[0]['id'],'runs':rows,'test_performance_evaluated':False,'sota_claim_allowed':False};write_json(RESEARCH/'nf_service_density_development.json',result);return result


if __name__=='__main__':
    from flowscope.nf_service_density import develop
    print('Selected',develop()['selected_run_id'])

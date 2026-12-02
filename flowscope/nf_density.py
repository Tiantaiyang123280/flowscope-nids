"""Normal communication/TTL density audit with explicit shared-identity dependence."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd,joblib
from .nf_extension import PROCESSED,BENCHMARK,NAME,threshold_500,binary_metrics,IPS
from .nf_ttl_fusion import ttl_keys
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def pair_keys(frame):return frame[IPS[0]].astype(str).str.cat(frame[IPS[1]].astype(str),sep='>')


@dataclass
class NormalDensityBundle:
    pair_counts:dict
    ttl_counts:dict
    normal_rows:int
    ttl_weight:float
    pair_mode:str
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=False

    def anomaly_score(self,frame):
        p=pair_keys(frame).map(self.pair_counts).fillna(0).to_numpy(dtype=float)
        t=ttl_keys(frame).map(self.ttl_counts).fillna(0).to_numpy(dtype=float)
        normalization=lambda f,k:-np.log((f+1)/(self.normal_rows+k+1))/np.log(self.normal_rows+k+1)
        a=(p==0).astype(float) if self.pair_mode=='novelty' else normalization(p,len(self.pair_counts))
        return np.asarray(a+self.ttl_weight*normalization(t,len(self.ttl_counts)),dtype=np.float32)


def fit_density(frame,ttl_weight,pair_mode):
    return NormalDensityBundle({str(k):int(n) for k,n in pair_keys(frame).value_counts().items()},
                               {str(k):int(n) for k,n in ttl_keys(frame).value_counts().items()},len(frame),ttl_weight,pair_mode)


def develop():
    plan={'benchmark':NAME,'seed':42,'pair_modes':['novelty','surprisal'],'ttl_weights':[.05,.1,.25,.5,1.,2.,4.],
          'training':'Benign training records only; Laplace-smoothed marginal normal directed-IP-pair and TTL-pair counts',
          'formula':'Pair novelty or normalized pair surprisal + fixed weight times normalized TTL surprisal',
          'selection':'Validation Macro-F1, average precision tie break; all14recipes saved',
          'threshold':'500 float32 min/max validation grid, first maximum binary Macro-F1, score>threshold',
          'limitations':'This structural statistical baseline retains IP identities and TTL extraction artifacts. Independent IP renaming need not preserve results; no cross-network or identity-invariant claim.',
          'protocol_comparability':'Source GraphIDS exposes IPs for graph construction but does not explicitly specify whether persistent-identity lookup methods are permitted; qualification remains open.',
          'declared_at':datetime.now(timezone.utc).isoformat(),'source_sha256':sha256(Path(__file__)),'test_performance_evaluated':False,'sota_claim_allowed':False}
    path=RESEARCH/'nf_density_plan.json'
    if not path.exists():write_json(path,plan)
    else:
        old=read_json(path)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Density audit plan changed')
    # Only the four required predictors plus labels and original row positions are read.
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet',columns=IPS+['MIN_TTL','MAX_TTL','Label','source_row'])
    ix=np.load(PROCESSED/'split-42.npz');fit=frame.iloc[ix['train_benign']];v=frame.iloc[ix['validation']];rows=[]
    for mode in plan['pair_modes']:
        for weight in plan['ttl_weights']:
            id=f'normal_density_{mode}_{weight}-42';dest=BENCHMARK/'runs'/id;dest.mkdir(parents=True,exist_ok=True);record=dest/'run.json'
            old=read_json(record)
            if old and old.get('status')=='complete' and old['plan_sha256']==sha256(path):rows.append(old);continue
            model=fit_density(fit,weight,mode);score=model.anomaly_score(v);model.threshold,_=threshold_500(v.Label,score);metrics=binary_metrics(v.Label,score,model.threshold)
            model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(path),'limitations':plan['limitations'],'identity_invariant':False}
            weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);np.testing.assert_array_equal(joblib.load(weights).anomaly_score(v),score)
            prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':v.source_row.to_numpy(),'truth':v.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
            r={'id':id,'model':'normal_density','seed':42,'evaluation':'validation','benchmark':NAME,'status':'complete','pair_mode':mode,'ttl_weight':weight,
               'metrics':metrics,'threshold':model.threshold,'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),
               'plan_sha256':sha256(path),'identity_invariant':False,'limitations':plan['limitations'],'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
            write_json(record,r);rows.append(r);print(id,metrics['macro_f1'],metrics['pr_auc_average_precision'],metrics['confusion_matrix'],flush=True)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']),reverse=True)
    result={'benchmark':NAME,'selected_run_id':ranking[0]['id'],'ranking':[{'id':r['id'],'macro_f1':r['metrics']['macro_f1'],'AP':r['metrics']['pr_auc_average_precision']} for r in ranking],
            'identity_invariant':False,'test_performance_evaluated':False,'sota_claim_allowed':False};write_json(RESEARCH/'nf_density_development.json',result);return result


if __name__=='__main__':
    from flowscope.nf_density import develop
    result=develop();print('Selected',result['selected_run_id'])

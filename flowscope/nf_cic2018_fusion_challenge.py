"""Finite supplementary CIC validation fusions, with original transfer primary unchanged."""
from pathlib import Path
from dataclasses import dataclass,field
from datetime import datetime,timezone
import joblib,numpy as np,pandas as pd
from .nf_cic2018_prepare import NAME,BENCHMARK,PROCESSED
from .nf_extension import threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256


@dataclass
class FixedScoreFusion:
    statistic:object
    numeric:object
    statistic_weight:float
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=False
    def anomaly_score(self,frame):
        return np.asarray(self.statistic_weight*self.statistic.anomaly_score(frame)+(1-self.statistic_weight)*self.numeric.anomaly_score(frame),dtype=np.float32)


def develop():
    families=['normal_service_density','service_density_without_ip'];weights=[.05,.1,.25,.5,.75,.9,.95];seed=42
    inputs={family:read_json(BENCHMARK/'runs'/f'{family}-{seed}'/'run.json') for family in families+['numeric_copula_extra_trees']}
    plan={'benchmark':NAME,'phase':'supplemental_validation_development','seed':seed,'families':families,'statistic_weights':weights,
          'score':'w*statistical_anomaly_score+(1-w)*numeric_copula_score, float32; not calibrated attack probability',
          'fitting':'No additional base fits. Reuse existing fixed normal-only transfer models; validation labels select threshold and supplementary recipe only.',
          'threshold':'500float32 validation min/max grid; first maximum binary Macro-F1, strict score>threshold',
          'selection':'Validation Macro-F1 then AP; original fixed transfer primary is unchanged; any promoted supplementary candidate requires multi-seed confirmation before test freeze.',
          'input_records':{k:{'model_sha256':r['model_sha256'],'prediction_sha256':r['prediction_sha256'],'plan_sha256':r['plan_sha256']} for k,r in inputs.items()},
          'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    file=RESEARCH/'nf_cic2018_fusion_challenge_plan.json'
    if not file.exists():write_json(file,plan)
    elif any(read_json(file).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Fusion challenge plan changed')
    for r in inputs.values():assert sha256(Path(r['model_path']))==r['model_sha256'] and sha256(Path(r['prediction_path']))==r['prediction_sha256']
    numeric=joblib.load(inputs['numeric_copula_extra_trees']['model_path']);flow=pd.read_parquet(inputs['numeric_copula_extra_trees']['prediction_path']);rows=[]
    for family in families:
        statistic=joblib.load(inputs[family]['model_path']);base=pd.read_parquet(inputs[family]['prediction_path']);np.testing.assert_array_equal(base.source_row,flow.source_row);np.testing.assert_array_equal(base.truth,flow.truth)
        for w in weights:
            id=f'{family}_numeric_w{w}-{seed}';dest=BENCHMARK/'fusion_challenge'/id;dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
            if old and old['plan_sha256']==sha256(file):rows.append(old);continue
            score=np.asarray(w*base.anomaly_score.to_numpy()+(1-w)*flow.anomaly_score.to_numpy(),dtype=np.float32)
            model=FixedScoreFusion(statistic,numeric,w);model.threshold,_=threshold_500(base.truth,score);metrics=binary_metrics(base.truth,score,model.threshold)
            model.metadata={'protocol':NAME,'seed':seed,'plan_sha256':sha256(file),'family':family,'score_semantics':plan['score'],'host_id_lookup':family=='normal_service_density'}
            path=dest/'model.joblib';joblib.dump(model,path,compress=3)
            prediction=dest/'validation_predictions.parquet';base.assign(anomaly_score=score,prediction=(score>model.threshold).astype(np.int8)).to_parquet(prediction,index=False)
            record={'id':id,'benchmark':NAME,'seed':seed,'evaluation':'validation','status':'complete','statistical_family':family,'statistic_weight':w,'metrics':metrics,'threshold':model.threshold,
                    'model_path':str(path),'model_sha256':sha256(path),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(file),
                    'base_fits':0,'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
            write_json(dest/'run.json',record);rows.append(record);print(id,metrics['macro_f1'],metrics['pr_auc_average_precision'],flush=True)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']),reverse=True)
    result={'status':'complete','selected_development_id':ranking[0]['id'],'runs':rows,'original_fixed_transfer_primary_unchanged':True,'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_cic2018_fusion_challenge_validation.json',result);return result


if __name__=='__main__':
    from flowscope.nf_cic2018_fusion_challenge import develop
    develop()

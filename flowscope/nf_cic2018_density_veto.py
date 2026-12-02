"""Validation-only normal-frequency evidence for suppressing graph false alarms."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from .nf_cic2018_paper20_prepare import NAME,PROCESSED,BENCHMARK,IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_dns_density import CONTEXT,VOLUME,MODES,FrequencyLevel,NormalResponseDensity,matrices,component,load_component
from .nf_extension import threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256

PLAN=RESEARCH/'nf_cic2018_density_veto_plan.json'
STUDY=BENCHMARK/'density_veto'
WEIGHTS=[.025,.05,.1,.2]
FORMULAS=['offset','power']


def apply_veto(base,density,formula,weight):
    b=np.asarray(base,dtype=np.float32);d=np.asarray(density,dtype=np.float32)
    if formula=='offset':return np.asarray(b-weight*(1-d),dtype=np.float32)
    if formula=='power':return np.asarray(b*np.maximum(d,1e-7)**weight,dtype=np.float32)
    raise ValueError('未知正常证据融合方式')


@dataclass
class NormalVetoFusion:
    base_reference:dict
    density_reference:dict
    formula:str
    weight:float
    numeric_features:list
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        base=load_component(self.base_reference).anomaly_score(frame)
        if self.weight==0:return base
        return apply_veto(base,load_component(self.density_reference).anomaly_score(frame),self.formula,self.weight)


def progress(phase,**values):
    write_json(RESEARCH/'nf_cic2018_density_veto_progress.json',{'status':phase,'new_test_evaluations':0,**values})
    print(phase,values,flush=True)


def density(seed,identity,width):
    if seed==42:
        source=read_json(BENCHMARK/'dns_density'/f'aux-{identity}-b{width}-42'/'training.json')
        assert source['model_sha256']==sha256(source['model_path'])
        return source
    folder=STUDY/f'aux-{identity}-b{width}-{seed}';folder.mkdir(parents=True,exist_ok=True)
    old=read_json(folder/'training.json')
    if old:
        assert old['plan_sha256']==sha256(PLAN) and old['model_sha256']==sha256(old['model_path'])
        return old
    split_path=PROCESSED/f'split-{seed}.npz';split=np.load(split_path);ids=split['train_benign']
    assert not np.intersect1d(ids,np.r_[split['validation'],split['test']]).size
    progress('fitting_normal_frequency_evidence',seed=seed,identity=identity,byte_width=width)
    normal=read_rows(ids,['Label']+IPS+CONTEXT+VOLUME);assert normal.Label.eq(0).all()
    service=FrequencyLevel.fit(*matrices(normal,width));hosts={}
    specific=None
    if identity=='source':
        hosts={h:i+1 for i,h in enumerate(sorted(normal[IPS[0]].astype(str).unique()))}
        specific=FrequencyLevel.fit(*matrices(normal,width,hosts))
    model=NormalResponseDensity(service,specific,hosts,width,identity)
    model.metadata={'protocol':NAME,'seed':seed,'identity':identity,'byte_width':width,'normal_rows':len(ids),'training_role':'train_benign',
                    'backoff_min_context_count':32,'split_sha256':sha256(split_path),'plan_sha256':sha256(PLAN)}
    path=folder/'density.joblib';joblib.dump(model,path,compress=3)
    record={'seed':seed,'identity':identity,'byte_width':width,'normal_rows':len(ids),'model_path':str(path),'model_sha256':sha256(path),
            'split_sha256':sha256(split_path),'plan_sha256':sha256(PLAN),'new_test_evaluations':0,'finished_at':datetime.now(timezone.utc).isoformat()}
    write_json(folder/'training.json',record)
    return record


def evaluate(seed,recipes,include_control=False):
    names=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    frame=read_rows(np.load(PROCESSED/f'split-{seed}.npz')['validation'],['Label','Attack']+IPS+names)
    prior=read_json(BENCHMARK/'copula_fusion'/f'expanded-percentile-w0.2-{seed}'/'run.json')
    assert prior['model_sha256']==sha256(prior['model_path']) and prior['prediction_sha256']==sha256(prior['prediction_path'])
    base=pd.read_parquet(prior['prediction_path']);np.testing.assert_array_equal(base.source_row,frame.source_row)
    all_recipes=([('service',1,'offset',0.)] if include_control else [])+list(recipes)
    rows=[];cached={}
    for identity,width,formula,weight in all_recipes:
        key=(identity,width)
        if key not in cached:
            training=density(seed,identity,width)
            cached[key]=(training,joblib.load(training['model_path']).anomaly_score(frame))
        training,score=cached[key]
        folder=STUDY/f'{identity}-b{width}-{formula}-w{weight}-{seed}';folder.mkdir(parents=True,exist_ok=True)
        old=read_json(folder/'run.json')
        if old:
            assert old['plan_sha256']==sha256(PLAN) and old['model_sha256']==sha256(old['model_path']) and old['prediction_sha256']==sha256(old['prediction_path'])
            rows.append(old);continue
        expected=base.anomaly_score.to_numpy() if weight==0 else apply_veto(base.anomaly_score.to_numpy(),score,formula,weight)
        model=NormalVetoFusion(component(prior['model_path']),component(training['model_path']),formula,weight,names)
        model.threshold=prior['threshold'] if weight==0 else threshold_500(frame.Label,expected)[0]
        model.metadata={'protocol':NAME,'seed':seed,'plan_sha256':sha256(PLAN),'identity':identity,'byte_width':width,
                        'role':'cached_base_control' if weight==0 else 'validation_candidate','normal_only_density_training':True}
        path=folder/'model.joblib';joblib.dump(model,path,compress=3)
        pred=(expected>model.threshold).astype(np.int8)
        output=folder/'validation_predictions.parquet'
        pd.DataFrame({'source_row':frame.source_row,'truth':frame.Label,'attack':frame.Attack.astype(str),'anomaly_score':expected,'prediction':pred}).to_parquet(output,index=False)
        components={'base':model.base_reference,'density':model.density_reference}
        write_json(folder/'components.json',{'components':components,'required_fields':IPS+names,'classes':['Benign','Attack'],'plan_sha256':sha256(PLAN)})
        mask=frame.Attack.astype(str).eq('Infilteration');assert int(mask.sum())==3763
        record={'id':f'density_veto-{identity}-b{width}-{formula}-w{weight}-{seed}','benchmark':NAME,'model':'normal_density_veto',
                'seed':seed,'identity':identity,'byte_width':width,'veto_formula':formula,'veto_weight':weight,'evaluation':'validation','status':'complete',
                'metrics':binary_metrics(frame.Label,expected,model.threshold),'threshold':model.threshold,'evaluation_rows':len(frame),
                'infiltration_detection_fraction':float(pred[mask].mean()),'model_path':str(path),'model_sha256':sha256(path),'prediction_path':str(output),
                'prediction_sha256':sha256(output),'components':components,'training_source':training,'plan_sha256':sha256(PLAN),
                'new_test_evaluations':0,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
        write_json(folder/'run.json',record);rows.append(record)
        print(record['id'],record['metrics']['macro_f1'],record['infiltration_detection_fraction'],flush=True)
    return rows


def replay(rows):
    names=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    for r in rows:
        progress('cold_replaying_selected_normal_veto',seed=r['seed'],id=r['id'])
        frame=read_rows(np.load(PROCESSED/f"split-{r['seed']}.npz")['validation'],IPS+names)
        np.testing.assert_array_equal(joblib.load(r['model_path']).anomaly_score(frame),pd.read_parquet(r['prediction_path']).anomaly_score)


def run():
    pa.set_cpu_count(4)
    receipt=RESEARCH/'nf_cic2018_dns_density_models_validation.json';assert read_json(receipt)['passed']
    plan={'benchmark':NAME,'study':'post-first-test-normal-frequency-false-alarm-suppression-v1','screening_seed':42,
          'source_density_modes':[list(m) for m in MODES],'formulas':FORMULAS,'weights':WEIGHTS,
          'formula_definitions':{'offset':'base-w*(1-density)','power':'base*max(density,1e-7)**w'},
          'base':'Same-seed verified expanded graph/copula fusion. Normal-response density fitted from train_benign only; no validation or test rows in frequency tables.',
          'motivation':'Validation diagnosis:121basefalsepositives, most with observed Normal request/response patterns; truepositives have density median1. Targetfalse-alarm suppression while retaining infiltration recall.',
          'screening_recipes':33,'maximum_validation_recipes':36,'maximum_new_density_fits':3,'maximum_new_forest_fits':0,
          'selection':'One unchanged baseline control plus32fixed recipes. Highest Macro-F1 thenAP among recipes>=base+.00025 and infiltrationrecall>=base-.005 on seed42. If none stop33. Freeze mode/formula/weight before2025/2026/24.',
          'confirmation_seeds':[2025,2026,24],'main_freeze_gate':'Projectmean>=base+.0005 and originalfusion+.001; everymatchingseedMacro-F1>=base-.0005; meaninfiltrationrecall>=base-.005 and meanAP>=base-.0005. Noautomatic test evaluation.',
          'threshold':'Exactly500float32 min/max validation thresholds, firstmaximum binaryMacro-F1 and strictgreater. Unchanged control retains the original frozen validation threshold.',
          'source_density_audit_sha256':sha256(receipt),'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),
          'source_sha256':sha256(Path(__file__)),'dependencies_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_dns_density.py','nf_cic2018_copula_fusion.py','nf_extension.py']},
          'prior_test_rounds':1,'prior_test_metric_records':14,'resource_budget':'CPU4threads,22GiB process tree,2hours; zero boosting trials.',
          'declared_at':datetime.now(timezone.utc).isoformat(),'new_test_evaluations':0,'sota_claim_allowed':False}
    if PLAN.exists():
        old=read_json(PLAN);assert all(old.get(k)==v for k,v in plan.items() if k!='declared_at')
    else:write_json(PLAN,plan)
    recipes=[(identity,width,formula,w) for identity,width in MODES for formula in FORMULAS for w in WEIGHTS]
    rows=evaluate(42,recipes,True)
    prior=read_json(BENCHMARK/'copula_fusion/expanded-percentile-w0.2-42/run.json')
    eligible=[r for r in rows if r['veto_weight']>0 and r['metrics']['macro_f1']>=prior['metrics']['macro_f1']+.00025 and r['infiltration_detection_fraction']>=prior['infiltration_detection_fraction']-.005]
    if not eligible:
        result={'status':'screen_rejected','validation_recipes':33,'run_ids':[r['id'] for r in rows],'freeze_eligible':False,'reason':'No normal-veto recipe met seed42Macro-F1 and infiltration-retention gates.'}
    else:
        chosen=max(eligible,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']))
        selected={k:chosen[k] for k in ['id','identity','byte_width','veto_formula','veto_weight']}
        write_json(STUDY/'selection.json',{**selected,'plan_sha256':sha256(PLAN)})
        for seed in [2025,2026,24]:rows.extend(evaluate(seed,[(chosen['identity'],chosen['byte_width'],chosen['veto_formula'],chosen['veto_weight'])]))
        selected_rows=[r for r in rows if all(r[k]==selected[k] for k in ['identity','byte_width','veto_formula','veto_weight'])]
        replay(selected_rows)
        project=[r for r in selected_rows if r['seed'] in [42,2025,2026]];assert len(project)==3 and len(rows)==36
        values=[];priors=[];original=[];gains=[];recall=[];ap=[]
        for r in project:
            p=read_json(BENCHMARK/'copula_fusion'/f"expanded-percentile-w0.2-{r['seed']}"/'run.json')
            values.append(r['metrics']['macro_f1']);priors.append(p['metrics']['macro_f1']);gains.append(values[-1]-priors[-1])
            original.append(read_json(BENCHMARK/'graph_fusion'/f"w0.2-{r['seed']}"/'run.json')['metrics']['macro_f1'])
            recall.append(r['infiltration_detection_fraction']-p['infiltration_detection_fraction']);ap.append(r['metrics']['pr_auc_average_precision']-p['metrics']['pr_auc_average_precision'])
        result={'status':'complete','selected_recipe':selected,'validation_recipes':36,'run_ids':[r['id'] for r in rows],
                'project_mean_macro_f1':float(np.mean(values)),'project_sample_std_macro_f1':float(np.std(values,ddof=1)),
                'matching_seed_gains':gains,'mean_infiltration_recall_gain':float(np.mean(recall)),'mean_ap_gain':float(np.mean(ap)),
                'freeze_eligible':bool(np.mean(values)>=np.mean(priors)+.0005 and np.mean(values)>=np.mean(original)+.001 and min(gains)>=-.0005 and np.mean(recall)>=-.005 and np.mean(ap)>=-.0005)}
    result.update(plan_sha256=sha256(PLAN),new_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESEARCH/'nf_cic2018_density_veto_validation.json',result);progress(result['status'],**{k:v for k,v in result.items() if k!='status'})
    return result


if __name__=='__main__':
    from flowscope.nf_cic2018_density_veto import run
    run()

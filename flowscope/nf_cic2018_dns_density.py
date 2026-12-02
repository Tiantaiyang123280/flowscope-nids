"""Normal-only request/response frequency specialist with explicit DNS gating."""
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
from .nf_extension import threshold_500,binary_metrics
from .paths import ROOT,RESEARCH
from .io import read_json,write_json,sha256

PLAN=RESEARCH/'nf_cic2018_dns_density_plan.json'
STUDY=BENCHMARK/'dns_density'
CONTEXT=['PROTOCOL','L4_DST_PORT','L7_PROTO','MIN_TTL','MAX_TTL']
VOLUME=['IN_BYTES','OUT_BYTES','IN_PKTS','OUT_PKTS','FLOW_DURATION_MILLISECONDS']
MODES=[('service',1),('source',1),('service',8),('source',8)]
WEIGHTS=[.1,.25,.5,.75]


def pack(values):
    matrix=np.ascontiguousarray(values,dtype='<u8')
    assert matrix.ndim==2 and matrix.shape[1]>0
    return matrix.view(np.dtype((np.void,8*matrix.shape[1]))).reshape(-1)


def lookup(keys,counts,query):
    assert keys.dtype==query.dtype
    positions=np.searchsorted(keys,query)
    inside=positions<len(keys)
    safe=np.minimum(positions,max(len(keys)-1,0))
    if not len(keys):return np.zeros(len(query),dtype=np.int64)
    valid=inside & (keys[safe]==query)
    return np.where(valid,counts[safe],0)


def small_bins(values):
    values=np.asarray(values,dtype=np.float64)
    assert np.isfinite(values).all() and (values>=0).all()
    return np.where(values<=16,np.floor(values),16+np.floor(np.log2(np.maximum(values,1)))).astype('<u8')


def matrices(frame,byte_width,host_codes=None):
    context=frame[CONTEXT].apply(pd.to_numeric,errors='raise').to_numpy(dtype='<f8',copy=True)
    if not np.isfinite(context).all():raise ValueError('上下文特征需要有限数值')
    context[context==0]=0.  # Canonicalize negative zero before exact bit encoding.
    context=context.view('<u8').reshape(len(frame),len(CONTEXT))
    if host_codes is not None:
        host=frame[IPS[0]].astype(str).map(host_codes).fillna(0).to_numpy(dtype='<u8')
        context=np.column_stack([host,context])
    volume=frame[VOLUME].apply(pd.to_numeric,errors='raise').to_numpy(dtype=np.float64)
    if not np.isfinite(volume).all() or (volume<0).any():raise ValueError('流量大小、包数和时长需要非负有限数值')
    content=np.column_stack([np.floor(volume[:,0]/byte_width).astype('<u8'),
                             np.floor(volume[:,1]/byte_width).astype('<u8'),
                             small_bins(volume[:,2]),small_bins(volume[:,3]),small_bins(volume[:,4])])
    return np.ascontiguousarray(context,dtype='<u8'),np.column_stack([context,content]).astype('<u8')


@dataclass
class FrequencyLevel:
    context_keys:object
    context_counts:object
    context_cardinality:object
    joint_keys:object
    joint_counts:object
    context_width:int

    @classmethod
    def fit(cls,context,joint):
        ck,cc=np.unique(pack(context),return_counts=True)
        jk,jc=np.unique(pack(joint),return_counts=True)
        prefix=jk.view('<u8').reshape(-1,joint.shape[1])[:,:context.shape[1]]
        owner=np.searchsorted(ck,pack(prefix))
        assert (owner<len(ck)).all()
        np.testing.assert_array_equal(ck[owner],pack(prefix))
        cardinal=np.bincount(owner,minlength=len(ck)).astype(np.int64)
        assert int(cc.sum())==int(jc.sum())==len(context)
        return cls(ck,cc.astype(np.int64),cardinal,jk,jc.astype(np.int64),context.shape[1])

    def score(self,context,joint):
        query=pack(context)
        n=lookup(self.context_keys,self.context_counts,query)
        cardinal=lookup(self.context_keys,self.context_cardinality,query)
        count=lookup(self.joint_keys,self.joint_counts,pack(joint))
        z=n+cardinal+1
        score=np.ones(len(n),dtype=np.float64)
        known=z>1
        score[known]=-np.log((count[known]+1)/z[known])/np.log(z[known])
        assert np.isfinite(score).all()
        return score.astype(np.float32),n


@dataclass
class NormalResponseDensity:
    service:object
    specific:object
    host_codes:dict
    byte_width:int
    identity:str
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=False

    def anomaly_score(self,frame):
        c,j=matrices(frame,self.byte_width)
        base,_=self.service.score(c,j)
        if self.identity=='source':
            c,j=matrices(frame,self.byte_width,self.host_codes)
            specific,n=self.specific.score(c,j)
            base=np.where(n>=32,specific,base).astype(np.float32)
        return base


def component(path):
    path=Path(path).resolve();assert path.is_relative_to(ROOT.resolve())
    return {'path':path.relative_to(ROOT).as_posix(),'sha256':sha256(path)}


def load_component(reference):
    path=(ROOT/reference['path']).resolve()
    if not path.is_relative_to(ROOT.resolve()) or sha256(path)!=reference['sha256']:
        raise ValueError('复合模型组件路径或校验值不一致')
    return joblib.load(path)


def dns_mask(frame):
    return pd.to_numeric(frame.PROTOCOL,errors='raise').eq(17).to_numpy() & pd.to_numeric(frame.L4_DST_PORT,errors='raise').eq(53).to_numpy()


def blend(base,auxiliary,gate,scale,weight):
    auxiliary=np.asarray(auxiliary,dtype=np.float32).copy()
    if scale=='dns_percentile' and gate.any():auxiliary[gate]=empirical_percentile(auxiliary[gate])
    w=weight*gate.astype(np.float32)
    return np.asarray((1-w)*base+w*auxiliary,dtype=np.float32)


@dataclass
class DNSDensityFusion:
    base_reference:dict
    density_reference:dict
    scale:str
    weight:float
    numeric_features:list
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        base=load_component(self.base_reference).anomaly_score(frame)
        auxiliary=load_component(self.density_reference).anomaly_score(frame)
        return blend(base,auxiliary,dns_mask(frame),self.scale,self.weight)


def progress(phase,**values):
    write_json(RESEARCH/'nf_cic2018_dns_density_progress.json',{'status':phase,'new_test_evaluations':0,**values})
    print(phase,values,flush=True)


def train(seed,modes):
    needed=[];found={}
    for identity,width in modes:
        path=STUDY/f'aux-{identity}-b{width}-{seed}'/'training.json'
        old=read_json(path)
        if old:
            assert old['plan_sha256']==sha256(PLAN) and old['model_sha256']==sha256(old['model_path'])
            found[(identity,width)]=old
        else:needed.append((identity,width))
    if not needed:return found
    split_path=PROCESSED/f'split-{seed}.npz';split=np.load(split_path);ids=split['train_benign']
    assert not np.intersect1d(ids,np.r_[split['validation'],split['test']]).size
    progress('reading_all_normal_response_features',seed=seed,normal_rows=len(ids))
    normal=read_rows(ids,['Label']+IPS+CONTEXT+VOLUME)
    assert normal.Label.eq(0).all()
    hosts={host:i+1 for i,host in enumerate(sorted(normal[IPS[0]].astype(str).unique()))}
    for width in sorted({w for _,w in needed}):
        progress('counting_normal_response_patterns',seed=seed,byte_width=width,normal_rows=len(ids))
        started=time.perf_counter()
        c,j=matrices(normal,width);service=FrequencyLevel.fit(c,j)
        for identity,w in needed:
            if w!=width:continue
            specific=None
            if identity=='source':
                c,j=matrices(normal,width,hosts);specific=FrequencyLevel.fit(c,j)
            model=NormalResponseDensity(service,specific,hosts if identity=='source' else {},width,identity)
            model.metadata={'protocol':NAME,'seed':seed,'identity':identity,'byte_width':width,'normal_rows':len(ids),
                            'plan_sha256':sha256(PLAN),'training_role':'train_benign','backoff_min_context_count':32,
                            'split_sha256':sha256(split_path),'score_semantics':'Smoothed Normal conditional-surprisal score; not attack probability.'}
            folder=STUDY/f'aux-{identity}-b{width}-{seed}';folder.mkdir(parents=True,exist_ok=True)
            weights=folder/'density.joblib';joblib.dump(model,weights,compress=3)
            record={'seed':seed,'identity':identity,'byte_width':width,'normal_rows':len(ids),'context_keys':len(service.context_keys),
                    'joint_keys':len(service.joint_keys),'specific_context_keys':len(specific.context_keys) if specific else 0,
                    'specific_joint_keys':len(specific.joint_keys) if specific else 0,'model_path':str(weights),'model_sha256':sha256(weights),
                    'split_sha256':sha256(split_path),'plan_sha256':sha256(PLAN),'cumulative_width_count_seconds':time.perf_counter()-started,
                    'new_test_evaluations':0,'finished_at':datetime.now(timezone.utc).isoformat()}
            write_json(folder/'training.json',record);found[(identity,width)]=record
    return found


def evaluate(seed,modes,recipes):
    trained=train(seed,modes)
    names=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    frame=read_rows(np.load(PROCESSED/f'split-{seed}.npz')['validation'],['Label','Attack']+IPS+names)
    base_record=read_json(BENCHMARK/'copula_fusion'/f'expanded-percentile-w0.2-{seed}'/'run.json')
    assert sha256(base_record['model_path'])==base_record['model_sha256'] and sha256(base_record['prediction_path'])==base_record['prediction_sha256']
    base_pred=pd.read_parquet(base_record['prediction_path']);np.testing.assert_array_equal(base_pred.source_row,frame.source_row)
    gate=dns_mask(frame);rows=[]
    for identity,width in modes:
        source=trained[(identity,width)]
        auxiliary=joblib.load(source['model_path']);scores=auxiliary.anomaly_score(frame)
        for scale,weight in recipes:
            folder=STUDY/f'{identity}-b{width}-{scale}-w{weight}-{seed}';folder.mkdir(parents=True,exist_ok=True)
            old=read_json(folder/'run.json')
            if old:
                assert old['plan_sha256']==sha256(PLAN) and old['model_sha256']==sha256(old['model_path']) and old['prediction_sha256']==sha256(old['prediction_path'])
                rows.append(old);continue
            standalone=scale=='standalone'
            expected=scores if standalone else blend(base_pred.anomaly_score.to_numpy(),scores,gate,scale,weight)
            model=joblib.load(source['model_path']) if standalone else DNSDensityFusion(component(base_record['model_path']),component(source['model_path']),scale,weight,names)
            model.threshold,_=threshold_500(frame.Label,expected)
            model.metadata={**model.metadata,'protocol':NAME,'seed':seed,'identity':identity,'byte_width':width,'plan_sha256':sha256(PLAN),'scale':scale,'weight':weight}
            weights=folder/'model.joblib';joblib.dump(model,weights,compress=3)
            # All four standalones and the selected four fusions receive full cold
            # replays. Other fusion indices pin both already verified components.
            if standalone:
                np.testing.assert_array_equal(joblib.load(weights).anomaly_score(frame),expected)
            pred=(expected>model.threshold).astype(np.int8)
            prediction=pd.DataFrame({'source_row':frame.source_row,'truth':frame.Label,'attack':frame.Attack.astype(str),'anomaly_score':expected,'prediction':pred})
            output=folder/'validation_predictions.parquet';prediction.to_parquet(output,index=False)
            mask=prediction.attack.eq('Infilteration');assert int(mask.sum())==3763
            components={} if standalone else {'base':component(base_record['model_path']),'density':component(source['model_path'])}
            write_json(folder/'components.json',{'required_fields':IPS+names,'classes':['Benign','Attack'],'components':components,'plan_sha256':sha256(PLAN)})
            record={'id':f'dns_density-{identity}-b{width}-{scale}-w{weight}-{seed}','benchmark':NAME,'model':'normal_response_density' if standalone else 'dns_gated_density_fusion',
                    'seed':seed,'identity':identity,'byte_width':width,'density_scale':scale,'density_weight':weight,'evaluation':'validation','status':'complete',
                    'metrics':binary_metrics(frame.Label,expected,model.threshold),'threshold':model.threshold,'evaluation_rows':len(frame),
                    'infiltration_detection_fraction':float(prediction.loc[mask,'prediction'].mean()),
                    'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(output),'prediction_sha256':sha256(output),
                    'training_source':source,'components':components,'component_manifest_sha256':sha256(folder/'components.json'),
                    'plan_sha256':sha256(PLAN),'new_test_evaluations':0,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
            write_json(folder/'run.json',record);rows.append(record)
            print(record['id'],record['metrics']['macro_f1'],record['infiltration_detection_fraction'],flush=True)
    return rows


def replay_selected(records):
    names=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    for r in records:
        frame=read_rows(np.load(PROCESSED/f"split-{r['seed']}.npz")['validation'],IPS+names)
        progress('cold_replaying_selected_dns_fusion',seed=r['seed'],id=r['id'])
        scores=joblib.load(r['model_path']).anomaly_score(frame)
        np.testing.assert_array_equal(scores,pd.read_parquet(r['prediction_path']).anomaly_score)


def run():
    pa.set_cpu_count(4)
    assert read_json(RESEARCH/'nf_cic2018_copula_models_validation.json')['passed']
    plan={'benchmark':NAME,'study':'post-first-test-normal-request-response-density-v1','screening_seed':42,'modes':[list(m) for m in MODES],
          'context_fields':CONTEXT,'content_fields':VOLUME,'byte_bin_widths':[1,8],'small_count_bins':'Exact floor values0..16; larger counts become16+floor(log2(value)).',
          'keys':'Collision-free fixed-width little-endian uint64 row bytes. Context float64 bits preserve fractional L7protocol codes and canonicalize signedzero. Source contexts use Normal-train-only host dictionaries.',
          'training':'All per-seed train_benign rows only. Conditional smoothed joint frequency; source-conditioned score backs off to service when fewerthan32Normal context examples exist.',
          'score':'-log((joint_count+1)/(context_count+distinct_context_joint_keys+1))/log(context_count+distinct_context_joint_keys+1); unseen contexts score1.',
          'base':'Independently verified expanded-percentile-w0.2 graph/copula fusion for the same seed; source hashes fixed below.',
          'fusion':'Only UDP/destinationport53 rows mix (1-w)*base+w*density; all other rows keep base. Raw density or upper empiricalCDF within the complete unlabeled DNS subset.',
          'weights':WEIGHTS,'screening_recipes':36,'maximum_validation_recipes':39,'maximum_density_models':7,
          'threshold':'Same500float32 min/max validation grid; strictgreater and firstmaximum binaryMacro-F1.',
          'selection':'Among32fusions passing seed42Macro-F1>=base+.00025 and Infilterationrecall>=base+.03, highestMacro-F1 thenAP; stop after36ifnone. Freeze mode/scale/weight before2025/2026/24.',
          'confirmation_seeds':[2025,2026,24],'main_freeze_gate':'Mean>=base3seedmean+.0005 and originalfusionmean+.001; all matchingseed gains over base>=-.0005; meanInfilterationrecall gain over base>=.05. Noautomatic test evaluation.',
          'prior_test_rounds':1,'prior_test_metric_records':14,'resource_budget':'CPU4threads,22GiB process tree,2hours; no new tree or boosting fits.',
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'copula_verification_sha256':sha256(RESEARCH/'nf_cic2018_copula_models_validation.json'),
          'source_models':{str(seed):component(read_json(BENCHMARK/'copula_fusion'/f'expanded-percentile-w0.2-{seed}'/'run.json')['model_path']) for seed in [42,2025,2026,24]},
          'source_sha256':sha256(Path(__file__)),'dependencies_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ['nf_cic2018_copula_fusion.py','nf_cic2018_rank_calibration.py','nf_extension.py']},
          'declared_at':datetime.now(timezone.utc).isoformat(),'new_test_evaluations':0,'sota_claim_allowed':False}
    if PLAN.exists():
        old=read_json(PLAN);assert all(old.get(k)==v for k,v in plan.items() if k!='declared_at')
    else:write_json(PLAN,plan)
    recipes=[('standalone',1.)]+[(s,w) for s in ['raw','dns_percentile'] for w in WEIGHTS]
    rows=evaluate(42,MODES,recipes)
    base=read_json(BENCHMARK/'copula_fusion/expanded-percentile-w0.2-42/run.json')
    passing=[r for r in rows if r['density_scale']!='standalone' and r['metrics']['macro_f1']>=base['metrics']['macro_f1']+.00025 and r['infiltration_detection_fraction']>=base['infiltration_detection_fraction']+.03]
    if not passing:
        result={'status':'screen_rejected','validation_recipes':36,'run_ids':[r['id'] for r in rows],'freeze_eligible':False,'reason':'NoDNSfusion passed the frozen seed42Macro-F1 and infiltration gates.'}
    else:
        chosen=max(passing,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']))
        selected={k:chosen[k] for k in ['id','identity','byte_width','density_scale','density_weight']}
        write_json(STUDY/'selection.json',{**selected,'plan_sha256':sha256(PLAN)})
        for seed in [2025,2026,24]:rows.extend(evaluate(seed,[(chosen['identity'],chosen['byte_width'])],[(chosen['density_scale'],chosen['density_weight'])]))
        selected_rows=[r for r in rows if all(r[k]==selected[k] for k in ['identity','byte_width','density_scale','density_weight'])]
        replay_selected(selected_rows)
        project=[r for r in selected_rows if r['seed'] in [42,2025,2026]];assert len(project)==3 and len(rows)==39
        values=[];base_values=[];gains=[];recall_gains=[];original=[]
        for r in project:
            prior=read_json(BENCHMARK/'copula_fusion'/f"expanded-percentile-w0.2-{r['seed']}"/'run.json')
            values.append(r['metrics']['macro_f1']);base_values.append(prior['metrics']['macro_f1']);gains.append(values[-1]-base_values[-1])
            recall_gains.append(r['infiltration_detection_fraction']-prior['infiltration_detection_fraction'])
            original.append(read_json(BENCHMARK/'graph_fusion'/f"w0.2-{r['seed']}"/'run.json')['metrics']['macro_f1'])
        result={'status':'complete','selected_recipe':selected,'validation_recipes':39,'run_ids':[r['id'] for r in rows],
                'project_mean_macro_f1':float(np.mean(values)),'project_sample_std_macro_f1':float(np.std(values,ddof=1)),
                'matching_seed_gains':gains,'mean_infiltration_recall_gain':float(np.mean(recall_gains)),
                'freeze_eligible':bool(np.mean(values)>=np.mean(base_values)+.0005 and np.mean(values)>=np.mean(original)+.001 and min(gains)>=-.0005 and np.mean(recall_gains)>=.05)}
    result.update(plan_sha256=sha256(PLAN),new_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESEARCH/'nf_cic2018_dns_density_validation.json',result);progress(result['status'],**{k:v for k,v in result.items() if k!='status'})
    return result


if __name__=='__main__':
    from flowscope.nf_cic2018_dns_density import run
    run()

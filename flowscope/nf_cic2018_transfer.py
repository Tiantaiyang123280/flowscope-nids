"""Fixed-method CIC2018 transfer validation, with no test performance calls."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import time
import joblib,numpy as np,pandas as pd,pyarrow.dataset as ds,pyarrow.parquet as pq,psutil
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_cic2018_prepare import PROCESSED,BENCHMARK,NAME,IPS
from .nf_service_density import fit_service,feature_keys
from .nf_extension import NFSupportBundle,threshold_500,binary_metrics,numeric_frame
from .nf_copula import CopulaBundle
from .paths import RESEARCH
from .io import read_json,write_json,sha256


@dataclass
class MarginalServiceBundle:
    feature_counts:dict
    feature_names:list
    normal_rows:int
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=False

    def anomaly_score(self,frame):
        frequency=feature_keys(frame,self.feature_names).map(self.feature_counts).fillna(0).to_numpy(dtype=float)
        z=self.normal_rows+len(self.feature_counts)+1
        return np.asarray(-np.log((frequency+1)/z)/np.log(z),dtype=np.float32)


def streamed_numeric_scores(bundle,indices,total):
    lookup=np.full(total,-1,dtype=np.int32);lookup[indices]=np.arange(len(indices),dtype=np.int32)
    score=np.full(len(indices),np.nan,dtype=np.float32)
    source=pq.ParquetFile(PROCESSED/'raw_rows.parquet')
    for batch in source.iter_batches(batch_size=200000,columns=['source_row']+bundle.numeric_features):
        chunk=batch.to_pandas();positions=lookup[chunk.source_row.to_numpy()];mask=positions>=0
        if mask.any():score[positions[mask]]=bundle.anomaly_score(chunk.loc[mask])
    if not np.isfinite(score).all():raise ValueError('Missing streamed validation predictions')
    return score


def verification_sample(model,validation):
    sample=validation.iloc[:64]
    features=getattr(model,'numeric_features',[])
    if features and not set(features).issubset(sample.columns):
        rows=sample.source_row.to_numpy()
        raw=ds.dataset(PROCESSED/'raw_rows.parquet',format='parquet').to_table(columns=['source_row']+features,filter=ds.field('source_row').isin(rows)).to_pandas()
        sample=raw.set_index('source_row').loc[rows]
    return sample


def record_model(id,seed,family,role,model,validation,score,plan_file,started,fit_seconds,extra=None):
    model.threshold,_=threshold_500(validation.Label,score);metrics=binary_metrics(validation.Label,score,model.threshold)
    model.metadata={'protocol':NAME,'seed':seed,'family':family,'role':role,'plan_sha256':sha256(plan_file),
                    'training_scope':'Benign training rows only; no real attack training labels/examples used',
                    'limitations':'Stable identities retained by primary and pair support, excluded by numeric/marginal baselines; fixed transfer recipe, no CIC validation model selection.'}
    dest=BENCHMARK/'runs'/id;dest.mkdir(parents=True,exist_ok=True);weights=dest/'model.joblib';joblib.dump(model,weights,compress=3)
    reload=joblib.load(weights).anomaly_score(verification_sample(model,validation));np.testing.assert_allclose(reload,score[:64],rtol=2e-5,atol=1e-7)
    prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':validation.source_row.to_numpy(),'truth':validation.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
    record={'id':id,'status':'complete','benchmark':NAME,'seed':seed,'model':family,'role':role,'evaluation':'validation','evaluation_rows':len(validation),
            'metrics':metrics,'threshold':model.threshold,'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),
            'plan_sha256':sha256(plan_file),'train_seconds':fit_seconds,'elapsed_seconds':time.perf_counter()-started,
            'elapsed_seconds_scope':'From shared per-seed preparation for statistical methods; numeric method has its own fit/scoring start. Not an isolated forward latency.',
            'peak_memory_mb':psutil.Process().memory_info().peak_wset/1024**2,'peak_memory_scope':'Windows process lifetime peak including shared source/earlier models',
            'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat(),**(extra or {})}
    write_json(dest/'run.json',record);print(id,metrics['macro_f1'],metrics['pr_auc_average_precision'],flush=True);return record


def validate():
    manifest=read_json(PROCESSED/'manifest.json')
    if not manifest:raise ValueError('Prepare the independent CIC2018 data first')
    features=['PROTOCOL','L4_DST_PORT','MIN_TTL','MAX_TTL'];numeric=manifest['edge_numeric_features']
    plan={'benchmark':NAME,'seeds':[42,2025,2026],'primary':'normal_service_density','primary_features':features,'primary_joint_surprisal_weight':.05,
          'baselines':['pair_novelty','service_density_without_ip','numeric_copula_extra_trees'],
          'normal_sample_size_numeric_copula':50000,
          'numeric_copula_params':{'n_estimators':256,'max_depth':20,'min_samples_leaf':10,'max_features':.7,'n_jobs':4},
          'numeric_auxiliary_task':'Normal sampled flows target0; independent column permutations of the same normal sample target1. No actual attack training examples.',
          'primary_selection':'Fixed before any CIC2018 model result by transfer plan; do not replace primary with better validation/test baselines',
          'validation_label_use':'Only published500float32 threshold calibration per model; no new feature/weight/estimator tuning',
          'test_rule':'This command never invokes any model on test indices. Freeze model packages/thresholds/code before a separate test command.',
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'upstream_transfer_plan_sha256':sha256(RESEARCH/'nf_cic2018_transfer_plan.json'),
          'source_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_transfer.py','nf_cic2018_prepare.py','nf_service_density.py','nf_density.py','nf_copula.py','nf_extension.py']},
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    recovery_file=RESEARCH/'nf_cic2018_engineering_recovery_receipt.json';recovery=read_json(recovery_file)
    plan['engineering_revision']='v2: complete numeric reload fields from original source row positions; fitting and scientific recipe unchanged'
    plan['engineering_recovery_receipt_sha256']=sha256(recovery_file)
    plan['compatible_original_plan_sha256']=recovery['original_plan_sha256']
    file=RESEARCH/'nf_cic2018_validation_v2_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('CIC fixed transfer validation plan changed')
    # This projection keeps the full source on disk and loads only inputs needed by the statistical model.
    frame=pq.read_table(PROCESSED/'raw_rows.parquet',columns=['source_row','Label']+IPS+features).to_pandas(strings_to_categorical=True)
    rows=[];compatible_plans={sha256(file),plan['compatible_original_plan_sha256']}
    for seed in plan['seeds']:
        ix=np.load(PROCESSED/f'split-{seed}.npz');validation=frame.iloc[ix['validation']];started=time.perf_counter()
        statistical_ids=[f'{family}-{seed}' for family in ['normal_service_density','pair_novelty','service_density_without_ip']]
        existing=[read_json(BENCHMARK/'runs'/id/'run.json') for id in statistical_ids]
        if all(r and r.get('status')=='complete' and r.get('plan_sha256') in compatible_plans for r in existing):
            for r in existing:
                if sha256(Path(r['model_path']))!=r['model_sha256'] or sha256(Path(r['prediction_path']))!=r['prediction_sha256']:raise ValueError('Compatible original artifact changed')
            rows.extend(existing)
        else:
            write_json(RESEARCH/'nf_cic2018_transfer_progress.json',{'status':'fitting_normal_statistics','seed':seed,'completed':len(rows),'total':12,'test_performance_evaluated':False})
            fit=frame.iloc[ix['train_benign']];primary=fit_service(fit,features);fit_seconds=time.perf_counter()-started
            models=[('normal_service_density','primary',primary),
                    ('pair_novelty','baseline',NFSupportBundle('pair_novelty',[],None,set(),primary.pair_counts,len(fit))),
                    ('service_density_without_ip','baseline',MarginalServiceBundle(primary.feature_counts,features,len(fit)))]
            for family,role,model in models:
                score=model.anomaly_score(validation)
                rows.append(record_model(f'{family}-{seed}',seed,family,role,model,validation,score,file,started,fit_seconds,{'normal_training_rows':len(fit)}))
            del fit,models,primary
        id=f'numeric_copula_extra_trees-{seed}';existing=read_json(BENCHMARK/'runs'/id/'run.json')
        if existing and existing.get('status')=='complete' and existing['plan_sha256']==sha256(file):rows.append(existing);continue
        recovered=recovery.get('recoverable_fitted_weights',{}).get(id)
        if recovered:
            started=time.perf_counter();weights=BENCHMARK/'runs'/id/'model.joblib'
            if sha256(weights)!=recovered['sha256']:raise ValueError('Recovery weights changed')
            model=joblib.load(weights);estimator_hash=joblib.hash(model.estimator);scaler_hash=joblib.hash(model.scaler)
            score=streamed_numeric_scores(model,ix['validation'],manifest['rows'])
            rows.append(record_model(id,seed,'numeric_copula_extra_trees','baseline',model,validation,score,file,started,None,
                                     {'normal_training_sample_rows':50000,'normal_training_total_available':len(ix['train_benign']),
                                      'recovered_existing_fit':True,'original_fitted_model_sha256':recovered['sha256'],'recovery_receipt_sha256':sha256(recovery_file),
                                      'missing_fit_time_reason':recovered['reason_missing']}))
            restored=joblib.load(weights)
            assert joblib.hash(restored.estimator)==estimator_hash and joblib.hash(restored.scaler)==scaler_hash
            continue
        write_json(RESEARCH/'nf_cic2018_transfer_progress.json',{'status':'fitting_numeric_challenger','seed':seed,'completed':len(rows),'total':12,'test_performance_evaluated':False})
        started=time.perf_counter();rng=np.random.default_rng(seed);chosen=rng.choice(ix['train_benign'],size=50000,replace=False)
        sample=ds.dataset(PROCESSED/'raw_rows.parquet',format='parquet').to_table(columns=['source_row']+numeric,filter=ds.field('source_row').isin(chosen)).to_pandas()
        sample=sample.set_index('source_row').loc[chosen]
        scaler=MinMaxScaler().fit(numeric_frame(sample,numeric));normal=scaler.transform(numeric_frame(sample,numeric)).astype(np.float32)
        synthetic=np.column_stack([rng.permutation(normal[:,j]) for j in range(len(numeric))]);x=np.r_[normal,synthetic];y=np.r_[np.zeros(len(normal),dtype=int),np.ones(len(normal),dtype=int)]
        estimator=ExtraTreesClassifier(**plan['numeric_copula_params'],random_state=seed)
        with threadpool_limits(limits=4):estimator.fit(x,y)
        fit_seconds=time.perf_counter()-started;model=CopulaBundle(estimator,numeric,scaler)
        # Only validation indices are scored; full source scan does not call models on other records.
        score=streamed_numeric_scores(model,ix['validation'],manifest['rows'])
        rows.append(record_model(id,seed,'numeric_copula_extra_trees','baseline',model,validation,score,file,started,fit_seconds,{'normal_training_sample_rows':50000,'normal_training_total_available':len(ix['train_benign'])}))
        del sample,normal,synthetic,x,y,estimator,model
    primary=[r for r in rows if r['role']=='primary'];values=[r['metrics']['macro_f1'] for r in primary]
    result={'benchmark':NAME,'status':'complete','phase':'validation_fixed_transfer','primary_family':plan['primary'],'seeds':plan['seeds'],
            'primary_macro_f1_mean':float(np.mean(values)),'primary_macro_f1_std':float(np.std(values,ddof=1)),'runs':rows,
            'test_performance_evaluated':False,'sota_claim_allowed':False,'validation_plan_sha256':sha256(file),'finished_at':datetime.now(timezone.utc).isoformat()}
    write_json(RESEARCH/'nf_cic2018_transfer_validation.json',result);write_json(RESEARCH/'nf_cic2018_transfer_progress.json',{k:v for k,v in result.items() if k!='runs'});return result


if __name__=='__main__':
    from flowscope.nf_cic2018_transfer import validate
    result=validate();print({k:v for k,v in result.items() if k!='runs'})

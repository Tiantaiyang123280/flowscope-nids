"""Clean full-CIC fixed-method reproduction; never depends on recovery-only weights."""
from pathlib import Path
from datetime import datetime,timezone
import time
import numpy as np,pandas as pd,joblib,pyarrow.parquet as pq,pyarrow.dataset as ds
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_cic2018_prepare import NAME,PROCESSED,BENCHMARK,IPS
from .nf_cic2018_transfer import MarginalServiceBundle,record_model,streamed_numeric_scores
from .nf_service_density import fit_service
from .nf_extension import NFSupportBundle,numeric_frame
from .nf_copula import CopulaBundle
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def reproduce():
    parameters={'n_estimators':256,'max_depth':20,'min_samples_leaf':10,'max_features':.7,'n_jobs':4};features=['PROTOCOL','L4_DST_PORT','MIN_TTL','MAX_TTL']
    compatible={sha256(p) for p in [RESEARCH/'nf_cic2018_validation_plan.json',RESEARCH/'nf_cic2018_validation_v2_plan.json'] if p.exists()}
    plan={'benchmark':NAME,'engineering_version':3,'purpose':'Fresh fitting without one-off recovery dependencies; v1/v2 records remain immutable and are reused only after original SHA verification.',
          'seeds':[42,2025,2026],'features':features,'normal_sample_size':50000,'estimator_params':parameters,'normal_only_training':True,
          'methods':['normal_service_density','pair_novelty','service_density_without_ip','numeric_copula_extra_trees'],
          'primary':'normal_service_density','selection':'Fixed original transfer recipe; only500float32 validation threshold calibration; never test scoring',
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'transfer_plan_sha256':sha256(RESEARCH/'nf_cic2018_transfer_plan.json'),
          'source_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_reproduce.py','nf_cic2018_transfer.py','nf_cic2018_prepare.py','nf_extension.py','nf_service_density.py','nf_density.py','nf_copula.py']},
          'compatible_original_plan_sha256':sorted(compatible),'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False}
    file=RESEARCH/'nf_cic2018_reproduction_v3_plan.json'
    if not file.exists():write_json(file,plan)
    elif any(read_json(file).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('CIC reproduction v3 plan changed')
    compatible.add(sha256(file));manifest=read_json(PROCESSED/'manifest.json');numeric=manifest['edge_numeric_features'];frame=None;rows=[]
    for seed in plan['seeds']:
        ids=[f'{family}-{seed}' for family in plan['methods']];existing=[read_json(BENCHMARK/'runs'/id/'run.json') for id in ids]
        for r in existing:
            if r and r.get('status')=='complete':
                assert r['plan_sha256'] in compatible
                for key,h in [('model_path','model_sha256'),('prediction_path','prediction_sha256')]:assert sha256(Path(r[key]))==r[h]
        if all(r and r.get('status')=='complete' for r in existing):rows.extend(existing);print('Verified existing fixed records',seed,flush=True);continue
        if frame is None:frame=pq.read_table(PROCESSED/'raw_rows.parquet',columns=['source_row','Label']+IPS+features).to_pandas(strings_to_categorical=True)
        ix=np.load(PROCESSED/f'split-{seed}.npz');val=frame.iloc[ix['validation']];started=time.perf_counter()
        if not all(r and r.get('status')=='complete' for r in existing[:3]):
            fit=frame.iloc[ix['train_benign']];primary=fit_service(fit,features);seconds=time.perf_counter()-started
            models=[('normal_service_density','primary',primary),('pair_novelty','baseline',NFSupportBundle('pair_novelty',[],None,set(),primary.pair_counts,len(fit))),('service_density_without_ip','baseline',MarginalServiceBundle(primary.feature_counts,features,len(fit)))]
            for position,(family,role,model) in enumerate(models):
                if existing[position] and existing[position].get('status')=='complete':rows.append(existing[position]);continue
                rows.append(record_model(f'{family}-{seed}',seed,family,role,model,val,model.anomaly_score(val),file,started,seconds,{'normal_training_rows':len(fit),'clean_reproduction_version':3}))
            del fit,primary,models
        else:rows.extend(existing[:3])
        if existing[3] and existing[3].get('status')=='complete':rows.append(existing[3]);continue
        started=time.perf_counter();rng=np.random.default_rng(seed);selected=rng.choice(ix['train_benign'],size=50000,replace=False)
        sample=ds.dataset(PROCESSED/'raw_rows.parquet',format='parquet').to_table(columns=['source_row']+numeric,filter=ds.field('source_row').isin(selected)).to_pandas().set_index('source_row').loc[selected]
        scaler=MinMaxScaler().fit(numeric_frame(sample,numeric));normal=scaler.transform(numeric_frame(sample,numeric)).astype(np.float32)
        synthetic=np.column_stack([rng.permutation(normal[:,j]) for j in range(len(numeric))]);estimator=ExtraTreesClassifier(**parameters,random_state=seed)
        with threadpool_limits(limits=4):estimator.fit(np.r_[normal,synthetic],np.r_[np.zeros(len(normal),dtype=int),np.ones(len(normal),dtype=int)])
        fit_seconds=time.perf_counter()-started;model=CopulaBundle(estimator,numeric,scaler);score=streamed_numeric_scores(model,ix['validation'],manifest['rows'])
        rows.append(record_model(ids[3],seed,'numeric_copula_extra_trees','baseline',model,val,score,file,started,fit_seconds,{'normal_training_sample_rows':50000,'clean_reproduction_version':3}))
    write_json(RESEARCH/'nf_cic2018_reproduction_v3_validation.json',{'status':'complete','verified_or_fitted_runs':len(rows),'run_ids':[r['id'] for r in rows],'fresh_source_does_not_require_recovery_weights':True,'plan_sha256':sha256(file),'test_performance_evaluated':False});return rows


if __name__=='__main__':
    from flowscope.nf_cic2018_reproduce import reproduce
    reproduce()

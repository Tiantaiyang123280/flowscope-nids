"""Supplemental normal-only inductive graph study; never evaluates CIC test rows."""
from pathlib import Path
from dataclasses import dataclass,field
from datetime import datetime,timezone
import time,gc
import joblib,numpy as np,pandas as pd,pyarrow.parquet as pq,psutil
from scipy.sparse import csr_matrix
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_cic2018_prepare import NAME,PROCESSED,BENCHMARK,IPS
from .nf_extension import numeric_frame,threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def endpoint_codes(frame):
    n=len(frame);nodes,codes=np.unique(np.concatenate([frame[c].astype(str).to_numpy() for c in IPS]),return_inverse=True)
    return codes[:n].astype(np.int32),codes[n:].astype(np.int32),len(nodes)


def add_context(sums,src,dst,x):
    """Sparse reductions avoid a dense edges-by-nodes matrix."""
    n=len(x);positions=np.arange(n)
    sums[:,:x.shape[1]]+=csr_matrix((np.ones(n),(src,positions)),shape=(len(sums),n))@x
    sums[:,x.shape[1]:]+=csr_matrix((np.ones(n),(dst,positions)),shape=(len(sums),n))@x


def edge_representation(profiles,src,dst,x,kind):
    d=x.shape[1]
    if kind=='incoming':return np.column_stack([profiles[src,d:],profiles[dst,d:]]).astype(np.float32)
    graph=np.column_stack([profiles[src],profiles[dst]]).astype(np.float32)
    return np.column_stack([graph,x]) if kind=='bidirectional_flow' else graph


@dataclass
class InductiveGraphBundle:
    estimator:object
    numeric_features:list
    scaler:object
    representation:str
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        src,dst,nodes=endpoint_codes(frame);x=np.clip(self.scaler.transform(numeric_frame(frame,self.numeric_features)),-10,10).astype(np.float32)
        sums=np.zeros((nodes,2*x.shape[1]),dtype=np.float64);add_context(sums,src,dst,x)
        counts=np.column_stack([np.bincount(src,minlength=nodes),np.bincount(dst,minlength=nodes)])
        for part in range(2):sums[:,part*x.shape[1]:(part+1)*x.shape[1]]/=np.maximum(counts[:,part],1)[:,None]
        result=np.empty(len(frame),dtype=np.float32)
        with threadpool_limits(limits=4):
            for start in range(0,len(frame),50000):
                sl=slice(start,start+50000);features=edge_representation(sums,src[sl],dst[sl],x[sl],self.representation)
                result[sl]=self.estimator.predict_proba(features)[:,1]
        return result


def develop():
    started=time.perf_counter();manifest=read_json(PROCESSED/'manifest.json');numeric=manifest['edge_numeric_features'];seed=42
    plan={'benchmark':NAME,'phase':'supplemental_validation_development','seed':seed,
          'original_fixed_transfer_primary_unchanged':True,'representations':['incoming','bidirectional','bidirectional_flow'],
          'training':'50000 normal training edge examples plus50000 synthetic examples. Synthetic examples independently permute source profiles, destination profiles, and optional raw attributes among the same normal sample. Real attack examples never enter fitting.',
          'graph_context':'Per partition separately, means of benign-training incoming/outgoing49 normalized edge attributes for training; all unlabeled validation edges for validation. No persistent node/IP lookup stored in model.',
          'scaler':'MinMax partial_fit over all benign training edges only; eval clip[-10,10]',
          'estimator':{'n_estimators':256,'max_depth':20,'min_samples_leaf':10,'max_features':.7,'n_jobs':4,'random_state':seed},
          'threshold':'500float32 evenly spaced validation score thresholds, strict greater, first maximum binary Macro-F1',
          'selection':'Validation Macro-F1 then AP among three finite recipes; supplemental challenger cannot retroactively replace fixed transfer primary. Further confirmation requires a separate declared plan.',
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'source_sha256':sha256(Path(__file__)),
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    plan_file=RESEARCH/'nf_cic2018_graph_challenge_plan.json'
    if not plan_file.exists():write_json(plan_file,plan)
    elif any(read_json(plan_file).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Graph study changed after declaration')
    completed=[]
    for kind in plan['representations']:
        old=read_json(BENCHMARK/'graph_challenge'/f'{kind}-{seed}'/'run.json')
        if old and old.get('status')=='complete' and old['plan_sha256']==sha256(plan_file):
            assert sha256(Path(old['model_path']))==old['model_sha256'] and sha256(Path(old['prediction_path']))==old['prediction_sha256'];completed.append(old)
    if len(completed)==3:return completed
    def progress(status,**kw):write_json(RESEARCH/'nf_cic2018_graph_challenge_progress.json',{'status':status,'elapsed_seconds':time.perf_counter()-started,'test_performance_evaluated':False,**kw});print(status,kw,flush=True)
    ix=np.load(PROCESSED/f'split-{seed}.npz');train=ix['train_benign'];val=ix['validation'];total=manifest['rows']
    membership=np.zeros(total,dtype=np.int8);membership[train]=1;membership[val]=2
    progress('fitting_training_scaler');scaler=MinMaxScaler();source=pq.ParquetFile(PROCESSED/'raw_rows.parquet')
    for batch in source.iter_batches(batch_size=200000,columns=['source_row']+numeric):
        chunk=batch.to_pandas();mask=membership[chunk.source_row.to_numpy()]==1
        if mask.any():scaler.partial_fit(numeric_frame(chunk.loc[mask],numeric))
    progress('building_partition_topology')
    metadata=pq.read_table(PROCESSED/'raw_rows.parquet',columns=['source_row','Label']+IPS).to_pandas(strings_to_categorical=True)
    validation=metadata.iloc[val][['source_row','Label']].copy();rng=np.random.default_rng(seed)
    chosen=rng.choice(len(train),size=50000,replace=False);train_sample_rows=train[chosen]
    contexts=[]
    for indices in [train,val]:
        src,dst,nodes=endpoint_codes(metadata.iloc[indices]);count=np.column_stack([np.bincount(src,minlength=nodes),np.bincount(dst,minlength=nodes)])
        contexts.append({'src':src,'dst':dst,'nodes':nodes,'count':count,'sum':np.zeros((nodes,2*len(numeric)),dtype=np.float64)})
    del metadata;gc.collect()
    train_position=np.full(total,-1,dtype=np.int32);train_position[train]=np.arange(len(train),dtype=np.int32)
    val_position=np.full(total,-1,dtype=np.int32);val_position[val]=np.arange(len(val),dtype=np.int32)
    sample_position=np.full(total,-1,dtype=np.int32);sample_position[train_sample_rows]=np.arange(len(chosen),dtype=np.int32)
    sampled=np.empty((len(chosen),len(numeric)),dtype=np.float32);val_x=np.empty((len(val),len(numeric)),dtype=np.float32)
    progress('aggregating_training_validation_graphs',training_nodes=contexts[0]['nodes'],validation_nodes=contexts[1]['nodes'])
    for batch in source.iter_batches(batch_size=200000,columns=['source_row']+numeric):
        chunk=batch.to_pandas();rows=chunk.source_row.to_numpy();keep=membership[rows]>0
        rows=rows[keep];x=np.clip(scaler.transform(numeric_frame(chunk.loc[keep],numeric)),-10,10).astype(np.float32)
        for which,lookup in enumerate([train_position,val_position]):
            positions=lookup[rows];mask=positions>=0;c=contexts[which];p=positions[mask]
            if mask.any():add_context(c['sum'],c['src'][p],c['dst'][p],x[mask])
        p=sample_position[rows];mask=p>=0;sampled[p[mask]]=x[mask]
        p=val_position[rows];mask=p>=0;val_x[p[mask]]=x[mask]
    for c in contexts:
        for part in range(2):c['sum'][:,part*len(numeric):(part+1)*len(numeric)]/=np.maximum(c['count'][:,part],1)[:,None]
    del membership,train_position,val_position,sample_position;gc.collect()
    train_context,val_context=contexts
    for kind in plan['representations']:
        if any(r['representation']==kind for r in completed):continue
        progress('fitting_auxiliary_classifier',representation=kind);before=time.perf_counter()
        positive=edge_representation(train_context['sum'],train_context['src'][chosen],train_context['dst'][chosen],sampled,kind)
        half=49 if kind=='incoming' else 98;corrupted=positive.copy()
        for lo,hi in [(0,half),(half,2*half)]+([(2*half,positive.shape[1])] if kind=='bidirectional_flow' else []):
            corrupted[:,lo:hi]=positive[rng.permutation(len(positive)),lo:hi]
        estimator=ExtraTreesClassifier(**plan['estimator'])
        with threadpool_limits(limits=4):estimator.fit(np.r_[positive,corrupted],np.r_[np.zeros(len(positive),dtype=np.int8),np.ones(len(positive),dtype=np.int8)])
        fit_seconds=time.perf_counter()-before;bundle=InductiveGraphBundle(estimator,numeric,scaler,kind)
        score=np.empty(len(val),dtype=np.float32)
        with threadpool_limits(limits=4):
            for start in range(0,len(val),50000):
                sl=slice(start,start+50000);features=edge_representation(val_context['sum'],val_context['src'][sl],val_context['dst'][sl],val_x[sl],kind)
                score[sl]=estimator.predict_proba(features)[:,1]
        bundle.threshold,_=threshold_500(validation.Label,score);metrics=binary_metrics(validation.Label,score,bundle.threshold)
        bundle.metadata={'protocol':NAME,'plan_sha256':sha256(plan_file),'seed':seed,'score_semantics':'Synthetic endpoint-role corruption score, not calibrated attack probability','host_id_lookup':False,'whole_graph_context':True}
        # Renaming permutes only node positions; all 2M feature vectors must stay identical.
        perm=rng.permutation(val_context['nodes']);renamed_profiles=np.empty_like(val_context['sum']);renamed_profiles[perm]=val_context['sum']
        for start in range(0,len(val),50000):
            sl=slice(start,start+50000);np.testing.assert_array_equal(edge_representation(val_context['sum'],val_context['src'][sl],val_context['dst'][sl],val_x[sl],kind),edge_representation(renamed_profiles,perm[val_context['src'][sl]],perm[val_context['dst'][sl]],val_x[sl],kind))
        # Check full public inference implementation on a separate small graph (not the full graph subset scores).
        subset=pq.read_table(PROCESSED/'raw_rows.parquet',columns=['source_row']+IPS+numeric,filters=[('source_row','in',val[:256].tolist())]).to_pandas()
        renamed=subset.copy();mapping={v:'renamed-'+str(i) for i,v in enumerate(pd.unique(pd.concat([subset[c].astype(str) for c in IPS])))}
        for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
        np.testing.assert_allclose(bundle.anomaly_score(subset),bundle.anomaly_score(renamed),rtol=0,atol=0)
        dest=BENCHMARK/'graph_challenge'/f'{kind}-{seed}';dest.mkdir(parents=True,exist_ok=True);weights=dest/'model.joblib';joblib.dump(bundle,weights,compress=3)
        np.testing.assert_array_equal(joblib.load(weights).anomaly_score(subset),bundle.anomaly_score(subset))
        prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':val,'truth':validation.Label.to_numpy(),'anomaly_score':score,'prediction':(score>bundle.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
        record={'id':f'graph_challenge_{kind}-{seed}','representation':kind,'benchmark':NAME,'seed':seed,'evaluation':'validation','status':'complete','metrics':metrics,'threshold':bundle.threshold,
                'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(plan_file),
                'normal_training_rows':len(train),'auxiliary_normal_sample_rows':len(chosen),'evaluation_rows':len(val),'train_seconds':fit_seconds,'shared_and_cumulative_elapsed_seconds':time.perf_counter()-started,
                'peak_memory_mb':psutil.Process().memory_info().peak_wset/1024**2,'peak_memory_scope':'process cumulative peak including shared graphs',
                'independent_node_reindex_all_features_equal':True,'small_graph_independent_host_renaming_predictions_equal':True,'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'run.json',record);completed.append(record);print(kind,metrics['macro_f1'],metrics['pr_auc_average_precision'],flush=True)
        del positive,corrupted,estimator,bundle,renamed_profiles;gc.collect()
    write_json(RESEARCH/'nf_cic2018_graph_challenge_validation.json',{'status':'complete','runs':completed,'selection':'Supplemental development only, original fixed transfer primary unchanged','test_performance_evaluated':False,'sota_claim_allowed':False});progress('complete',runs=len(completed));return completed


if __name__=='__main__':
    from flowscope.nf_cic2018_graph_challenge import develop
    develop()

"""Prepare the independent CIC2018 NetFlow transfer study without test scoring."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import hashlib,zipfile,time
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from sklearn.model_selection import train_test_split
from .paths import DATA,ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256

NAME='nf-cicids2018-v3-graphids-transfer-v1'
RAW=DATA/'raw/nf-cicids2018-v3'
PROCESSED=DATA/'processed'/NAME
BENCHMARK=ARTIFACTS/'benchmarks'/NAME
ARCHIVE_SHA='7399bdef73d29875ab388a53e2ae7e592d1952c4ef07ae6de195ba133823d97f'
IPS=['IPV4_SRC_ADDR','IPV4_DST_ADDR']
TIMES=['FLOW_START_MILLISECONDS','FLOW_END_MILLISECONDS']


def prepare():
    manifest_file=PROCESSED/'manifest.json'
    if manifest_file.exists():
        existing=read_json(manifest_file)
        if sha256(PROCESSED/'raw_rows.parquet')!=existing['prepared_sha256']:raise ValueError('Existing CIC2018 prepared data changed')
        for seed,item in existing['splits'].items():
            if sha256(PROCESSED/f'split-{seed}.npz')!=item['sha256']:raise ValueError('Existing CIC2018 partition changed')
        print('Verified existing CIC2018 preparation without rewriting timestamps.',flush=True);return existing
    PROCESSED.mkdir(parents=True,exist_ok=True);archive=RAW/'official_release.zip'
    if sha256(archive)!=ARCHIVE_SHA:raise ValueError('Official CIC2018 source archive changed')
    before=time.perf_counter();csv=RAW/'NF-CICIDS2018-v3.csv'
    with zipfile.ZipFile(archive) as z:
        member=next(i for i in z.infolist() if i.filename.endswith('/data/NF-CICIDS2018-v3.csv'))
        if member.file_size!=4222783755:raise ValueError('Unexpected official CIC2018 CSV size')
        listing=z.read(next(n for n in z.namelist() if n.endswith('/manifest-sha1.txt'))).decode()
        expected=next(line.split()[0] for line in listing.splitlines() if line.endswith('data/NF-CICIDS2018-v3.csv'))
        if not csv.exists():
            partial=csv.with_suffix('.csv.partial');digest=hashlib.sha1();size=0
            with z.open(member) as src,partial.open('wb') as dest:
                for block in iter(lambda:src.read(1048576),b''):
                    size+=len(block);digest.update(block);dest.write(block)
            if size!=member.file_size or digest.hexdigest()!=expected:raise ValueError('Official CIC2018 BagIt payload checksum failed')
            partial.replace(csv)
    digest=hashlib.sha1()
    with csv.open('rb') as src:
        for block in iter(lambda:src.read(1048576),b''):digest.update(block)
    if digest.hexdigest()!=expected:raise ValueError('Cached CIC2018 CSV changed')
    columns=pd.read_csv(csv,nrows=0).columns.tolist();numeric=[c for c in columns if c not in IPS+TIMES+['Attack','Label']]
    if len(columns)!=55 or len(numeric)!=49:raise ValueError('CIC2018 raw feature schema differs from GraphIDS configuration')
    plan={'benchmark':NAME,'dataset':'NF-CICIDS2018-v3','purpose':'Independent transfer of fixed NF-UNSW-developed methods. Do not tune the method on opened NF-UNSW test scores.',
          'primary_fixed_recipe':{'family':'normal_service_density','feature_names':['PROTOCOL','L4_DST_PORT','MIN_TTL','MAX_TTL'],'joint_surprisal_weight':.05,'source_sha256':sha256(Path(__file__).with_name('nf_service_density.py'))},
          'seeds':[42,2025,2026],'partitions':'80/10/10 stratified by original Attack; filter train to Label0 only; separate partitions per published random seed protocol',
          'preprocessing':'Save original row position, IP strings, original Attack, int8 binary Label and float64 numeric attributes. Nonfinite numeric to0. Training-only normalization fitted by each model if needed.',
          'selection_rule':'Primary family/features/weight already fixed before any CIC2018 model result. Validation labels may select only the published500-threshold grid. Do not select a new primary based on CIC2018 validation ranking.',
          'reference':'GraphIDS NeurIPS2025 CIC-v3 Macro-F1 .9447±.0213; GateNIDS abstract .9813F1/.9723AP requires protocol qualification',
          'raw_archive_sha256':ARCHIVE_SHA,'raw_csv_sha1':expected,'prepare_source_sha256':sha256(Path(__file__)),
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    plan_file=RESEARCH/'nf_cic2018_transfer_plan.json'
    if not plan_file.exists():write_json(plan_file,plan)
    else:
        old=read_json(plan_file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('CIC2018 fixed transfer plan changed')
    file=PROCESSED/'raw_rows.parquet';partial=file.with_suffix('.parquet.partial');writer=None;rows=0;attacks=Counter();binary=Counter();invalid=Counter();pa.set_cpu_count(4)
    try:
        for chunk in pd.read_csv(csv,chunksize=200000):
            chunk.insert(0,'source_row',np.arange(rows,rows+len(chunk),dtype=np.int64))
            for c in IPS:chunk[c]=chunk[c].fillna('0').astype(str)
            chunk['Attack']=chunk.Attack.fillna('0').astype(str)
            label=pd.to_numeric(chunk.Label,errors='raise')
            if not label.isin([0,1]).all():raise ValueError('Unexpected CIC2018 binary label')
            chunk['Label']=label.astype(np.int8)
            for c in numeric+TIMES:
                values=pd.to_numeric(chunk[c],errors='coerce').to_numpy(dtype=float);bad=~np.isfinite(values);invalid[c]+=int(bad.sum());values[bad]=0.;chunk[c]=values
            table=pa.Table.from_pandas(chunk,preserve_index=False)
            if writer is None:writer=pq.ParquetWriter(partial,table.schema,compression='zstd',use_dictionary=IPS+['Attack'])
            writer.write_table(table);rows+=len(chunk);attacks.update(chunk.Attack.value_counts().to_dict());binary.update(chunk.Label.value_counts().to_dict())
            write_json(RESEARCH/'nf_cic2018_prepare_progress.json',{'status':'writing_parquet','rows':rows,'elapsed_seconds':time.perf_counter()-before,'test_performance_evaluated':False})
            if rows%1000000==0:print('Prepared CIC2018 rows',rows,flush=True)
    finally:
        if writer is not None:writer.close()
    if rows!=20115529:raise ValueError(f'Official CIC2018 row count differs: {rows}')
    partial.replace(file)
    labels=pq.read_table(file,columns=['Attack','Label']).to_pandas(strings_to_categorical=True);index=np.arange(rows,dtype=np.int64);splits={}
    for seed in plan['seeds']:
        train,hold=train_test_split(index,test_size=.2,random_state=seed,stratify=labels.Attack)
        validation,test=train_test_split(hold,test_size=.5,random_state=seed,stratify=labels.Attack.iloc[hold]);benign=train[labels.Label.to_numpy()[train]==0]
        for a,b in [(train,validation),(train,test),(validation,test)]:
            if np.intersect1d(a,b).size:raise ValueError('CIC2018 partition overlap within seed')
        path=PROCESSED/f'split-{seed}.npz';np.savez_compressed(path,train_before_filter=train,train_benign=benign,validation=validation,test=test)
        splits[str(seed)]={'sha256':sha256(path),'rows':{'train_before_filter':len(train),'train_benign':len(benign),'validation':len(validation),'test':len(test)}}
        write_json(RESEARCH/'nf_cic2018_prepare_progress.json',{'status':'saving_partitions','seed':seed,'rows':rows,'elapsed_seconds':time.perf_counter()-before,'test_performance_evaluated':False});print('Saved CIC2018 split',seed,flush=True)
    result={'dataset':'NF-CICIDS2018-v3','protocol':NAME,'rows':rows,'columns':columns,'edge_numeric_features':numeric,'raw_archive_sha256':ARCHIVE_SHA,
            'raw_csv_sha1':expected,'raw_csv_sha256':sha256(csv),'official_BagIt_sha1_verified':True,'prepared_sha256':sha256(file),'splits':splits,
            'attack_counts':dict(attacks),'binary_counts':{str(k):v for k,v in binary.items()},'nonfinite_numeric_counts':dict(invalid),
            'transfer_plan_sha256':sha256(plan_file),'prepared_at':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.perf_counter()-before,
            'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(manifest_file,result);write_json(RESEARCH/'nf_cic2018_prepare_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':
    from flowscope.nf_cic2018_prepare import prepare
    result=prepare();print('Prepared independent transfer dataset',result['rows'])

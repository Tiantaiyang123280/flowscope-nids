"""Run unchanged author feature extraction on one fully verified capture."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];RESEARCH=ROOT/'research';SOURCE=RESEARCH/'sources/cic_rebuild_pinned';PLAN=RESEARCH/'cic_capture_rebuild_20261125_plan.json';OUT=ROOT/'data/processed/cic2017-author-rebuild-v1'
PARAMETERS=dict(flow_mode='bidirectional',tcp_close_policy='rst_or_timeout',idle_timeout_s=30.,active_timeout_s=120.,packet_order_strategy='as_is',min_packets=1,label_merge_strategy='by_exact_match')
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temporary.replace(path)
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
    return digest.hexdigest()

def verify_sources(plan):
    assert sha(PLAN)==plan['_plan_sha256']
    for relative,value in plan['source_sha256'].items():assert sha(ROOT/relative)==value
    assert sha(SOURCE/'stage1_source_manifest_v2.json')==plan['author_source_manifest_sha256']
    for relative,value in read(SOURCE/'stage1_source_manifest_v2.json')['source_sha256'].items():assert sha(SOURCE/relative)==value
    assert sha(ROOT/'requirements-cic-rebuild.lock.txt')==plan['requirements_lock_sha256']

def reconstruct_csv(path,dtypes):
    return pd.read_csv(path,float_precision='round_trip',dtype=dtypes)

def run(name):
    plan=read(PLAN);plan['_plan_sha256']=sha(PLAN);verify_sources(plan);item=next(f for f in plan['files'] if f['name']==name);capture=ROOT/'data/raw/cic2017_pcaps'/name;assert capture.is_file() and capture.stat().st_size==item['bytes'];started=time.perf_counter();assert sha(capture)==item['sha256'];hash_seconds=time.perf_counter()-started
    directory=OUT/Path(name).stem;directory.mkdir(parents=True,exist_ok=True);target=directory/'flows.csv';receipt=directory/'manifest.json';assert not receipt.exists() and not target.exists();work=directory/'author-output.csv'
    if work.exists():
        previous=directory/('unfinished-author-output-'+sha(work)[:16]+'.csv');assert previous.resolve().is_relative_to(OUT.resolve()) and not previous.exists();work.rename(previous)
    sys.path.insert(0,str(SOURCE));from src.data.pipeline import pcap_to_flow_csv
    started=time.perf_counter();frame=pcap_to_flow_csv(capture,work,label_maps_path=SOURCE/'data/metadata/label_maps.json',label_csv_path=SOURCE/'data/labels/cicids2017_labels_exact.csv',**PARAMETERS);extract_seconds=time.perf_counter()-started
    started=time.perf_counter();dtypes={c:str(t) for c,t in frame.dtypes.items()};restored=reconstruct_csv(work,dtypes);pd.testing.assert_frame_equal(frame,restored,check_exact=True);check_seconds=time.perf_counter()-started;verify_sources(plan)
    assert work.resolve().is_relative_to(OUT.resolve()) and target.resolve().is_relative_to(OUT.resolve());work.rename(target)
    write(receipt,dict(passed=True,plan_sha256=sha(PLAN),name=name,input_sha256=item['sha256'],input_bytes=item['bytes'],csv_path=str(target),csv_sha256=sha(target),rows=len(frame),columns=list(frame),dtypes=dtypes,label_counts={str(k):int(v) for k,v in frame.attack_class.value_counts().items()},original_author_pipeline_unchanged=True,exact_csv_roundtrip=True,hash_seconds=hash_seconds,extraction_seconds=extract_seconds,roundtrip_check_seconds=check_seconds,new_model_fits=0,new_official_test_evaluations=0,finished_at=datetime.now(timezone.utc).isoformat()));print('Verified full capture feature table',name,len(frame),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run']);parser.add_argument('--name',required=True);args=parser.parse_args();run(args.name)

"""Self-contained frozen CIC20 models with checksummed inference source."""
from pathlib import Path
import json
import zipfile
from .nf_cic2018_detection import detector
from .paths import ROOT, RESEARCH, resolve_record_path
from .io import read_json, write_json, sha256

PREDICT = r'''from pathlib import Path
import argparse,hashlib,json
import joblib,numpy as np,pandas as pd

parser=argparse.ArgumentParser()
parser.add_argument('--input',required=True)
parser.add_argument('--output',required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parent
contract=json.loads((root/'contract.json').read_text(encoding='utf8'))
manifest=json.loads((root/'package_manifest.json').read_text(encoding='utf8'))
for entry in manifest['files']:
    assert hashlib.sha256((root/entry['path']).read_bytes()).hexdigest()==entry['sha256'],'Package checksum failed: '+entry['path']
source=Path(args.input);target=Path(args.output)
if target.exists():raise ValueError('Output file already exists')
if source.stat().st_size>1024**3:raise ValueError('Input exceeds1GiB')
parts=[];count=0
reader=pd.read_csv(source,dtype=str,encoding='utf-8-sig',keep_default_na=False,chunksize=100000) if source.suffix.lower()=='.csv' else [pd.read_parquet(source)]
for chunk in reader:
    count+=len(chunk)
    if count>contract['max_rows']:raise ValueError('Whole graph exceeds row limit')
    parts.append(chunk)
if not count:raise ValueError('Input is empty')
raw=pd.concat(parts,ignore_index=True)
fields=contract['required_fields']
missing=[c for c in fields if c not in raw]
if missing:raise ValueError('Missing required fields: '+', '.join(missing))
x=raw[fields].copy()
for c in fields[:2]:x[c]=x[c].astype('string').fillna('0').astype(str).replace({'':'0'})
for c in fields[2:]:
    original=x[c];numeric=pd.to_numeric(original,errors='coerce')
    allowed=original.isna()|original.astype(str).str.strip().str.lower().isin(['','nan','none','null','na','n/a'])
    if (numeric.isna()&~allowed).any():raise ValueError('Invalid numeric field: '+c)
    x[c]=numeric.replace([np.inf,-np.inf],np.nan).fillna(0).astype(float)
model=joblib.load(root/'model.joblib')
assert model.threshold==contract['threshold']
score=model.anomaly_score(x)
output=pd.DataFrame({'row_number':np.arange(1,count+1),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)})
output['predicted_class']=np.where(output.prediction==1,'Attack','Benign')
used=set(output);aliases={}
for column in raw:
    name=column
    while name in used:name='input_'+name
    aliases[column]=name;used.add(name)
combined=pd.concat([raw.rename(columns=aliases).reset_index(drop=True),output],axis=1)
if target.suffix.lower()=='.csv':combined.to_csv(target,index=False,encoding='utf-8-sig')
elif target.suffix.lower()=='.parquet':combined.to_parquet(target,index=False)
else:raise ValueError('Output must be CSV or Parquet')
print(json.dumps({'rows':count,'attack_predictions':int(output.prediction.sum()),'run_id':contract['run_id'],'score_is_attack_probability':False},ensure_ascii=False))
'''


def package(identity):
    info = detector(identity)
    folder = ROOT/'output/model_packages/cic20'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/(identity+'.zip')
    receipt_path = target.with_suffix('.zip.json')
    old = read_json(receipt_path, {})
    if target.is_file() and old.get('model_sha256') == info['model_sha256'] and old.get('builder_sha256') == sha256(Path(__file__)):
        assert old['archive_sha256'] == sha256(target)
        return target
    freeze = read_json(resolve_record_path(info['freeze_path']))
    assert sha256(resolve_record_path(info['freeze_path'])) == info['freeze_sha256']
    entries = {'model.joblib': Path(info['model_path']).read_bytes(), 'predict.py': PREDICT.encode('utf8'),
               'requirements.lock.txt': (ROOT/'requirements.lock.txt').read_bytes()}
    for name, digest in freeze['source_sha256'].items():
        if not name.startswith('flowscope/'):
            continue
        source = resolve_record_path(freeze['snapshot_path'])/name
        assert sha256(source) == digest
        entries[name] = source.read_bytes()
    for source in (ROOT/'flowscope/vendor').glob('*LICENSE*'):
        entries[source.relative_to(ROOT).as_posix()] = source.read_bytes()
    contract = {'run_id': identity, 'benchmark': 'nf-cic2018-v3-graphids20-v2', 'seed': info['seed'], 'family': info['family'],
                'threshold': info['threshold'], 'required_fields': info['required_fields'], 'max_rows': info['max_rows'],
                'requires_whole_graph': True, 'label_required': False, 'score_is_attack_probability': False,
                'model_sha256': info['model_sha256'], 'freeze_sha256': info['freeze_sha256'],
                'scope': 'Entire input forms one unlabeled graph. Fusion retains Normal-training IP-pair identity; graph-only model does not. Never score independent subchunks as the same graph.',
                'command': 'python predict.py --input input.parquet --output output.parquet'}
    entries['contract.json'] = json.dumps(contract, ensure_ascii=False, indent=2).encode('utf8')
    import hashlib
    manifest = {'files': [{'path': name, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)} for name, data in sorted(entries.items())]}
    entries['package_manifest.json'] = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf8')
    temporary = target.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        for name, data in entries.items():
            assert archive.read(name) == data
    temporary.replace(target)
    write_json(receipt_path, {'archive_sha256': sha256(target), 'model_sha256': info['model_sha256'],
                              'builder_sha256': sha256(Path(__file__)), 'member_count': len(entries), 'contract': contract})
    return target

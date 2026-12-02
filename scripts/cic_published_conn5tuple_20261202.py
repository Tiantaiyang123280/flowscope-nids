"""Reconstruct corrected CIC-IDS2017 connection-grouped author partitions."""

import argparse
import ast
from datetime import datetime, timezone
from pathlib import Path
import sys
from zipfile import ZipFile

if len(sys.argv) > 1 and sys.argv[1] in ('split', 'replay'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime/cic_grouped_protocol_env_20261202'))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn_1_5_grouped_cic import first_fold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flowscope.io import read_json, sha256, write_json
from flowscope.paths import DATA, RESEARCH


NAME = 'cic-cns2022-franco-valiente-conn5tuple-v1'
VENDOR = RESEARCH / 'sources/cicids2017_cns2022_improved.zip'
UPSTREAM = RESEARCH / 'sources/distributed-nids-mlops-20261202'
PAPER = 'https://www.mdpi.com/2079-9292/15/18/4074'
OUT = DATA / 'processed' / NAME
TABLE = OUT / 'features.parquet'
GROUPS = OUT / 'connection_groups.npz'
MANIFEST = OUT / 'manifest.json'
RECEIPT = RESEARCH / 'cic_conn5tuple_published_protocol_20261202.json'
EXPECTED_ARCHIVE = '97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883'
SEEDS = list(range(42,52))
CLASSES = ['Normal','DoS','Probe','R2L','U2R']


def source_members():
    git = read_json(UPSTREAM/'manifest.json')
    assert sha256(UPSTREAM/'upstream.zip') == git['sha256']
    archive = ZipFile(UPSTREAM/'upstream.zip')
    folder = archive.namelist()[0].split('/')[0]
    return archive, folder, git


def author_contract():
    archive, folder, git = source_members()
    with archive:
        code = archive.read(f'{folder}/pipeline/datasets/cic_ids2017.py').decode('utf-8')
    tree = ast.parse(code)
    selected = {'COLUMNS','DROP_COLS','CSV_FILES','CONN_TUPLE','ATTACK_MAP'}
    return {node.targets[0].id:ast.literal_eval(node.value) for node in tree.body
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name)
            and node.targets[0].id in selected}, git


def prepare():
    if MANIFEST.exists():
        manifest=read_json(MANIFEST)
        assert sha256(TABLE)==manifest['table_sha256'] and sha256(GROUPS)==manifest['groups_sha256']
        return
    assert sha256(VENDOR)==EXPECTED_ARCHIVE
    author, git = author_contract()
    columns = [name for name in author['COLUMNS'] if name not in author['DROP_COLS']]
    assert len(columns)==82
    OUT.mkdir(parents=True,exist_ok=True)
    pa.set_cpu_count(3)
    schema=pa.schema([('source_row',pa.int32()), *[(column,pa.float32()) for column in columns]])
    connections, y = [], []
    count = 0
    temporary=TABLE.with_suffix('.incomplete')
    with ZipFile(VENDOR) as raw, pq.ParquetWriter(temporary, schema, compression='zstd') as output:
        for item in author['CSV_FILES']:
            with raw.open(item) as payload:
                for frame in pd.read_csv(payload, chunksize=90000, low_memory=False):
                    assert frame.columns.tolist()==author['COLUMNS']
                    canonical=frame.Label.astype(str).str.strip().map(author['ATTACK_MAP'])
                    assert canonical.notna().all()
                    y.append(pd.Categorical(canonical,categories=CLASSES).codes)
                    connections.append(frame[author['CONN_TUPLE']].copy())
                    features=frame[columns].astype(np.float32)
                    features.insert(0,'source_row',np.arange(count,count+len(frame),dtype=np.int32))
                    output.write_table(pa.Table.from_pandas(features,schema=schema,preserve_index=False))
                    count+=len(frame)
            print('Read',item,'total',count,flush=True)
    mapping = pd.concat(connections, ignore_index=True)
    groups=mapping.groupby(author['CONN_TUPLE'],dropna=False,sort=False).ngroup().to_numpy(dtype=np.int32)
    labels=np.concatenate(y).astype('int8')
    assert groups.size==labels.size==count==2099976 and set(labels)==set(range(len(CLASSES)))
    np.savez_compressed(GROUPS,connection_group=groups,truth=labels)
    temporary.replace(TABLE)
    write_json(MANIFEST,dict(protocol=NAME, archive_sha256=EXPECTED_ARCHIVE, author_commit=git['commit'],
                             classes=CLASSES, feature_fields=columns, count=count, table_sha256=sha256(TABLE),
                             groups_sha256=sha256(GROUPS), connection_groups=int(groups.max())+1,
                             roles='Identifiers are used only to reconstruct the author connection groups.'))
    print('Author raw matrix ready',count, 'groups',int(groups.max())+1,flush=True)


def published_matrix(seed, variant='none'):
    archive, folder, _ = source_members()
    path=f'{folder}/results/cic_split_modes/confusion/confusion-cic-ids2017-{variant}-conn5tuple-s{seed}-n1.csv'
    with archive, archive.open(path) as fd:
        frame=pd.read_csv(fd)
    assert frame.true_label.tolist()==CLASSES
    return frame[[f'pred_{name}' for name in CLASSES]].to_numpy(dtype=np.int64)


def score_matrix(matrix):
    support=matrix.sum(1)+matrix.sum(0)
    return float(np.divide(2*matrix.diagonal(),support,out=np.zeros(len(matrix)),where=support>0).mean())


def split(seeds, reference=False):
    manifest=read_json(MANIFEST)
    assert sha256(GROUPS)==manifest['groups_sha256']
    with np.load(GROUPS) as memory:
        groups, y=memory['connection_group'],memory['truth']
    if reference:
        import sklearn
        from sklearn.model_selection import StratifiedGroupKFold
        assert sklearn.__version__=='1.5.2'
    for seed in seeds:
        path=OUT/f'split-{seed}.npz'
        if reference:
            names=np.asarray(CLASSES)[y]
            _,test=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(y,names,groups))
            if path.exists():
                with np.load(path) as archive:
                    np.testing.assert_array_equal(archive['test'],test)
            np.savez_compressed(OUT/f'author-replay-{seed}.npz',test=test.astype(np.int32))
        else:
            test=first_fold(y, groups, seed, CLASSES)
        matrix=published_matrix(seed)
        np.testing.assert_array_equal(np.bincount(y[test],minlength=len(CLASSES)),matrix.sum(1))
        np.testing.assert_array_equal(matrix.sum(1),published_matrix(seed,'weights').sum(1))
        test_group_set=np.unique(groups[test])
        assert np.isin(groups,test_group_set).sum()==len(test)
        if not path.exists():
            np.savez_compressed(path,test=test.astype(np.int32))
        print('Verified',seed,len(test),'test rows',matrix.sum(1).tolist(), 'published Macro-F1',score_matrix(matrix),flush=True)


def finish():
    if RECEIPT.exists():
        assert read_json(RECEIPT)['manifest_sha256']==sha256(MANIFEST)
        return
    manifest=read_json(MANIFEST)
    scores=[]
    for seed in SEEDS:
        split_path=OUT/f'split-{seed}.npz'
        matrix=published_matrix(seed)
        with np.load(split_path) as loaded:
            assert len(loaded['test'])==matrix.sum()
        scores.append(dict(seed=seed,split_path=str(split_path),split_sha256=sha256(split_path),test_rows=int(matrix.sum()),
                           supports=matrix.sum(1).tolist(), reference_macro_f1=score_matrix(matrix),
                           weighted_public_macro_f1=score_matrix(published_matrix(seed,'weights'))))
    reference=[row['seed'] for row in scores if (OUT/f"author-replay-{row['seed']}.npz").is_file()]
    for seed in reference:
        with np.load(OUT/f'author-replay-{seed}.npz') as exact, np.load(OUT/f'split-{seed}.npz') as local:
            np.testing.assert_array_equal(exact['test'],local['test'])
    averages={key:float(np.mean([row[key] for row in scores])) for key in ('reference_macro_f1','weighted_public_macro_f1')}
    write_json(RECEIPT,dict(passed=True,publication=PAPER, manifest_sha256=sha256(MANIFEST), source_sha256=sha256(__file__),
                           recovered_rows=manifest['count'], partition='directional 5-tuple, first fold of SGKF(5), shuffle enabled',
                           reproduced_public_class_counts=True, sklearn_1_5_2_rowwise_replay_seeds=reference,
                           published_predictions_available='per-seed confusion matrices', class_order=CLASSES,
                           published_means=averages,seeds=scores,new_scoring_rounds=0,
                           checked_at=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','split','replay','finish'])
    parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=parser.parse_args()
    if args.action in ('split','replay'):
        split(args.seeds,reference=args.action=='replay')
    else:
        {'prepare':prepare,'finish':finish}[args.action]()

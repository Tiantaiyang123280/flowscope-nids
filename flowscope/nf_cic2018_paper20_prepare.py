"""Recreate the published CIC-v3 20% sampling/splitting contract from pinned code."""
from datetime import datetime, timezone
from pathlib import Path
import io
import time
import zipfile
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from .nf_cic2018_prepare import PROCESSED as FULL, IPS, TIMES
from .nf_graphids_reference import RestrictedScaler
from .io import read_json, write_json, sha256
from .paths import DATA, ARTIFACTS, RESEARCH

NAME = 'nf-cic2018-v3-graphids20-v2'
PROCESSED = DATA / 'processed' / NAME
BENCHMARK = ARTIFACTS / 'benchmarks' / NAME
PLAN = RESEARCH / 'nf_cic2018_paper20_prepare_v2_plan.json'
SEEDS = [24, 42, 2025, 2026]
PIN = 'bd874661ead55a320b91c0151b2eb496e4a2ee9b'


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_paper20_prepare_v2_progress.json',
               {'status': status, 'test_performance_evaluated': False, **values})
    print(status, values, flush=True)


def extract_reference():
    archive = RESEARCH / 'sources/graphids_bd874661.zip'
    assert sha256(archive) == read_json(RESEARCH / 'graphids_source_manifest.json')['archive_sha256']
    folder = RESEARCH / 'sources/graphids_cic2018_weights'
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    with zipfile.ZipFile(archive) as z:
        for relative in ['pretrained/GraphIDS_NF-CSE-CIC-IDS2018-v3.ckpt', 'scalers/scaler_NF-CSE-CIC-IDS2018-v3.pkl']:
            payload = z.read(f'GraphIDS-{PIN}/' + relative)
            target = folder / Path(relative).name
            if target.exists():
                assert target.read_bytes() == payload
            else:
                target.write_bytes(payload)
            files.append({'member': relative, 'path': str(target), 'sha256': sha256(target), 'bytes': len(payload)})
    return files


def prepare():
    pa.set_cpu_count(4)
    started = time.perf_counter()
    upstream = RESEARCH / 'sources/graphids_pinned'
    original = read_json(FULL / 'manifest.json')
    assert original['rows'] == 20115529
    weights = extract_reference()
    plan = {'benchmark': NAME, 'purpose': 'Reproduce the published subset contract before new method comparisons; existing full-corpus study stays separate.',
            'engineering_recovery_receipt_sha256': sha256(RESEARCH / 'nf_cic2018_paper20_preparation_failure.json'),
            'pinned_repository': 'https://github.com/lorenzo9uerra/GraphIDS/tree/' + PIN,
            'upstream_loader_sha256': sha256(upstream / 'utils/dataloaders.py'),
            'upstream_config_sha256': sha256(upstream / 'configs/NF-CSE-CIC-IDS2018-v3.yaml'),
            'sampling': 'df.groupby(Attack).sample(frac=.2,random_state=seed), sorted Attack group iteration; retain original CSV indices.',
            'splitting': 'train_test_split(sample,test_size=.2,stratify=Attack,random_state=seed); split held half/half with same seed and Attack; train retainsLabel0 only.',
            'ordering': 'Within each role, pandas sort_values(FLOW_START_MILLISECONDS), matching loader; source_row only records provenance, never a numeric feature.',
            'seeds': SEEDS, 'normalization': 'Fresh isolated MinMaxScaler per seed, fit only retained Normal training rows;49numeric inputs,IPs used only as topology/identity.',
            'test_rule': 'Save test indices/class counts for protocol audit; no model test score, threshold selection, or test prediction in this command.',
            'cross_campaign_exposure': 'This raw corpus already supported full-corpus validation. Record overlap with previous development rows; do not relabel this as a new unseen corpus.',
            'future_primary': 'The fixed normal_service_density4feature/.05 recipe selected onNF-UNSW beforeCIC results; no retuning on newCIC subset.',
            'reference_weights': weights, 'full_corpus_manifest_sha256': sha256(FULL / 'manifest.json'),
            'source_sha256': sha256(Path(__file__)), 'pandas_version': pd.__version__, 'numpy_version': np.__version__,
            'sklearn_version': sklearn.__version__, 'test_performance_evaluated': False,
            'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at'), 'Paper subset preparation plan changed'
    else:
        write_json(PLAN, plan)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    existing = read_json(PROCESSED / 'manifest.json')
    if existing:
        assert existing['plan_sha256'] == sha256(PLAN)
        for entry in existing['splits'].values():
            assert sha256(entry['path']) == entry['sha256'] and sha256(entry['scaler_path']) == entry['scaler_sha256']
        progress('complete', **{'benchmark': NAME, 'cached_and_verified': True})
        return existing
    progress('verifying_original_prepared_data')
    raw = FULL / 'raw_rows.parquet'
    assert sha256(raw) == original['prepared_sha256']
    progress('reading_original_labels_and_times')
    meta = pq.read_table(raw, columns=['source_row', 'Attack', 'Label', 'FLOW_START_MILLISECONDS']).to_pandas(strings_to_categorical=True)
    np.testing.assert_array_equal(meta.source_row, np.arange(len(meta)))
    times = meta.FLOW_START_MILLISECONDS.to_numpy()
    assert np.isfinite(times).all() and (times == np.floor(times)).all()
    meta['FLOW_START_MILLISECONDS'] = times.astype(np.int64)
    meta['Attack'] = meta.Attack.cat.reorder_categories(sorted(meta.Attack.cat.categories))
    assert list(meta.Attack.cat.categories) == sorted(meta.Attack.unique())
    previous_seen = np.zeros(len(meta), dtype=bool)
    for seed in [42, 2025, 2026]:
        previous_seen[np.load(FULL / f'split-{seed}.npz')['validation']] = True
    splits = {}
    memberships = {}
    expected = {c: round(.2 * n) for c, n in original['attack_counts'].items()}
    for seed in SEEDS:
        progress('sampling_and_splitting', seed=seed)
        sample = meta.groupby('Attack', observed=True, sort=True).sample(frac=.2, random_state=seed)
        assert sample.Attack.value_counts().to_dict() == expected
        train, held = train_test_split(sample.source_row.to_numpy(), test_size=.2, random_state=seed, stratify=sample.Attack)
        validation, test = train_test_split(held, test_size=.5, random_state=seed, stratify=meta.iloc[held].Attack)
        normal = train[meta.Label.to_numpy()[train] == 0]
        values = {'sampled': sample.source_row.to_numpy(), 'train_all': train, 'train_benign': normal,
                  'validation': validation, 'test': test}
        for role in ['train_all', 'train_benign', 'validation', 'test']:
            values[role] = meta.iloc[values[role]].sort_values('FLOW_START_MILLISECONDS').source_row.to_numpy()
        assert not np.intersect1d(train, held).size and not np.intersect1d(validation, test).size
        assert len(np.unique(values['sampled'])) == len(sample)
        path = PROCESSED / f'split-{seed}.npz'
        if path.exists():
            stored = np.load(path)
            for key, value in values.items():
                np.testing.assert_array_equal(stored[key], value)
        else:
            np.savez_compressed(path, **values)
        member = np.zeros(len(meta), dtype=bool)
        member[normal] = True
        memberships[seed] = member
        splits[str(seed)] = {'path': str(path), 'sha256': sha256(path), 'rows': {k: len(v) for k, v in values.items()},
                             'attack_counts': {r: meta.iloc[values[r]].Attack.value_counts().to_dict() for r in ['train_benign', 'validation', 'test']},
                             'new_test_rows_previously_exposed_as_development': int(previous_seen[test].sum()),
                             'new_test_previous_development_fraction': float(previous_seen[test].mean())}
        del sample
    del meta, previous_seen
    numeric = original['edge_numeric_features']
    assert len(numeric) == 49 and not set(numeric).intersection(IPS + TIMES + ['Label', 'Attack', 'source_row'])
    scalers = {seed: MinMaxScaler() for seed in SEEDS}
    progress('fitting_four_isolated_normal_training_scalers')
    for batch in pq.ParquetFile(raw).iter_batches(batch_size=200000, columns=['source_row'] + numeric):
        chunk = batch.to_pandas()
        positions = chunk.source_row.to_numpy()
        for seed, scaler in scalers.items():
            mask = memberships[seed][positions]
            if mask.any():
                scaler.partial_fit(chunk.loc[mask, numeric])
    scaler_file = next(w['path'] for w in weights if w['path'].endswith('.pkl'))
    released = RestrictedScaler(io.BytesIO(Path(scaler_file).read_bytes())).load()
    comparisons = []
    for seed, scaler in scalers.items():
        assert int(scaler.n_samples_seen_) == splits[str(seed)]['rows']['train_benign']
        path = PROCESSED / f'scaler-{seed}.joblib'
        joblib.dump(scaler, path, compress=3)
        splits[str(seed)].update(scaler_path=str(path), scaler_sha256=sha256(path))
        differences = {name: float(np.max(np.abs(getattr(released, name) - getattr(scaler, name)))) for name in ['data_min_', 'data_max_', 'scale_', 'min_']}
        comparisons.append({'seed': seed, 'all_numeric_arrays_equal': all(v == 0 for v in differences.values()),
                            'feature_names_equal': list(released.feature_names_in_) == numeric,
                            'author_training_rows': int(released.n_samples_seen_), 'fresh_training_rows': int(scaler.n_samples_seen_),
                            'max_abs_differences': differences})
    result = {'benchmark': NAME, 'dataset': 'NF-CICIDS2018-v3', 'raw_corpus_rows': original['rows'],
              'edge_numeric_features': numeric, 'upstream_commit': PIN, 'subsample_fraction': .2,
              'plan_sha256': sha256(PLAN), 'full_corpus_manifest_sha256': sha256(FULL / 'manifest.json'), 'splits': splits,
              'released_scaler_comparisons': comparisons, 'test_performance_evaluated': False, 'sota_claim_allowed': False,
              'raw_corpus_prepared_sha256': original['prepared_sha256'], 'elapsed_seconds': time.perf_counter() - started,
              'finished_at': datetime.now(timezone.utc).isoformat()}
    write_json(PROCESSED / 'manifest.json', result)
    write_json(RESEARCH / 'nf_cic2018_paper20_v2_preparation.json', result)
    progress('complete', benchmark=NAME, elapsed_seconds=result['elapsed_seconds'],
             sampled_rows=splits['42']['rows']['sampled'], released_scaler_matching_seeds=[c['seed'] for c in comparisons if c['all_numeric_arrays_equal']])
    return result


def run():
    return prepare()


if __name__ == '__main__':
    from flowscope.nf_cic2018_paper20_prepare import run
    run()

"""Replay the author's three-member vote on the rebuilt validation split."""
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import yaml

from .io import read_json, sha256, write_json
from .metrics import evaluate
from .paths import ARTIFACTS, DATA, RESEARCH


ARCHIVE = RESEARCH / 'sources/cic_upstream_106e39b28993.zip'
SOURCE_TABLE = DATA / 'processed/cic2017-author-rebuild-v1/manifest.json'
AUDIT = RESEARCH / 'cic_rebuilt_protocol_audit_20261126.json'
OUTPUT = ARTIFACTS / 'benchmarks/cic2017-source-rebuild-v1/author-vote-validation'
PLAN = RESEARCH / 'cic_author_vote_validation_20261126_plan.json'
PROGRESS = RESEARCH / 'cic_author_vote_validation_20261126_progress.json'
MEMBERS = ('random_forest', 'xgboost', 'lightgbm')
THREADS = 4


def now():
    return datetime.now(timezone.utc).isoformat()


def configs():
    with ZipFile(ARCHIVE) as source:
        name = next(n for n in source.namelist() if n.endswith('/configs/tabular_models.yaml'))
        config = yaml.safe_load(source.read(name))
    assert tuple(config['models']['voting']['base_estimators']) == MEMBERS
    assert config['models']['voting']['voting'] == 'soft'
    assert config['preprocessing']['impute_strategy'] == 'median' and config['preprocessing']['scaler'] == 'standard'
    return {name: config['models'][name] for name in MEMBERS}


def build_member(config, seed=42):
    module, name = config['class'].rsplit('.', 1)
    estimator = getattr(import_module(module), name)
    params = {key: seed if value == '${seed}' else value for key, value in config['params'].items()}
    if 'n_jobs' in params:
        params['n_jobs'] = THREADS
    return estimator(**params)


def choose_split(audit):
    cohorts = audit['split_candidates']
    for name in ('published_coarse_stratification', 'repository_fine_stratification'):
        ranked = cohorts[name]
        if ranked['status'] == 'complete' and ranked['exact_paper_test_support_match']:
            return name, ranked
    ranked = cohorts['repository_fine_stratification']
    if ranked['status'] != 'complete':
        raise ValueError('The audited repository split is infeasible and neither split matches paper support.')
    return 'repository_fine_stratification', ranked


def seal():
    if PLAN.exists():
        plan = read_json(PLAN)
        assert plan['source_sha256'] == sha256(Path(__file__)) and plan['audit_sha256'] == sha256(AUDIT)
        return plan
    audit = read_json(AUDIT)
    table = read_json(SOURCE_TABLE)
    assert audit['passed'] and table['passed'] and audit['flow_table_sha256'] == table['csv_sha256']
    assert sha256(ARCHIVE) == audit['author_archive_sha256']
    scheme, cohort = choose_split(audit)
    indices = Path(cohort['indices_path'])
    assert sha256(indices) == cohort['indices_sha256']
    mapping = read_json(RESEARCH / 'sources/cic_rebuild_pinned/data/metadata/label_maps.json')['int_to_label']
    classes = [mapping[str(i)] for i in range(15)]
    assert len(audit['feature_names']) == 71 and set(classes) == set(audit['total_class_counts'])
    assert set(cohort['label_counts']['train']) == set(classes)
    plan = dict(
        declared_at=now(), source_sha256=sha256(Path(__file__)), audit_sha256=sha256(AUDIT),
        extractor_manifest_sha256=sha256(SOURCE_TABLE), author_archive_sha256=sha256(ARCHIVE),
        input_path=table['csv_path'], input_sha256=table['csv_sha256'], total_rows=table['total_rows'],
        features=audit['feature_names'], classes=classes, split_scheme=scheme, indices_path=str(indices), indices_sha256=sha256(indices),
        paper_feature_count_matches=audit['same_feature_count_as_paper'], paper_flow_count_matches=audit['same_flow_count_as_paper'],
        paper_test_support_matches=cohort['exact_paper_test_support_match'], exact_paper_test_row_match_verified=False,
        parameters=configs(), model_seed=42, cpu_threads_per_member=THREADS,
        evaluation='development_validation', evaluation_count=4, new_official_test_evaluations=0,
        fit_policy='One fit each using the author voting sub-estimator configuration. Equal weights. Imputer/scaler fitted only on training rows in original file order. No early stopping or sample reweighting beyond configured member parameters.',
        split_policy='Prefer a paper-support match in documented coarse-then-repository-fine order. Otherwise execute the repository split as an exploratory validation comparator.',
    )
    write_json(PLAN, plan)
    return plan


def progress(status, **details):
    process = psutil.Process()
    write_json(PROGRESS, dict(status=status, pid=process.pid, process_created_at=process.create_time(), updated_at=now(),
                              new_official_test_evaluations=0, **details))


def split_arrays(path, features, cohort, total_rows):
    # Training arrays keep the split's original order for the estimators.
    roles = ('train', 'val')
    buffers = {role: (np.empty((len(cohort[role]), len(features)), dtype=np.float64),
                      np.empty(len(cohort[role]), dtype=np.int64)) for role in roles}
    orders = {role: np.argsort(cohort[role]) for role in roles}
    sorted_indices = {role: cohort[role][orders[role]] for role in roles}
    offset = 0
    for chunk in pd.read_csv(path, usecols=[*features, 'label_int'], chunksize=100_000):
        stop = offset + len(chunk)
        for role in roles:
            lo, hi = np.searchsorted(sorted_indices[role], [offset, stop])
            if lo < hi:
                positions = sorted_indices[role][lo:hi] - offset
                destination = orders[role][lo:hi]
                selected = chunk.iloc[positions]
                buffers[role][0][destination] = selected[features].to_numpy(dtype=np.float64)
                buffers[role][1][destination] = selected.label_int.to_numpy(dtype=np.int64)
        offset = stop
    assert offset == total_rows
    return buffers, orders['train']


def normalize(buffers, train_order):
    train_x = buffers['train'][0]
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    fit = imputer.fit_transform(train_x[train_order])
    scaler.fit(fit)
    del fit
    for role, (data, labels) in buffers.items():
        converted = np.empty((len(data), scaler.n_features_in_), dtype=np.float32)
        for start in range(0, len(data), 32768):
            end = start + 32768
            converted[start:end] = scaler.transform(imputer.transform(data[start:end]))
        buffers[role] = converted, labels
    return imputer, scaler


def save_member(path, estimator):
    temporary = path.with_suffix('.joblib.tmp')
    joblib.dump(estimator, temporary, compress=3)
    temporary.replace(path)


def probabilities(model, data):
    return np.concatenate([model.predict_proba(data[start:start+32768]) for start in range(0, len(data), 32768)])


def run():
    plan = seal()
    plan_sha = sha256(PLAN)
    assert sha256(plan['input_path']) == plan['input_sha256'] and sha256(plan['indices_path']) == plan['indices_sha256']
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with np.load(plan['indices_path']) as source:
        cohort = {role: source[role] for role in ('train', 'val')}
    progress('loading_train_validation', completed_members=0)
    with threadpool_limits(limits=THREADS):
        buffers, order = split_arrays(plan['input_path'], plan['features'], cohort, plan['total_rows'])
        imputer, scaler = normalize(buffers, order)
        preprocessor = OUTPUT/'preprocessor.joblib'
        save_member(preprocessor, dict(imputer=imputer, scaler=scaler, features=plan['features'], classes=plan['classes']))
        x, y = buffers['train']
        val_x, val_y = buffers['val']
        assert np.array_equal(np.unique(y), np.arange(len(plan['classes'])))
        records = []
        ps = []
        for name in MEMBERS:
            progress('fitting_voting_member', member=name, completed_members=len(records))
            model_path = OUTPUT/(name+'.joblib')
            pred_path = OUTPUT/(name+'-validation.npz')
            receipt = OUTPUT/(name+'.json')
            if receipt.exists():
                record = read_json(receipt)
                assert record['plan_sha256'] == plan_sha and sha256(model_path) == record['model_sha256'] and sha256(pred_path) == record['prediction_sha256']
                with np.load(pred_path) as saved:
                    assert np.array_equal(saved['source_id'], cohort['val']) and np.array_equal(saved['truth'], val_y)
                    p = saved['probability']
            else:
                model = build_member(plan['parameters'][name], plan['model_seed'])
                started = time.perf_counter()
                model.fit(x, y)
                elapsed = time.perf_counter() - started
                assert np.array_equal(model.classes_, np.arange(len(plan['classes'])))
                started = time.perf_counter()
                p = probabilities(model, val_x)
                infer = time.perf_counter() - started
                assert p.shape == (len(val_y), len(plan['classes'])) and np.isfinite(p).all()
                save_member(model_path, model)
                del model
                np.savez_compressed(pred_path, source_id=cohort['val'], truth=val_y, probability=p)
                record = dict(id=name, plan_sha256=plan_sha, metrics=evaluate(val_y, p, plan['classes']),
                              train_seconds=elapsed, inference_seconds=infer, model_path=str(model_path), model_sha256=sha256(model_path),
                              prediction_path=str(pred_path), prediction_sha256=sha256(pred_path))
                write_json(receipt, record)
            records.append(record)
            ps.append(p)
            print(name, 'validation Macro-F1', record['metrics']['macro_f1'], flush=True)
    p = np.average(ps, axis=0)
    path = OUTPUT/'voting-validation.npz'
    np.savez_compressed(path, source_id=cohort['val'], truth=val_y, probability=p)
    score = evaluate(val_y, p, plan['classes'])
    result = dict(passed=True, plan_sha256=plan_sha, split_scheme=plan['split_scheme'], evaluation='development_validation',
                  train_rows=len(y), validation_rows=len(val_y), preprocessor_path=str(preprocessor), preprocessor_sha256=sha256(preprocessor),
                  members=records, voting_metrics=score, prediction_path=str(path), prediction_sha256=sha256(path), finished_at=now(),
                  new_official_test_evaluations=0, sota_claim_allowed=False)
    write_json(RESEARCH/'cic_author_vote_validation_20261126.json', result)
    progress('complete', completed_members=len(records), validation_macro_f1=score['macro_f1'])
    print('Equal-probability author vote validation Macro-F1', score['macro_f1'], flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run'])
    parser.parse_args()
    try:
        run()
    except Exception as error:
        progress('failed', error=type(error).__name__ + ': ' + str(error))
        raise

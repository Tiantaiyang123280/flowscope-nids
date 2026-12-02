"""Fixed benign-only baselines on the qualified published 20% CIC-v3 protocol."""
from datetime import datetime, timezone
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import psutil
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, FULL, IPS, SEEDS
from .nf_service_density import fit_service
from .nf_cic2018_transfer import MarginalServiceBundle
from .nf_copula import CopulaBundle
from .nf_extension import NFSupportBundle, threshold_500, binary_metrics, numeric_frame
from .io import read_json, write_json, sha256
from .paths import RESEARCH

PLAN = RESEARCH / 'nf_cic2018_paper20_validate_plan.json'
FEATURES = ['PROTOCOL', 'L4_DST_PORT', 'MIN_TTL', 'MAX_TTL']
FAMILIES = ['normal_service_density', 'pair_novelty', 'service_density_without_ip', 'numeric_copula_extra_trees']


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_paper20_validate_progress.json',
               {'status': status, 'test_performance_evaluated': False, **values})
    print(status, values, flush=True)


def read_rows(indices, columns):
    table = ds.dataset(FULL / 'raw_rows.parquet', format='parquet').to_table(
        columns=['source_row'] + [c for c in columns if c != 'source_row'], filter=ds.field('source_row').isin(indices))
    frame = table.to_pandas(strings_to_categorical=True).set_index('source_row', drop=False).loc[indices].reset_index(drop=True)
    np.testing.assert_array_equal(frame.source_row, indices)
    return frame


def existing(seed, family):
    record = read_json(BENCHMARK / 'runs' / f'{family}-{seed}' / 'run.json')
    if not record:
        return None
    assert record['status'] == 'complete' and record['plan_sha256'] == sha256(PLAN)
    assert sha256(record['model_path']) == record['model_sha256'] and sha256(record['prediction_path']) == record['prediction_sha256']
    return record


def publish(seed, family, model, validation, score, fit_seconds, started_at, extra=None):
    folder = BENCHMARK / 'runs' / f'{family}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    model.threshold, _ = threshold_500(validation.Label, score)
    model.metadata = {'protocol': NAME, 'seed': seed, 'family': family, 'plan_sha256': sha256(PLAN),
                      'normal_only_fitting': True, 'training_contains_real_attacks': False}
    weights = folder / 'model.joblib'
    joblib.dump(model, weights, compress=3)
    np.testing.assert_array_equal(joblib.load(weights).anomaly_score(validation.iloc[:64]), score[:64])
    np.testing.assert_array_equal(model.anomaly_score(validation.iloc[:131].iloc[::-1]), score[:131][::-1])
    pred = pd.DataFrame({'source_row': validation.source_row.to_numpy(), 'truth': validation.Label.to_numpy(),
                         'anomaly_score': score, 'prediction': (score > model.threshold).astype(np.int8)})
    predictions = folder / 'validation_predictions.parquet'
    pred.to_parquet(predictions, index=False)
    record = {'id': f'{family}-{seed}', 'benchmark': NAME, 'status': 'complete', 'seed': seed, 'model': family,
              'role': 'fixed_transfer_primary' if family == 'normal_service_density' else 'fixed_control',
              'evaluation': 'validation', 'evaluation_rows': len(validation), 'metrics': binary_metrics(validation.Label, score, model.threshold),
              'threshold': model.threshold, 'model_path': str(weights), 'model_sha256': sha256(weights),
              'prediction_path': str(predictions), 'prediction_sha256': sha256(predictions), 'plan_sha256': sha256(PLAN),
              'train_seconds': fit_seconds, 'peak_process_rss_mb': psutil.Process().memory_info().peak_wset / 1024 ** 2,
              'peak_memory_scope': 'Worker lifetime high-water mark, including earlier shared processing.',
              'started_at': started_at, 'finished_at': datetime.now(timezone.utc).isoformat(),
              'test_performance_evaluated': False, 'sota_claim_allowed': False, **(extra or {})}
    write_json(folder / 'run.json', record)
    print(record['id'], record['metrics']['macro_f1'], record['metrics']['pr_auc_average_precision'], flush=True)
    return record


def run():
    pa.set_cpu_count(4)
    manifest = read_json(PROCESSED / 'manifest.json')
    qualified = read_json(RESEARCH / 'nf_cic2018_paper20_v2_partition_validation.json')
    assert qualified and qualified['passed'] and qualified['data_manifest_sha256'] == sha256(PROCESSED / 'manifest.json'), 'Exact upstream split/scaler verification required before model evaluation'
    plan = {'benchmark': NAME, 'seeds': SEEDS, 'project_mean_seeds': [42, 2025, 2026], 'author_default_seed': 24,
            'methods': FAMILIES, 'primary': 'normal_service_density', 'primary_features': FEATURES, 'primary_joint_surprisal_weight': .05,
            'primary_provenance': 'Identical NF-UNSW-selected recipe fixed before first full-CIC results; no subset-based feature or weight selection.',
            'normal_training': 'Newly fit from this exact subset/seed Normal training rows only. No earlier full-corpus weights reused.',
            'numeric_auxiliary_task': '50000 randomly sampled Normal training flows versus independently permuted columns from the same sample; no real attack training.',
            'numeric_estimator': {'n_estimators': 256, 'max_depth': 20, 'min_samples_leaf': 10, 'max_features': .7, 'n_jobs': 4},
            'numeric_scaler': 'Qualified fresh per-seed MinMax over all Normal training rows, evaluation clip[-10,10].',
            'threshold': 'Published500-point float32 validation min/max grid, first maximum binary Macro-F1, strict score>threshold.',
            'selection': 'All four methods/all four seeds predeclared; no early stopping or new parameter tuning. Preserve fixed transfer primary.',
            'test_rule': 'No test scoring. Separate freezing and evidence review required after validation.',
            'cross_campaign_exposure': 'Original raw corpus supported earlier full-CIC validation. Overlap counts disclosed in each split manifest; not a new unseen corpus.',
            'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'), 'partition_validation_sha256': sha256(RESEARCH / 'nf_cic2018_paper20_v2_partition_validation.json'),
            'source_sha256': {n: sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_paper20_validate.py', 'nf_service_density.py', 'nf_cic2018_transfer.py', 'nf_copula.py', 'nf_extension.py']},
            'maximum_new_auxiliary_fits': 4, 'test_performance_evaluated': False, 'sota_claim_allowed': False,
            'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at'), 'Paper20 validation plan changed'
    else:
        write_json(PLAN, plan)
    progress('reading_statistical_inputs', total=16)
    frame = pq.read_table(FULL / 'raw_rows.parquet', columns=['source_row', 'Label'] + IPS + FEATURES).to_pandas(strings_to_categorical=True)
    rows = []
    for seed in SEEDS:
        split = np.load(PROCESSED / f'split-{seed}.npz')
        statistical = [existing(seed, family) for family in FAMILIES[:3]]
        if all(statistical):
            rows.extend(statistical)
        else:
            progress('fitting_normal_statistics', seed=seed, completed=len(rows), total=16)
            started_at = datetime.now(timezone.utc).isoformat()
            started = time.perf_counter()
            train = frame.iloc[split['train_benign']]
            assert train.Label.eq(0).all()
            primary = fit_service(train, FEATURES)
            seconds = time.perf_counter() - started
            models = [('normal_service_density', primary),
                      ('pair_novelty', NFSupportBundle('pair_novelty', [], None, set(), primary.pair_counts, len(train))),
                      ('service_density_without_ip', MarginalServiceBundle(primary.feature_counts, FEATURES, len(train)))]
            validation = frame.iloc[split['validation']]
            for family, model in models:
                prior = existing(seed, family)
                rows.append(prior or publish(seed, family, model, validation, model.anomaly_score(validation), seconds, started_at,
                                              {'normal_training_rows': len(train), 'training_cost_scope': 'Shared normal count fitting; the three statistics reuse it.'}))
            del train, primary, models, validation
        prior = existing(seed, 'numeric_copula_extra_trees')
        if prior:
            rows.append(prior)
            continue
        progress('fitting_numeric_control', seed=seed, completed=len(rows), total=16)
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        rng = np.random.default_rng(seed)
        chosen = rng.choice(split['train_benign'], size=50000, replace=False)
        sample = read_rows(chosen, manifest['edge_numeric_features'])
        assert frame.iloc[chosen].Label.eq(0).all()
        scaler = joblib.load(PROCESSED / f'scaler-{seed}.joblib')
        normal = scaler.transform(numeric_frame(sample, manifest['edge_numeric_features'])).astype(np.float32)
        synthetic = np.column_stack([rng.permutation(normal[:, j]) for j in range(normal.shape[1])])
        estimator = ExtraTreesClassifier(**plan['numeric_estimator'], random_state=seed)
        with threadpool_limits(limits=4):
            estimator.fit(np.r_[normal, synthetic], np.r_[np.zeros(len(normal), dtype=np.int8), np.ones(len(normal), dtype=np.int8)])
        seconds = time.perf_counter() - started
        model = CopulaBundle(estimator, manifest['edge_numeric_features'], scaler)
        progress('scoring_numeric_validation', seed=seed, completed=len(rows), total=16)
        validation = read_rows(split['validation'], ['Label'] + manifest['edge_numeric_features'])
        rows.append(publish(seed, 'numeric_copula_extra_trees', model, validation, model.anomaly_score(validation), seconds, started_at,
                            {'normal_training_sample_rows': len(chosen), 'normal_training_total_rows': len(split['train_benign'])}))
        np.savez_compressed(BENCHMARK / 'runs' / f'numeric_copula_extra_trees-{seed}' / 'training_sample.npz', source_row=chosen)
        del sample, normal, synthetic, estimator, model, validation
    primary = [r for r in rows if r['model'] == 'normal_service_density' and r['seed'] in [42, 2025, 2026]]
    values = [r['metrics']['macro_f1'] for r in primary]
    result = {'benchmark': NAME, 'status': 'complete', 'validation_models': len(rows), 'primary_family': 'normal_service_density',
              'primary_project_seed_macro_f1': {r['seed']: r['metrics']['macro_f1'] for r in primary},
              'primary_project_mean_macro_f1': float(np.mean(values)), 'primary_project_sample_std_macro_f1': float(np.std(values, ddof=1)),
              'author_default_seed24_primary_macro_f1': next(r['metrics']['macro_f1'] for r in rows if r['model'] == 'normal_service_density' and r['seed'] == 24),
              'plan_sha256': sha256(PLAN), 'run_ids': [r['id'] for r in rows], 'test_performance_evaluated': False, 'sota_claim_allowed': False}
    write_json(RESEARCH / 'nf_cic2018_paper20_validation.json', result)
    progress('complete', **{k: v for k, v in result.items() if k not in ['status', 'test_performance_evaluated']})
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_paper20_validate import run
    run()

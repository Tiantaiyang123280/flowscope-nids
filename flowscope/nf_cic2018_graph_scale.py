"""Finite benign sample-scale challenge, preserving the qualified CIC20 split."""
from datetime import datetime, timezone
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psutil
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_cic2018_paper20_prepare import NAME, FULL, PROCESSED, BENCHMARK, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_graph_challenge import endpoint_codes
from .nf_cic2018_graph_moments import GraphMomentsBundle
from .nf_cic2018_rank_calibration import RankFusionBundle, empirical_percentile
from .nf_extension import binary_metrics, threshold_500
from .io import read_json, write_json, sha256
from .paths import RESEARCH

PLAN = RESEARCH/'nf_cic2018_graph_scale_plan.json'
STUDY = BENCHMARK/'graph_scale'
SIZES = [125000, 250000]
RECIPES = [('raw', .1), ('raw', .2), ('raw', .35), ('raw', .5),
           ('percentile', 0.), ('percentile', .1), ('percentile', .2), ('percentile', .35)]


def progress(phase, **extra):
    write_json(RESEARCH/'nf_cic2018_graph_scale_progress.json', {'status': phase, 'new_test_evaluations': 0, **extra})
    print(phase, extra, flush=True)


def train(seed, sample_size):
    folder = STUDY/f'graph-n{sample_size}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    old = read_json(folder/'graph.json')
    if old:
        assert old['plan_sha256'] == sha256(PLAN) and old['model_sha256'] == sha256(old['model_path'])
        assert old['training_sample_sha256'] == sha256(folder/'training_sample.npz')
        return old
    names = read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    split = np.load(PROCESSED/f'split-{seed}.npz')
    train_ids = split['train_benign']
    bank_folder = BENCHMARK/'graph_moments'/f'bank-{seed}'
    bank_receipt = read_json(bank_folder/'bank.json')
    assert sha256(bank_folder/'bank.npz') == bank_receipt['bank_sha256']
    bank = np.load(bank_folder/'bank.npz')
    progress('reading_normal_training_topology', seed=seed, sample_size=sample_size)
    metadata = pq.read_table(FULL/'raw_rows.parquet', columns=['source_row', 'Label']+IPS).to_pandas(strings_to_categorical=True)
    assert metadata.iloc[train_ids].Label.eq(0).all()
    src, dst, nodes = endpoint_codes(metadata.iloc[train_ids])
    assert nodes == len(bank['training_profiles'])
    old_chosen = np.random.default_rng(seed).choice(len(train_ids), size=50000, replace=False)
    np.testing.assert_array_equal(bank['training_src'], src[old_chosen])
    np.testing.assert_array_equal(bank['training_dst'], dst[old_chosen])
    del metadata
    rng = np.random.default_rng(seed)
    positions = rng.choice(len(train_ids), size=sample_size, replace=False)
    source_rows = train_ids[positions]
    assert not np.intersect1d(source_rows, np.r_[split['validation'], split['test']]).size
    sampled = read_rows(source_rows, ['Label']+names)
    assert sampled.Label.eq(0).all()
    scaler = joblib.load(PROCESSED/f'scaler-{seed}.joblib')
    x = np.clip(scaler.transform(sampled[names]), -10, 10).astype(np.float32)
    profiles = bank['training_profiles'][:, :2*len(names)]
    positive = np.c_[profiles[src[positions]], profiles[dst[positions]], x].astype(np.float32)
    del sampled, src, dst, x, profiles
    corrupted = positive.copy()
    permutations = {}
    for k, (lo, hi) in enumerate([(0, 98), (98, 196), (196, 245)]):
        permutation = rng.permutation(sample_size)
        permutations[f'permutation{k}'] = permutation
        corrupted[:, lo:hi] = positive[permutation, lo:hi]
    sample_path = folder/'training_sample.npz'
    np.savez_compressed(sample_path, source_row=source_rows, training_position=positions, **permutations)
    progress('fitting_normal_corruption_classifier', seed=seed, sample_size=sample_size, features=245)
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    estimator = ExtraTreesClassifier(n_estimators=256, max_depth=20, min_samples_leaf=10, max_features=.7, n_jobs=4, random_state=seed)
    with threadpool_limits(limits=4):
        estimator.fit(np.r_[positive, corrupted], np.r_[np.zeros(sample_size, dtype=np.int8), np.ones(sample_size, dtype=np.int8)])
    seconds = time.perf_counter()-started
    del positive, corrupted
    graph = GraphMomentsBundle(estimator, names, scaler, 'mean_flow')
    graph.metadata = {'protocol': NAME, 'seed': seed, 'normal_training_sample_rows': sample_size,
                      'plan_sha256': sha256(PLAN), 'persistent_ip_lookup': False}
    weights = folder/'graph.joblib'
    joblib.dump(graph, weights, compress=3)
    record = {'seed': seed, 'sample_size': sample_size, 'plan_sha256': sha256(PLAN),
              'training_sample_sha256': sha256(sample_path), 'bank_sha256': bank_receipt['bank_sha256'],
              'model_path': str(weights), 'model_sha256': sha256(weights), 'train_seconds': seconds,
              'peak_worker_rss_mb': psutil.Process().memory_info().peak_wset/1024**2,
              'peak_memory_scope': 'Process lifetime including previous scale fits.',
              'started_at': started_at, 'finished_at': datetime.now(timezone.utc).isoformat(), 'new_test_evaluations': 0}
    write_json(folder/'graph.json', record)
    return record


def evaluate_recipes(seed, size, recipes):
    graph_record = train(seed, size)
    graph = joblib.load(graph_record['model_path'])
    stats_record = read_json(BENCHMARK/'runs'/f'normal_service_density-{seed}'/'run.json')
    assert stats_record['model_sha256'] == sha256(stats_record['model_path'])
    assert stats_record['prediction_sha256'] == sha256(stats_record['prediction_path'])
    statistic = joblib.load(stats_record['model_path'])
    validation = read_rows(np.load(PROCESSED/f'split-{seed}.npz')['validation'], ['Label', 'Attack']+IPS+graph.numeric_features)
    progress('evaluating_whole_validation_graph', seed=seed, sample_size=size)
    graph_score = graph.anomaly_score(validation)
    stat_score = statistic.anomaly_score(validation)
    results = []
    for scale, weight in recipes:
        folder = STUDY/f'n{size}-{scale}-w{weight}-{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        old = read_json(folder/'run.json')
        if old:
            assert old['plan_sha256'] == sha256(PLAN) and old['model_sha256'] == sha256(old['model_path'])
            assert old['prediction_sha256'] == sha256(old['prediction_path'])
            results.append(old)
            continue
        gs = empirical_percentile(graph_score) if scale == 'percentile' else graph_score
        scores = np.asarray((1-weight)*gs+weight*stat_score, dtype=np.float32)
        model = RankFusionBundle(graph, statistic, scale, weight, graph.numeric_features)
        model.threshold, _ = threshold_500(validation.Label, scores)
        model.metadata = {'protocol': NAME, 'seed': seed, 'sample_size': size, 'plan_sha256': sha256(PLAN),
                          'persistent_ip_lookup': bool(weight), 'requires_whole_graph': True}
        weights = folder/'model.joblib'
        joblib.dump(model, weights, compress=3)
        pred = pd.DataFrame({'source_row': validation.source_row, 'truth': validation.Label, 'attack': validation.Attack.astype(str),
                             'anomaly_score': scores, 'prediction': (scores>model.threshold).astype(np.int8)})
        output = folder/'validation_predictions.parquet'
        pred.to_parquet(output, index=False)
        record = {'id': f'graph_scale-n{size}-{scale}-w{weight}-{seed}', 'benchmark': NAME, 'model': 'scaled_normal_graph_fusion',
                  'seed': seed, 'sample_size': size, 'graph_scale': scale, 'statistic_weight': weight,
                  'evaluation': 'validation', 'status': 'complete', 'evaluation_rows': len(validation),
                  'threshold': model.threshold, 'metrics': binary_metrics(validation.Label, scores, model.threshold),
                  'model_path': str(weights), 'model_sha256': sha256(weights), 'prediction_path': str(output), 'prediction_sha256': sha256(output),
                  'graph_source': graph_record, 'statistics_source_model_sha256': stats_record['model_sha256'],
                  'plan_sha256': sha256(PLAN), 'finished_at': datetime.now(timezone.utc).isoformat(), 'new_test_evaluations': 0, 'sota_claim_allowed': False}
        write_json(folder/'run.json', record)
        print(record['id'], record['metrics']['macro_f1'], record['metrics']['pr_auc_average_precision'], flush=True)
        results.append(record)
    return results


def run():
    pa.set_cpu_count(4)
    plan = {'benchmark': NAME, 'study': 'post-first-test-benign-graph-sample-scale-v1', 'screening_seed': 42,
            'normal_sample_sizes': SIZES, 'recipes_per_graph': [list(r) for r in RECIPES],
            'training': 'Per-seed Normal role only; uniformly sample withoutreplacement. Reuse independently verified full-training graph profiles and train-only scaler; original rows versus independent endpoint/flow block permutations.',
            'estimator': {'n_estimators': 256, 'max_depth': 20, 'min_samples_leaf': 10, 'max_features': .7, 'n_jobs': 4},
            'maximum_auxiliary_model_fits': 5, 'maximum_development_recipes': 19,
            'selection': 'Maximum seed42validationMacro-F1 thenAP among2sizes*8recipes; freeze size/scale/weight before confirming2025/2026/24.',
            'main_freeze_gate': 'Project3seed mean>=original fusionvalidationmean+.001; every matching seed gain>=-.0005. Noautomatic test evaluation.',
            'resource_budget': 'Four estimator threads, guard22GiB and8hours; max5auxiliary fits. This is ExtraTrees, not a reset of any30trial boosting budget.',
            'prior_test_rounds': 1, 'prior_test_metric_records': 14,
            'prior_test_exposure': 'Prior scores motivated scale study; all fitting and selection in this study reads training/validation only.',
            'data_manifest_sha256': sha256(PROCESSED/'manifest.json'),
            'bank_verification_sha256': sha256(RESEARCH/'nf_cic2018_graph_models_validation.json'),
            'source_sha256': sha256(Path(__file__)),
            'dependencies_sha256': {n: sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_rank_calibration.py', 'nf_cic2018_graph_moments.py', 'nf_cic2018_graph_challenge.py']},
            'declared_at': datetime.now(timezone.utc).isoformat(), 'new_test_evaluations': 0, 'sota_claim_allowed': False}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at')
    else:
        write_json(PLAN, plan)
    assert read_json(RESEARCH/'nf_cic2018_graph_models_validation.json')['passed']
    rows = []
    for size in SIZES:
        rows.extend(evaluate_recipes(42, size, RECIPES))
    chosen = max(rows, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
    selected = {k: chosen[k] for k in ['sample_size', 'graph_scale', 'statistic_weight', 'id']}
    write_json(STUDY/'selection.json', {**selected, 'plan_sha256': sha256(PLAN)})
    for seed in [2025, 2026, 24]:
        rows.extend(evaluate_recipes(seed, selected['sample_size'], [(selected['graph_scale'], selected['statistic_weight'])]))
    project = [r for r in rows if r['seed'] in [42, 2025, 2026] and all(r[k] == selected[k] for k in ['sample_size', 'graph_scale', 'statistic_weight'])]
    values = [r['metrics']['macro_f1'] for r in project]
    baseline = {seed: read_json(BENCHMARK/'graph_fusion'/f'w0.2-{seed}'/'run.json')['metrics']['macro_f1'] for seed in [42, 2025, 2026]}
    gains = [r['metrics']['macro_f1']-baseline[r['seed']] for r in project]
    assert len(rows) == 19 and len(project) == 3
    result = {'status': 'complete', 'selected_recipe': selected, 'validation_recipes': len(rows),
              'project_mean_macro_f1': float(np.mean(values)), 'project_sample_std_macro_f1': float(np.std(values, ddof=1)),
              'freeze_eligible': min(gains)>=-.0005 and np.mean(values)>=np.mean(list(baseline.values()))+.001,
              'run_ids': [r['id'] for r in rows], 'plan_sha256': sha256(PLAN), 'new_test_evaluations': 0, 'sota_claim_allowed': False}
    write_json(RESEARCH/'nf_cic2018_graph_scale_validation.json', result)
    progress('complete', **{k: v for k, v in result.items() if k != 'status'})
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_graph_scale import run
    run()

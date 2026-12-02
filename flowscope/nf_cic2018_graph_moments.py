"""Mean/std/degree graph statistics with benign-only endpoint corruption learning."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from .nf_cic2018_graph_challenge import endpoint_codes, add_context
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, FULL, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_extension import threshold_500, binary_metrics
from .io import read_json, write_json, sha256
from .paths import RESEARCH

PLAN = RESEARCH / 'nf_cic2018_graph_moments_plan.json'
STUDY = BENCHMARK / 'graph_moments'


def finish_profiles(total, squares, counts, edge_count):
    d = total.shape[1] // 2
    mean = total.copy()
    second = squares.copy()
    for k in range(2):
        denominator = np.maximum(counts[:, k], 1)[:, None]
        mean[:, k*d:(k+1)*d] /= denominator
        second[:, k*d:(k+1)*d] /= denominator
    deviation = np.sqrt(np.maximum(second - mean ** 2, 0))
    degree = np.log1p(1000000 * counts / max(edge_count, 1))
    return np.column_stack([mean, deviation, degree]).astype(np.float32)


def graph_profiles(src, dst, x, nodes):
    total = np.zeros((nodes, 2 * x.shape[1]), dtype=np.float64)
    squares = np.zeros_like(total)
    add_context(total, src, dst, x)
    add_context(squares, src, dst, x.astype(np.float64) ** 2)
    counts = np.column_stack([np.bincount(src, minlength=nodes), np.bincount(dst, minlength=nodes)])
    return finish_profiles(total, squares, counts, len(x))


def representation(profiles, src, dst, x, kind):
    selected = profiles[:, :2*x.shape[1]] if kind == 'mean_flow' else profiles
    return np.column_stack([selected[src], selected[dst], x]).astype(np.float32)


@dataclass
class GraphMomentsBundle:
    estimator: object
    numeric_features: list
    scaler: object
    representation: str
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        missing = [c for c in self.numeric_features + IPS if c not in frame]
        if missing:
            raise ValueError('缺少模型要求的特征列：' + ', '.join(missing))
        if len(frame) == 0:
            raise ValueError('图推理需要非空完整流量数据')
        src, dst, nodes = endpoint_codes(frame)
        x = np.clip(self.scaler.transform(frame[self.numeric_features]), -10, 10).astype(np.float32)
        profiles = graph_profiles(src, dst, x, nodes)
        scores = np.empty(len(frame), dtype=np.float32)
        with threadpool_limits(limits=4):
            for start in range(0, len(frame), 50000):
                sl = slice(start, start+50000)
                scores[sl] = self.estimator.predict_proba(representation(profiles, src[sl], dst[sl], x[sl], self.representation))[:, 1]
        return scores


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_graph_moments_progress.json', {'status': status, 'test_performance_evaluated': False, **values})
    print(status, values, flush=True)


def bank(seed):
    folder = STUDY / f'bank-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'bank.npz'
    old = read_json(folder / 'bank.json')
    if old:
        assert old['plan_sha256'] == sha256(PLAN) and old['bank_sha256'] == sha256(path)
        return np.load(path), old
    started = time.perf_counter()
    manifest = read_json(PROCESSED / 'manifest.json')
    names = manifest['edge_numeric_features']
    split = np.load(PROCESSED / f'split-{seed}.npz')
    train, val = split['train_benign'], split['validation']
    scaler = joblib.load(PROCESSED / f'scaler-{seed}.joblib')
    progress('building_partition_topology', seed=seed)
    metadata = pq.read_table(FULL / 'raw_rows.parquet', columns=['source_row', 'Label', 'Attack'] + IPS).to_pandas(strings_to_categorical=True)
    assert metadata.iloc[train].Label.eq(0).all()
    contexts = []
    total_rows = manifest['raw_corpus_rows']
    lookups = []
    for indices in [train, val]:
        src, dst, nodes = endpoint_codes(metadata.iloc[indices])
        contexts.append({'src': src, 'dst': dst, 'nodes': nodes,
                         'counts': np.column_stack([np.bincount(src, minlength=nodes), np.bincount(dst, minlength=nodes)]),
                         'sum': np.zeros((nodes, 2*len(names)), dtype=np.float64),
                         'square': np.zeros((nodes, 2*len(names)), dtype=np.float64)})
        lookup = np.full(total_rows, -1, dtype=np.int32)
        lookup[indices] = np.arange(len(indices), dtype=np.int32)
        lookups.append(lookup)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(train), size=50000, replace=False)
    sample_rows = train[chosen]
    sample_lookup = np.full(total_rows, -1, dtype=np.int32)
    sample_lookup[sample_rows] = np.arange(len(chosen), dtype=np.int32)
    sample_x = np.empty((len(chosen), len(names)), dtype=np.float32)
    val_x = np.empty((len(val), len(names)), dtype=np.float32)
    truth = metadata.iloc[val].Label.to_numpy()
    attacks = metadata.iloc[val].Attack.to_numpy(dtype=str)
    del metadata
    progress('aggregating_partition_moments', seed=seed)
    for batch in pq.ParquetFile(FULL / 'raw_rows.parquet').iter_batches(batch_size=200000, columns=['source_row'] + names):
        chunk = batch.to_pandas()
        rows = chunk.source_row.to_numpy()
        keep = (lookups[0][rows] >= 0) | (lookups[1][rows] >= 0)
        if not keep.any():
            continue
        rows = rows[keep]
        x = np.clip(scaler.transform(chunk.loc[keep, names]), -10, 10).astype(np.float32)
        for context, lookup in zip(contexts, lookups):
            positions = lookup[rows]
            selected = positions >= 0
            p = positions[selected]
            if selected.any():
                add_context(context['sum'], context['src'][p], context['dst'][p], x[selected])
                add_context(context['square'], context['src'][p], context['dst'][p], x[selected].astype(np.float64) ** 2)
        p = sample_lookup[rows]
        selected = p >= 0
        sample_x[p[selected]] = x[selected]
        p = lookups[1][rows]
        selected = p >= 0
        val_x[p[selected]] = x[selected]
    profiles = [finish_profiles(c['sum'], c['square'], c['counts'], len(ix)) for c, ix in zip(contexts, [train, val])]
    values = {'training_profiles': profiles[0], 'validation_profiles': profiles[1],
              'training_src': contexts[0]['src'][chosen], 'training_dst': contexts[0]['dst'][chosen],
              'validation_src': contexts[1]['src'], 'validation_dst': contexts[1]['dst'],
              'sample_x': sample_x, 'validation_x': val_x, 'training_sample_source_rows': sample_rows,
              'validation_source_rows': val, 'truth': truth, 'attack': attacks}
    for k in range(3):
        values[f'corruption_permutation{k}'] = rng.permutation(len(chosen))
    np.savez_compressed(path, **values)
    receipt = {'seed': seed, 'plan_sha256': sha256(PLAN), 'bank_sha256': sha256(path),
               'normal_training_rows': len(train), 'sampled_normal_training_rows': len(chosen), 'validation_rows': len(val),
               'training_nodes': contexts[0]['nodes'], 'validation_nodes': contexts[1]['nodes'], 'bank_seconds': time.perf_counter() - started}
    write_json(folder / 'bank.json', receipt)
    return np.load(path), receipt


def fit(seed, kind):
    folder = STUDY / f'{kind}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    old = read_json(folder / 'run.json')
    if old:
        assert old['plan_sha256'] == sha256(PLAN) and old['model_sha256'] == sha256(old['model_path']) and old['prediction_sha256'] == sha256(old['prediction_path'])
        return old
    data, receipt = bank(seed)
    manifest = read_json(PROCESSED / 'manifest.json')
    positive = representation(data['training_profiles'], data['training_src'], data['training_dst'], data['sample_x'], kind)
    corrupted = positive.copy()
    width = (positive.shape[1] - len(manifest['edge_numeric_features'])) // 2
    for k, (lo, hi) in enumerate([(0, width), (width, 2*width), (2*width, positive.shape[1])]):
        corrupted[:, lo:hi] = positive[data[f'corruption_permutation{k}'], lo:hi]
    progress('fitting_graph_auxiliary_classifier', seed=seed, representation=kind, feature_count=positive.shape[1])
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    estimator = ExtraTreesClassifier(n_estimators=256, max_depth=20, min_samples_leaf=10, max_features=.7, n_jobs=4, random_state=seed)
    with threadpool_limits(limits=4):
        estimator.fit(np.r_[positive, corrupted], np.r_[np.zeros(len(positive), dtype=np.int8), np.ones(len(positive), dtype=np.int8)])
    seconds = time.perf_counter() - started
    model = GraphMomentsBundle(estimator, manifest['edge_numeric_features'], joblib.load(PROCESSED / f'scaler-{seed}.joblib'), kind)
    expected = np.empty(len(data['truth']), dtype=np.float32)
    with threadpool_limits(limits=4):
        for start in range(0, len(expected), 50000):
            sl = slice(start, start+50000)
            expected[sl] = estimator.predict_proba(representation(data['validation_profiles'], data['validation_src'][sl], data['validation_dst'][sl], data['validation_x'][sl], kind))[:, 1]
    model.threshold, _ = threshold_500(data['truth'], expected)
    model.metadata = {'protocol': NAME, 'seed': seed, 'plan_sha256': sha256(PLAN), 'persistent_ip_lookup': False,
                      'score_semantics': 'Normal-endpoint/flow corruption score; requires whole graph; not calibrated attack probability.'}
    weights = folder / 'model.joblib'
    joblib.dump(model, weights, compress=3)
    progress('verifying_cold_whole_graph_inference', seed=seed, representation=kind)
    frame = read_rows(data['validation_source_rows'], IPS + manifest['edge_numeric_features'])
    actual = joblib.load(weights).anomaly_score(frame)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(actual > model.threshold, expected > model.threshold)
    small = frame.iloc[:256].copy()
    first = model.anomaly_score(small)
    np.testing.assert_allclose(model.anomaly_score(small.iloc[::-1]), first[::-1], atol=2e-6, rtol=0)
    hosts = pd.unique(pd.concat([small[c].astype(str) for c in IPS]))
    mapping = {h: f'renamed-{i}' for i, h in enumerate(hosts)}
    for c in IPS:
        small[c] = small[c].astype(str).map(mapping)
    np.testing.assert_allclose(model.anomaly_score(small), first, atol=2e-6, rtol=0)
    pred = pd.DataFrame({'source_row': data['validation_source_rows'], 'truth': data['truth'], 'attack': data['attack'],
                         'anomaly_score': actual, 'prediction': (actual > model.threshold).astype(np.int8)})
    predictions = folder / 'validation_predictions.parquet'
    pred.to_parquet(predictions, index=False)
    attack_rates = [{'attack': c, 'support': int((pred.attack == c).sum()),
                     'detected_fraction': float(pred.loc[pred.attack == c, 'prediction'].mean())} for c in sorted(pred.attack.unique())]
    record = {'id': f'graph_moments-{kind}-{seed}', 'benchmark': NAME, 'model': 'graph_endpoint_corruption', 'representation': kind,
              'seed': seed, 'evaluation': 'validation', 'status': 'complete', 'metrics': binary_metrics(pred.truth, actual, model.threshold),
              'per_attack_detection': attack_rates, 'threshold': model.threshold, 'feature_count': positive.shape[1], 'raw_required_fields': IPS + manifest['edge_numeric_features'],
              'normal_training_rows': receipt['normal_training_rows'], 'normal_training_sample_rows': len(positive), 'evaluation_rows': len(pred),
              'train_seconds': seconds, 'shared_bank_seconds': receipt['bank_seconds'], 'cold_full_graph_prediction_max_abs_difference': float(np.max(np.abs(actual - expected))),
              'cold_whole_graph_verified': True, 'small_graph_permutation_and_host_rename_verified': True,
              'model_path': str(weights), 'model_sha256': sha256(weights), 'prediction_path': str(predictions), 'prediction_sha256': sha256(predictions),
              'plan_sha256': sha256(PLAN), 'started_at': started_at, 'finished_at': datetime.now(timezone.utc).isoformat(),
              'test_performance_evaluated': False, 'sota_claim_allowed': False}
    write_json(folder / 'run.json', record)
    print(record['id'], record['metrics']['macro_f1'], record['metrics']['pr_auc_average_precision'], flush=True)
    return record


def run():
    pa.set_cpu_count(4)
    manifest = read_json(PROCESSED / 'manifest.json')
    assert read_json(RESEARCH / 'nf_cic2018_paper20_v2_partition_validation.json')['passed']
    plan = {'benchmark': NAME, 'screening_seed': 42, 'representations': ['mean_flow', 'moments_degree_flow'],
            'reference': 'https://proceedings.neurips.cc/paper_files/paper/2020/file/99cad265a1768cc2dd013f0e740300ae-Paper.pdf',
            'method_scope': 'Project graph-statistic learner inspired by multiple aggregators; not an implementation of the complete learnedPNA architecture.',
            'profiles': 'Separate Normal-train and unlabeled-validation graphs; incoming/outgoing49means,49standard deviations,log1p(degree per million partition edges).',
            'layout': 'Mean baseline245features; moments/degree445features. Source profile, destination profile and own49numeric flow attributes.',
            'training': 'Same50000Normal sample and same3block permutations for both variants. Target0originalNormal, target1independently permuted endpoint/flow blocks. No real attack fitting.',
            'estimator': {'n_estimators': 256, 'max_depth': 20, 'min_samples_leaf': 10, 'max_features': .7, 'n_jobs': 4},
            'scaler': 'Previously independently verified per-seed all-Normal training MinMax; evaluation clip[-10,10].',
            'threshold': 'Fixed published500float32 min/max grid on validation only.',
            'screening_gate': 'Highest seed42representation>=.9724100200529571 (released checkpoint reference+.002); otherwise stop.',
            'confirmation_seeds': [2025, 2026, 24], 'maximum_auxiliary_fits': 5,
            'freeze_eligibility': 'Selected representation project3seed mean>=.9724100200529571 and each project seed>=.97; separate plan/verification required for test.',
            'cross_campaign_exposure': 'Raw corpus already had full-CIC development; overlaps disclosed. All weights newly fit on exact20%subset roles.',
            'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'), 'reference_result_sha256': sha256(RESEARCH / 'nf_cic2018_paper20_reference_validation.json'),
            'source_sha256': sha256(Path(__file__)), 'aggregation_helper_sha256': sha256(Path(__file__).with_name('nf_cic2018_graph_challenge.py')),
            'test_performance_evaluated': False, 'sota_claim_allowed': False, 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at'), 'Graph-moments study changed'
    else:
        write_json(PLAN, plan)
    rows = [fit(42, kind) for kind in plan['representations']]
    best = max(rows, key=lambda r: r['metrics']['macro_f1'])
    passed = best['metrics']['macro_f1'] >= .9724100200529571
    result = {'status': 'complete', 'screening_passed': passed, 'best_seed42_macro_f1': best['metrics']['macro_f1'],
              'eligible_for_test_freeze': False, 'plan_sha256': sha256(PLAN), 'test_performance_evaluated': False}
    if passed:
        result['selected_representation'] = best['representation']
        rows.extend(fit(seed, best['representation']) for seed in plan['confirmation_seeds'])
        project = [r['metrics']['macro_f1'] for r in rows if r['representation'] == best['representation'] and r['seed'] in [42, 2025, 2026]]
        result['project_mean_macro_f1'] = float(np.mean(project))
        result['project_sample_std_macro_f1'] = float(np.std(project, ddof=1))
        result['eligible_for_test_freeze'] = min(project) >= .97 and np.mean(project) >= .9724100200529571
    result['runs'] = [{k: r[k] for k in ['id', 'seed', 'representation', 'metrics']} for r in rows]
    write_json(RESEARCH / 'nf_cic2018_graph_moments_validation.json', result)
    progress('complete', screening_passed=passed, eligible_for_test_freeze=result['eligible_for_test_freeze'])
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_graph_moments import run
    run()

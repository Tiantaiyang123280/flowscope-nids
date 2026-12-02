"""Finite normal-only Isolation Forest challenger on the audited CIC20 roles."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from joblib import parallel_backend
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_graph_moments import representation, graph_profiles
from .nf_cic2018_graph_challenge import endpoint_codes
from .nf_cic2018_dns_density import component, load_component
from .nf_cic2018_rank_calibration import empirical_percentile
from .nf_extension import threshold_500, binary_metrics
from .paths import RESEARCH
from .io import read_json, write_json, sha256

PLAN = RESEARCH / 'nf_cic2018_isolation_plan.json'
STUDY = BENCHMARK / 'isolation'
KINDS = ['raw', 'mean_flow']
WEIGHTS = [.01, .025, .05, .1, .2]
PARAMETERS = dict(n_estimators=256, max_samples=8192, max_features=1., bootstrap=False, contamination='auto', n_jobs=4)


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_isolation_progress.json', {'status': status, 'new_test_evaluations': 0, **values})
    print(status, values, flush=True)


def isolation_scores(estimator, x):
    with threadpool_limits(limits=4), parallel_backend('threading', n_jobs=4):
        return np.asarray(-estimator.score_samples(x), dtype=np.float32)


@dataclass
class NormalIsolationBundle:
    estimator: object
    scaler: object
    numeric_features: list
    representation: str
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        x = np.clip(self.scaler.transform(frame[self.numeric_features]), -10, 10).astype(np.float32)
        if self.representation != 'raw':
            src, dst, nodes = endpoint_codes(frame)
            x = representation(graph_profiles(src, dst, x, nodes), src, dst, x, 'mean_flow')
        return isolation_scores(self.estimator, x)


@dataclass
class IsolationFusion:
    base_reference: dict
    isolation_reference: dict
    weight: float
    numeric_features: list
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        base = load_component(self.base_reference).anomaly_score(frame)
        aux = empirical_percentile(load_component(self.isolation_reference).anomaly_score(frame))
        return np.asarray((1 - self.weight) * base + self.weight * aux, dtype=np.float32)


def fit(seed, kind):
    folder = STUDY / f'aux-{kind}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    old = read_json(folder / 'training.json')
    if old:
        assert old['plan_sha256'] == sha256(PLAN) and old['model_sha256'] == sha256(old['model_path'])
        return old
    source = BENCHMARK / 'graph_moments' / f'bank-{seed}'
    receipt = read_json(source / 'bank.json')
    assert sha256(source / 'bank.npz') == receipt['bank_sha256']
    data = np.load(source / 'bank.npz')
    split = np.load(PROCESSED / f'split-{seed}.npz')
    sample = split['train_benign'][np.random.default_rng(seed).choice(len(split['train_benign']), size=50000, replace=False)]
    np.testing.assert_array_equal(data['training_sample_source_rows'], sample)
    assert not np.intersect1d(sample, np.r_[split['validation'], split['test']]).size
    labels = read_rows(sample, ['Label'])
    assert labels.Label.eq(0).all()
    x = data['sample_x'] if kind == 'raw' else representation(data['training_profiles'], data['training_src'], data['training_dst'], data['sample_x'], 'mean_flow')
    progress('fitting_normal_isolation_forest', seed=seed, representation=kind, features=x.shape[1])
    estimator = IsolationForest(**PARAMETERS, random_state=seed)
    started = time.perf_counter()
    with threadpool_limits(limits=4):
        estimator.fit(x)
    seconds = time.perf_counter() - started
    names = read_json(PROCESSED / 'manifest.json')['edge_numeric_features']
    bundle = NormalIsolationBundle(estimator, joblib.load(PROCESSED / f'scaler-{seed}.joblib'), names, kind)
    bundle.metadata = {'protocol': NAME, 'seed': seed, 'training_role': 'train_benign', 'normal_training_rows': 50000,
                       'plan_sha256': sha256(PLAN), 'score_semantics': 'Negative IsolationForest score_samples; not attack probability.'}
    path = folder / 'isolation.joblib'
    joblib.dump(bundle, path, compress=3)
    sample_path = folder / 'training_sample.npz'
    np.savez_compressed(sample_path, source_row=sample)
    record = {'seed': seed, 'representation': kind, 'normal_rows': len(sample), 'features': x.shape[1], 'fit_seconds': seconds,
              'model_path': str(path), 'model_sha256': sha256(path), 'training_sample_sha256': sha256(sample_path),
              'split_sha256': sha256(PROCESSED / f'split-{seed}.npz'), 'bank_sha256': receipt['bank_sha256'],
              'plan_sha256': sha256(PLAN), 'new_test_evaluations': 0, 'finished_at': datetime.now(timezone.utc).isoformat()}
    write_json(folder / 'training.json', record)
    return record


def evaluate(seed, kind, weights, standalone):
    training = fit(seed, kind)
    model = joblib.load(training['model_path'])
    names = model.numeric_features
    frame = read_rows(np.load(PROCESSED / f'split-{seed}.npz')['validation'], ['Label', 'Attack'] + IPS + names)
    progress('scoring_isolation_validation', seed=seed, representation=kind)
    # Bank scoring and complete raw-file inference are separately compared below.
    data = np.load(BENCHMARK / 'graph_moments' / f'bank-{seed}' / 'bank.npz')
    np.testing.assert_array_equal(data['validation_source_rows'], frame.source_row)
    x = data['validation_x'] if kind == 'raw' else representation(data['validation_profiles'], data['validation_src'], data['validation_dst'], data['validation_x'], 'mean_flow')
    auxiliary = isolation_scores(model.estimator, x)
    percentile = empirical_percentile(auxiliary)
    prior = read_json(BENCHMARK / 'copula_fusion' / f'expanded-percentile-w0.2-{seed}' / 'run.json')
    assert sha256(prior['model_path']) == prior['model_sha256'] and sha256(prior['prediction_path']) == prior['prediction_sha256']
    base = pd.read_parquet(prior['prediction_path'])
    np.testing.assert_array_equal(base.source_row, frame.source_row)
    rows = []
    for weight in ([None] if standalone else []) + list(weights):
        tag = 'standalone' if weight is None else f'w{weight}'
        folder = STUDY / f'{kind}-{tag}-{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        old = read_json(folder / 'run.json')
        if old:
            assert old['plan_sha256'] == sha256(PLAN) and old['model_sha256'] == sha256(old['model_path']) and old['prediction_sha256'] == sha256(old['prediction_path'])
            rows.append(old)
            continue
        scores = auxiliary if weight is None else np.asarray((1 - weight) * base.anomaly_score.to_numpy() + weight * percentile, dtype=np.float32)
        bundle = model if weight is None else IsolationFusion(component(prior['model_path']), component(training['model_path']), weight, names)
        bundle.threshold = threshold_500(frame.Label, scores)[0]
        bundle.metadata = {**bundle.metadata, 'seed': seed, 'plan_sha256': sha256(PLAN), 'evaluation': 'validation'}
        path = folder / 'model.joblib'
        joblib.dump(bundle, path, compress=3)
        predicted = (scores > bundle.threshold).astype(np.int8)
        output = folder / 'validation_predictions.parquet'
        pd.DataFrame({'source_row': frame.source_row, 'truth': frame.Label, 'attack': frame.Attack.astype(str),
                      'anomaly_score': scores, 'prediction': predicted}).to_parquet(output, index=False)
        components = {} if weight is None else {'base': bundle.base_reference, 'isolation': bundle.isolation_reference}
        write_json(folder / 'components.json', {'components': components, 'required_fields': IPS + names, 'classes': ['Benign', 'Attack']})
        mask = frame.Attack.astype(str).eq('Infilteration')
        assert mask.sum() == 3763
        record = {'id': f'isolation-{kind}-{tag}-{seed}', 'benchmark': NAME, 'model': 'normal_isolation' if weight is None else 'normal_isolation_fusion',
                  'seed': seed, 'representation': kind, 'isolation_weight': weight, 'evaluation': 'validation', 'status': 'complete',
                  'metrics': binary_metrics(frame.Label, scores, bundle.threshold), 'threshold': bundle.threshold, 'evaluation_rows': len(frame),
                  'infiltration_detection_fraction': float(predicted[mask].mean()), 'model_path': str(path), 'model_sha256': sha256(path),
                  'prediction_path': str(output), 'prediction_sha256': sha256(output), 'training_source': training, 'components': components,
                  'plan_sha256': sha256(PLAN), 'new_test_evaluations': 0, 'sota_claim_allowed': False, 'finished_at': datetime.now(timezone.utc).isoformat()}
        write_json(folder / 'run.json', record)
        print(record['id'], record['metrics']['macro_f1'], record['infiltration_detection_fraction'], flush=True)
        rows.append(record)
    # Once per fitted representation, check whole-file graph construction and save/load semantics.
    progress('cold_replaying_normal_isolation', seed=seed, representation=kind)
    np.testing.assert_array_equal(joblib.load(training['model_path']).anomaly_score(frame), auxiliary)
    write_json(STUDY / f'aux-{kind}-{seed}' / 'cold_replay.json', {'passed': True, 'rows': len(frame), 'model_sha256': training['model_sha256'], 'new_test_evaluations': 0})
    return rows


def run():
    pa.set_cpu_count(4)
    plan = {'benchmark': NAME, 'study': 'post-first-test-normal-only-isolation-v1', 'screening_seed': 42, 'representations': KINDS,
            'isolation_parameters': PARAMETERS, 'normal_training_rows': 50000, 'fusion_weights': WEIGHTS, 'screening_recipes': 12,
            'maximum_validation_recipes': 15, 'maximum_new_fits': 5, 'training_role': 'Audited seeded50000Normal sample from train_benign, no attack or synthetic training examples.',
            'input_protocol': '49Numeric Normal-train MinMax, clip[-10,10];245mean_flow adds separate source/destination graph profiles. No timestamp feature.',
            'score': 'Negative score_samples; fusion uses current whole-validation empirical max-rank percentile, matching previous rank-fusion semantics.',
            'base': 'Same-seed expanded graph/copula fusion frozen before this study; all earlier experimental exposure retained.',
            'selection': 'Two standalone plus ten fixed fusions on42. Select highestMacro-F1 thenAP among fusions>=base+.00025 and infiltrationrecall>=base+.03. If none stop12. Otherwise freeze kind/weight before2025/2026/24.',
            'confirmation_seeds': [2025, 2026, 24], 'project_mean_seeds': [42, 2025, 2026],
            'main_freeze_gate': 'Projectmean>=base+.0005 and originalfusion+.001; eachmatchingseedMacro-F1>=base-.0005; meaninfiltrationrecall>=base+.05 and meanAP>=base-.0005. Noautomatic test evaluation.',
            'threshold': 'Exactly500float32 min/max validation thresholds, firstmaximum binaryMacro-F1 and strictgreater.',
            'method_source': 'https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html',
            'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'), 'source_sha256': sha256(Path(__file__)),
            'dependencies_sha256': {n: sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_graph_moments.py', 'nf_cic2018_dns_density.py', 'nf_cic2018_rank_calibration.py', 'nf_extension.py']},
            'prior_test_rounds': 1, 'prior_test_metric_records': 14, 'resource_budget': 'CPU4threads,22GiB process tree,2hours; zero boosting trials.',
            'declared_at': datetime.now(timezone.utc).isoformat(), 'new_test_evaluations': 0, 'sota_claim_allowed': False}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at')
    else:
        write_json(PLAN, plan)
    rows = []
    for kind in KINDS:
        rows.extend(evaluate(42, kind, WEIGHTS, True))
    prior = read_json(BENCHMARK / 'copula_fusion/expanded-percentile-w0.2-42/run.json')
    eligible = [r for r in rows if r['isolation_weight'] is not None and r['metrics']['macro_f1'] >= prior['metrics']['macro_f1'] + .00025
                and r['infiltration_detection_fraction'] >= prior['infiltration_detection_fraction'] + .03]
    if not eligible:
        result = {'status': 'screen_rejected', 'validation_recipes': 12, 'run_ids': [r['id'] for r in rows], 'freeze_eligible': False,
                  'reason': 'NeitherNormal-onlyIsolationForest representation fusion met seed42Macro-F1 and infiltration gates.'}
    else:
        chosen = max(eligible, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
        selected = {k: chosen[k] for k in ['id', 'representation', 'isolation_weight']}
        write_json(STUDY / 'selection.json', {**selected, 'plan_sha256': sha256(PLAN)})
        for seed in [2025, 2026, 24]:
            rows.extend(evaluate(seed, chosen['representation'], [chosen['isolation_weight']], False))
        matched = [r for r in rows if r['representation'] == chosen['representation'] and r['isolation_weight'] == chosen['isolation_weight']]
        values, old_values, original, gains, recall_gains, ap_gains = [], [], [], [], [], []
        for r in matched:
            # Composite reference reload also verifies exact component hashes before inference.
            frame = read_rows(np.load(PROCESSED / f"split-{r['seed']}.npz")['validation'], IPS + read_json(PROCESSED / 'manifest.json')['edge_numeric_features'])
            np.testing.assert_array_equal(joblib.load(r['model_path']).anomaly_score(frame), pd.read_parquet(r['prediction_path']).anomaly_score)
            if r['seed'] not in [42, 2025, 2026]:
                continue
            b = read_json(BENCHMARK / 'copula_fusion' / f"expanded-percentile-w0.2-{r['seed']}" / 'run.json')
            values.append(r['metrics']['macro_f1']); old_values.append(b['metrics']['macro_f1'])
            original.append(read_json(BENCHMARK / 'graph_fusion' / f"w0.2-{r['seed']}" / 'run.json')['metrics']['macro_f1'])
            gains.append(values[-1] - old_values[-1]); recall_gains.append(r['infiltration_detection_fraction'] - b['infiltration_detection_fraction'])
            ap_gains.append(r['metrics']['pr_auc_average_precision'] - b['metrics']['pr_auc_average_precision'])
        assert len(values) == 3 and len(rows) == 15
        result = {'status': 'complete', 'selected_recipe': selected, 'validation_recipes': 15, 'run_ids': [r['id'] for r in rows],
                  'project_mean_macro_f1': float(np.mean(values)), 'project_sample_std_macro_f1': float(np.std(values, ddof=1)),
                  'matching_seed_gains': gains, 'mean_infiltration_recall_gain': float(np.mean(recall_gains)),
                  'freeze_eligible': bool(np.mean(values) >= np.mean(old_values) + .0005 and np.mean(values) >= np.mean(original) + .001
                                          and min(gains) >= -.0005 and np.mean(recall_gains) >= .05 and np.mean(ap_gains) >= -.0005)}
    result.update(plan_sha256=sha256(PLAN), new_test_evaluations=0, sota_claim_allowed=False)
    write_json(RESEARCH / 'nf_cic2018_isolation_validation.json', result)
    progress(result['status'], **{k: v for k, v in result.items() if k != 'status'})
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_isolation import run
    run()

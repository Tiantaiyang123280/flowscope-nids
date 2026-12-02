"""Finite predeclared graph/statistical fusions, followed by held-seed confirmation."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import psutil
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_extension import threshold_500, binary_metrics
from .io import read_json, write_json, sha256
from .paths import RESEARCH

PLAN = RESEARCH / 'nf_cic2018_graph_fusion_plan.json'
STUDY = BENCHMARK / 'graph_fusion'
WEIGHTS = [.025, .05, .1, .2]


@dataclass
class GraphStatFusion:
    statistic: object
    graph: object
    statistic_weight: float
    numeric_features: list
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        return np.asarray(self.statistic_weight * self.statistic.anomaly_score(frame) +
                          (1-self.statistic_weight) * self.graph.anomaly_score(frame), dtype=np.float32)


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_graph_fusion_progress.json', {'status': status, 'test_performance_evaluated': False, **values})
    print(status, values, flush=True)


def source(seed):
    path = BENCHMARK / 'graph_moments' / f'mean_flow-{seed}' / 'run.json'
    while not path.is_file():
        guard = read_json(RESEARCH / 'nf_cic2018_graph_moments_guard_progress.json', {})
        try:
            process = psutil.Process(guard['controller_pid'])
            live = process.is_running() and abs(process.create_time() - guard['controller_created_at']) < .01
        except (psutil.NoSuchProcess, KeyError):
            live = False
        if not live:
            raise RuntimeError('Required source graph model is incomplete and its controller is no longer live')
        progress('waiting_for_live_graph_source', seed=seed, source_controller_pid=guard['controller_pid'])
        time.sleep(5)
    graph = read_json(path)
    statistic = read_json(BENCHMARK / 'runs' / f'normal_service_density-{seed}' / 'run.json')
    for record in [graph, statistic]:
        assert record['status'] == 'complete'
        assert sha256(record['model_path']) == record['model_sha256'] and sha256(record['prediction_path']) == record['prediction_sha256']
    return graph, statistic


def fit(seed, weight):
    graph, statistic = source(seed)
    folder = STUDY / f'w{weight}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    old = read_json(folder / 'run.json')
    if old:
        assert old['plan_sha256'] == sha256(PLAN) and old['model_sha256'] == sha256(old['model_path']) and old['prediction_sha256'] == sha256(old['prediction_path'])
        return old
    g = pd.read_parquet(graph['prediction_path'])
    s = pd.read_parquet(statistic['prediction_path'])
    np.testing.assert_array_equal(g.source_row, s.source_row)
    np.testing.assert_array_equal(g.truth, s.truth)
    expected = np.asarray(weight*s.anomaly_score.to_numpy() + (1-weight)*g.anomaly_score.to_numpy(), dtype=np.float32)
    model = GraphStatFusion(joblib.load(statistic['model_path']), joblib.load(graph['model_path']), weight,
                            read_json(PROCESSED / 'manifest.json')['edge_numeric_features'])
    model.threshold, _ = threshold_500(g.truth, expected)
    model.metadata = {'protocol': NAME, 'seed': seed, 'plan_sha256': sha256(PLAN), 'persistent_ip_lookup': True,
                      'requires_whole_graph': True, 'score_semantics': 'Fixed convex anomaly-score fusion, not calibrated attack probability.'}
    path = folder / 'model.joblib'
    joblib.dump(model, path, compress=3)
    progress('verifying_graph_fusion', seed=seed, statistic_weight=weight)
    frame = read_rows(g.source_row.to_numpy(), IPS + model.numeric_features)
    actual = joblib.load(path).anomaly_score(frame)
    np.testing.assert_array_equal(actual, expected)
    prediction = g.assign(anomaly_score=actual, prediction=(actual > model.threshold).astype(np.int8))
    pred_path = folder / 'validation_predictions.parquet'
    prediction.to_parquet(pred_path, index=False)
    record = {'id': f'graph_stat_fusion-w{weight}-{seed}', 'benchmark': NAME, 'model': 'graph_statistical_fusion',
              'seed': seed, 'statistic_weight': weight, 'evaluation': 'validation', 'status': 'complete',
              'evaluation_rows': len(g), 'metrics': binary_metrics(g.truth, actual, model.threshold), 'threshold': model.threshold,
              'source_runs': {r['id']: {'model_sha256': r['model_sha256'], 'prediction_sha256': r['prediction_sha256']} for r in [graph, statistic]},
              'model_path': str(path), 'model_sha256': sha256(path), 'prediction_path': str(pred_path), 'prediction_sha256': sha256(pred_path),
              'plan_sha256': sha256(PLAN), 'new_model_fits': 0, 'cold_full_graph_replay_equal': True,
              'persistent_ip_lookup': True, 'finished_at': datetime.now(timezone.utc).isoformat(),
              'test_performance_evaluated': False, 'sota_claim_allowed': False}
    write_json(folder / 'run.json', record)
    print(record['id'], record['metrics']['macro_f1'], record['metrics']['pr_auc_average_precision'], flush=True)
    return record


def run():
    first, stats = source(42)
    plan = {'benchmark': NAME, 'screening_seed': 42, 'statistic_weights': WEIGHTS,
            'formula': 'w*normal_service_density+(1-w)*mean_flow_graph_score, float32; only validation500grid threshold fitting.',
            'sources': {r['id']: {'model_sha256': r['model_sha256'], 'prediction_sha256': r['prediction_sha256']} for r in [first, stats]},
            'source_family': 'Fixed mean_flow representation only; no test-based source or weight selection.',
            'new_model_fits': 0, 'maximum_development_recipes': 7, 'screening_gate': 'seed42 Macro-F1>=graph+.001 and AP>=graph-.002',
            'selection': 'Highest passing seed42Macro-F1 thenAP; freeze weight before2025/2026/24. Wait only for verified live source graph controller.',
            'confirmation_gate': 'All3projectseeds>=.97; mean gain over each matching graph mean>=.0005. Further test freeze remains separate.',
            'identity_scope': 'Fusion retains Normal IP-pair lookup through statistics; do not label it identity-invariant.',
            'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'), 'source_sha256': sha256(Path(__file__)),
            'test_performance_evaluated': False, 'sota_claim_allowed': False, 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at'), 'Graph fusion plan changed'
    else:
        write_json(PLAN, plan)
    rows = [fit(42, weight) for weight in WEIGHTS]
    eligible = [r for r in rows if r['metrics']['macro_f1'] >= first['metrics']['macro_f1'] + .001 and r['metrics']['pr_auc_average_precision'] >= first['metrics']['pr_auc_average_precision'] - .002]
    result = {'status': 'complete', 'screening_passed': bool(eligible), 'eligible_for_test_freeze': False,
              'best_seed42_macro_f1': max(r['metrics']['macro_f1'] for r in rows), 'plan_sha256': sha256(PLAN), 'test_performance_evaluated': False}
    if eligible:
        chosen = max(eligible, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
        weight = chosen['statistic_weight']
        result['selected_statistic_weight'] = weight
        write_json(STUDY / 'selection.json', {'statistic_weight': weight, 'selected_seed42_run_id': chosen['id'], 'plan_sha256': sha256(PLAN)})
        rows.extend(fit(seed, weight) for seed in [2025, 2026, 24])
        project = [r for r in rows if r['statistic_weight'] == weight and r['seed'] in [42, 2025, 2026]]
        values = [r['metrics']['macro_f1'] for r in project]
        gains = [r['metrics']['macro_f1'] - source(r['seed'])[0]['metrics']['macro_f1'] for r in project]
        result.update(project_mean_macro_f1=float(np.mean(values)), project_sample_std_macro_f1=float(np.std(values, ddof=1)),
                      project_mean_gain=float(np.mean(gains)), eligible_for_test_freeze=min(values) >= .97 and np.mean(gains) >= .0005)
    result['run_ids'] = [r['id'] for r in rows]
    write_json(RESEARCH / 'nf_cic2018_graph_fusion_validation.json', result)
    progress('complete', screening_passed=bool(eligible), eligible_for_test_freeze=result['eligible_for_test_freeze'])
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_graph_fusion import run
    run()

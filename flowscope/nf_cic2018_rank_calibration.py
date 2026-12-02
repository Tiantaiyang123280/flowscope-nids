"""Validation-only score-percentile calibration and finite fusion extension."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .nf_cic2018_paper20_prepare import NAME, BENCHMARK, PROCESSED, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_extension import binary_metrics, threshold_500
from .io import read_json, write_json, sha256
from .paths import RESEARCH

PLAN = RESEARCH / 'nf_cic2018_rank_calibration_plan.json'
STUDY = BENCHMARK / 'rank_calibration'
RECIPES = [('raw', .2), ('raw', .3), ('raw', .4), ('raw', .5),
           ('percentile', 0.), ('percentile', .1), ('percentile', .2), ('percentile', .35)]


def empirical_percentile(scores):
    values = np.asarray(scores, dtype=np.float32)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('百分位校准需要非空有限分数')
    # Empirical CDF, with identical scores receiving identical upper ranks.
    return (np.searchsorted(np.sort(values), values, side='right') / len(values)).astype(np.float32)


@dataclass
class RankFusionBundle:
    graph: object
    statistic: object
    graph_scale: str
    statistic_weight: float
    numeric_features: list
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        graph = self.graph.anomaly_score(frame)
        if self.graph_scale == 'percentile':
            graph = empirical_percentile(graph)
        w = self.statistic_weight
        if not w:
            return graph
        return np.asarray((1-w)*graph + w*self.statistic.anomaly_score(frame), dtype=np.float32)


def progress(phase, **extra):
    write_json(RESEARCH / 'nf_cic2018_rank_calibration_progress.json', {'status': phase, 'new_test_evaluations': 0, **extra})
    print(phase, extra, flush=True)


def publish(seed, scale, weight):
    folder = STUDY / f'{scale}-w{weight}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    old = read_json(folder / 'run.json')
    if old:
        assert old['plan_sha256'] == sha256(PLAN)
        assert old['model_sha256'] == sha256(old['model_path']) and old['prediction_sha256'] == sha256(old['prediction_path'])
        return old
    graph = read_json(BENCHMARK / 'graph_moments' / f'mean_flow-{seed}' / 'run.json')
    stats = read_json(BENCHMARK / 'runs' / f'normal_service_density-{seed}' / 'run.json')
    for source in [graph, stats]:
        assert source['model_sha256'] == sha256(source['model_path']) and source['prediction_sha256'] == sha256(source['prediction_path'])
    g, s = pd.read_parquet(graph['prediction_path']), pd.read_parquet(stats['prediction_path'])
    np.testing.assert_array_equal(g.source_row, s.source_row)
    np.testing.assert_array_equal(g.truth, s.truth)
    gs = empirical_percentile(g.anomaly_score) if scale == 'percentile' else g.anomaly_score.to_numpy()
    expected = np.asarray((1-weight)*gs + weight*s.anomaly_score.to_numpy(), dtype=np.float32)
    model = RankFusionBundle(joblib.load(graph['model_path']), joblib.load(stats['model_path']), scale, weight,
                            read_json(PROCESSED / 'manifest.json')['edge_numeric_features'])
    model.threshold, _ = threshold_500(g.truth, expected)
    model.metadata = {'protocol': NAME, 'seed': seed, 'plan_sha256': sha256(PLAN),
                      'persistent_ip_lookup': bool(weight), 'requires_whole_graph': True,
                      'score_semantics': 'Whole-unlabeled-graph empirical percentile or raw graph score fused with fixed benign statistics; not attack probability.'}
    weights = folder / 'model.joblib'
    joblib.dump(model, weights, compress=3)
    progress('cold_whole_graph_validation', seed=seed, scale=scale, weight=weight)
    frame = read_rows(g.source_row.to_numpy(), IPS+model.numeric_features)
    actual = joblib.load(weights).anomaly_score(frame)
    np.testing.assert_array_equal(actual, expected)
    predictions = g.assign(anomaly_score=actual, prediction=(actual > model.threshold).astype(np.int8))
    output = folder / 'validation_predictions.parquet'
    predictions.to_parquet(output, index=False)
    metrics = binary_metrics(g.truth, actual, model.threshold)
    record = {'id': f'rank_calibration-{scale}-w{weight}-{seed}', 'benchmark': NAME, 'model': 'graph_rank_fusion',
              'graph_scale': scale, 'statistic_weight': weight, 'seed': seed, 'evaluation': 'validation', 'status': 'complete',
              'evaluation_rows': len(g), 'threshold': model.threshold, 'metrics': metrics,
              'model_path': str(weights), 'model_sha256': sha256(weights), 'prediction_path': str(output), 'prediction_sha256': sha256(output),
              'source_runs': {r['id']: {'model_sha256': r['model_sha256'], 'prediction_sha256': r['prediction_sha256']} for r in [graph, stats]},
              'plan_sha256': sha256(PLAN), 'cold_full_graph_replay_equal': True, 'new_model_fits': 0,
              'new_test_evaluations': 0, 'finished_at': datetime.now(timezone.utc).isoformat(), 'sota_claim_allowed': False}
    write_json(folder / 'run.json', record)
    print(record['id'], metrics['macro_f1'], metrics['pr_auc_average_precision'], flush=True)
    return record


def run():
    baseline = read_json(RESEARCH / 'nf_cic2018_graph_fusion_validation.json')
    plan = {'benchmark': NAME, 'study': 'post-first-test-validation-only-rank-calibration-v1',
            'motivation': 'First test cohort showed graph-only threshold instability whileAP remained high. Prior14scores stay unchanged; new selection uses only existing validation roles.',
            'screening_seed': 42, 'recipes': [list(r) for r in RECIPES],
            'percentile': 'Unlabeled full-current-graph empirical upperCDF; no fitting or validation labels at inference. Identical scores receive identical rank. Context and alert prevalence matter.',
            'training': 'Reuse independently verified benign-only saved graph and statistical models; zero new estimator fits.',
            'threshold': 'Same500float32 validation-only min/max grid and strictgreater comparison.',
            'selection': 'Select highest validationMacro-F1 thenAP among eight seed42recipes. Also confirm percentile graph-only as a targeted ablation.',
            'confirmation_seeds': [2025, 2026, 24], 'maximum_development_recipes': 14,
            'main_freeze_gate': 'Selected project3seed mean exceeds previous fusion mean+.001; each matching seed gain>=-.0005. Noautomatic test evaluation.',
            'graph_ablation_gate': 'Percentile graph3seed each>=.97 and mean no worse than previous raw graphvalidationmean-.001. Noautomatic test evaluation.',
            'prior_test_evaluation_rounds': 1, 'prior_test_metric_records': 14,
            'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'),
            'baseline_validation_result_sha256': sha256(RESEARCH / 'nf_cic2018_graph_fusion_validation.json'),
            'source_sha256': sha256(Path(__file__)), 'new_test_evaluations': 0, 'sota_claim_allowed': False,
            'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        if old['source_sha256'] != plan['source_sha256']:
            repair = read_json(RESEARCH / 'nf_cic2018_rank_calibration_compatibility_receipt.json')
            assert repair['old_source_sha256'] == old['source_sha256'] and repair['new_source_sha256'] == plan['source_sha256']
            assert repair['scientific_operators_ast_equal']
            plan['source_sha256'] = old['source_sha256']
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at')
    else:
        write_json(PLAN, plan)
    rows = [publish(42, scale, weight) for scale, weight in RECIPES]
    chosen = max(rows, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
    selection = {'scale': chosen['graph_scale'], 'weight': chosen['statistic_weight'], 'source_run': chosen['id'], 'plan_sha256': sha256(PLAN)}
    write_json(STUDY / 'selection.json', selection)
    for seed in plan['confirmation_seeds']:
        rows.append(publish(seed, chosen['graph_scale'], chosen['statistic_weight']))
        if (chosen['graph_scale'], chosen['statistic_weight']) != ('percentile', 0.):
            rows.append(publish(seed, 'percentile', 0.))
    rows = list({r['id']: r for r in rows}.values())
    project = [r for r in rows if r['seed'] in [42, 2025, 2026] and (r['graph_scale'], r['statistic_weight']) == (selection['scale'], selection['weight'])]
    raw_fusion = {seed: read_json(BENCHMARK / 'graph_fusion' / f'w0.2-{seed}' / 'run.json')['metrics']['macro_f1'] for seed in [42, 2025, 2026]}
    values = [r['metrics']['macro_f1'] for r in project]
    gains = [r['metrics']['macro_f1']-raw_fusion[r['seed']] for r in project]
    graph_rows = [r for r in rows if r['seed'] in [42, 2025, 2026] and r['graph_scale'] == 'percentile' and r['statistic_weight'] == 0.]
    graph_values = [r['metrics']['macro_f1'] for r in graph_rows]
    assert len(project) == len(graph_rows) == 3 and len(rows) <= 14
    result = {'status': 'complete', 'selected_recipe': selection, 'validation_recipes': len(rows),
              'project_mean_macro_f1': float(np.mean(values)), 'project_sample_std_macro_f1': float(np.std(values, ddof=1)),
              'main_freeze_eligible': min(gains) >= -.0005 and np.mean(values) >= baseline['project_mean_macro_f1']+.001,
              'percentile_graph_mean_macro_f1': float(np.mean(graph_values)),
              'graph_ablation_freeze_eligible': min(graph_values) >= .97 and np.mean(graph_values) >= read_json(RESEARCH / 'nf_cic2018_graph_moments_validation.json')['project_mean_macro_f1']-.001,
              'run_ids': [r['id'] for r in rows], 'plan_sha256': sha256(PLAN), 'new_test_evaluations': 0, 'sota_claim_allowed': False}
    write_json(RESEARCH / 'nf_cic2018_rank_calibration_validation.json', result)
    progress('complete', **result)
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_rank_calibration import run
    run()

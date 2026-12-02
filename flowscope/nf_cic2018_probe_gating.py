"""Finite validation-only short-probe/service gating of normal Isolation Forest."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_graph_moments import representation
from .nf_cic2018_isolation import NormalIsolationBundle, PARAMETERS, isolation_scores
from .nf_cic2018_dns_density import component, load_component
from .nf_cic2018_rank_calibration import empirical_percentile
from .nf_extension import threshold_500, binary_metrics
from .paths import RESEARCH
from .io import read_json, write_json, sha256

PLAN = RESEARCH / 'nf_cic2018_probe_gating_plan.json'
STUDY = BENCHMARK / 'probe_gating'
GATES = ['short', 'admin', 'short_and_admin', 'short_or_admin']
WEIGHTS = [.1, .2, .35]
ADMIN_PORTS = [135, 139, 445, 3389]
GATE_FIELDS = ['PROTOCOL', 'L4_DST_PORT', 'IN_PKTS', 'OUT_PKTS', 'FLOW_DURATION_MILLISECONDS']


def probe_mask(frame, gate):
    short = (frame.IN_PKTS.to_numpy() > 0) & (frame.IN_PKTS.to_numpy() <= 2) & (frame.OUT_PKTS.to_numpy() >= 0) & (frame.OUT_PKTS.to_numpy() <= 2)
    short &= (frame.FLOW_DURATION_MILLISECONDS.to_numpy() >= 0) & (frame.FLOW_DURATION_MILLISECONDS.to_numpy() <= 10)
    admin = frame.PROTOCOL.eq(6).to_numpy() & frame.L4_DST_PORT.isin(ADMIN_PORTS).to_numpy()
    if gate == 'none': return np.zeros(len(frame), dtype=bool)
    if gate == 'short': return short
    if gate == 'admin': return admin
    if gate == 'short_and_admin': return short & admin
    if gate == 'short_or_admin': return short | admin
    raise ValueError('Unknown short-probe/service gate')


def blend(base, auxiliary, mask, weight):
    w = weight * mask.astype(np.float32)
    return np.asarray((1-w)*np.asarray(base, dtype=np.float32)+w*np.asarray(auxiliary, dtype=np.float32), dtype=np.float32)


@dataclass
class ProbeGatedFusion:
    base_reference: dict
    isolation_reference: dict
    gate: str
    weight: float
    numeric_features: list
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        base = load_component(self.base_reference).anomaly_score(frame)
        if self.weight == 0: return base
        auxiliary = empirical_percentile(load_component(self.isolation_reference).anomaly_score(frame))
        return blend(base, auxiliary, probe_mask(frame, self.gate), self.weight)


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_probe_gating_progress.json', {'status': status, 'new_test_evaluations': 0, **values})
    print(status, values, flush=True)


def train(seed):
    if seed == 42:
        record = read_json(BENCHMARK / 'isolation/aux-mean_flow-42/training.json')
        assert sha256(record['model_path']) == record['model_sha256']
        return record
    folder = STUDY / f'aux-mean_flow-{seed}'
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
    ids = split['train_benign'][np.random.default_rng(seed).choice(len(split['train_benign']), 50000, replace=False)]
    np.testing.assert_array_equal(data['training_sample_source_rows'], ids)
    assert not np.intersect1d(ids, np.r_[split['validation'], split['test']]).size
    assert read_rows(ids, ['Label']).Label.eq(0).all()
    positive = representation(data['training_profiles'], data['training_src'], data['training_dst'], data['sample_x'], 'mean_flow')
    estimator = IsolationForest(**PARAMETERS, random_state=seed)
    progress('fitting_normal_isolation_confirmation', seed=seed)
    started = time.perf_counter()
    with threadpool_limits(limits=4): estimator.fit(positive)
    seconds = time.perf_counter()-started
    names = read_json(PROCESSED / 'manifest.json')['edge_numeric_features']
    model = NormalIsolationBundle(estimator, joblib.load(PROCESSED / f'scaler-{seed}.joblib'), names, 'mean_flow')
    model.metadata = {'protocol': NAME, 'seed': seed, 'training_role': 'train_benign', 'normal_training_rows': len(ids), 'plan_sha256': sha256(PLAN)}
    path = folder / 'isolation.joblib'
    joblib.dump(model, path, compress=3)
    np.savez_compressed(folder / 'training_sample.npz', source_row=ids)
    record = {'seed': seed, 'normal_rows': len(ids), 'representation': 'mean_flow', 'features': positive.shape[1], 'fit_seconds': seconds,
              'model_path': str(path), 'model_sha256': sha256(path), 'training_sample_sha256': sha256(folder / 'training_sample.npz'),
              'split_sha256': sha256(PROCESSED / f'split-{seed}.npz'), 'bank_sha256': receipt['bank_sha256'],
              'plan_sha256': sha256(PLAN), 'new_test_evaluations': 0, 'finished_at': datetime.now(timezone.utc).isoformat()}
    write_json(folder / 'training.json', record)
    return record


def evaluate(seed, recipes):
    training = train(seed)
    names = read_json(PROCESSED / 'manifest.json')['edge_numeric_features']
    frame = read_rows(np.load(PROCESSED / f'split-{seed}.npz')['validation'], ['Label', 'Attack']+IPS+names)
    prior = read_json(BENCHMARK / 'copula_fusion' / f'expanded-percentile-w0.2-{seed}' / 'run.json')
    assert sha256(prior['prediction_path']) == prior['prediction_sha256'] and sha256(prior['model_path']) == prior['model_sha256']
    base = pd.read_parquet(prior['prediction_path'])
    np.testing.assert_array_equal(base.source_row, frame.source_row)
    if seed == 42:
        source = read_json(BENCHMARK / 'isolation/mean_flow-standalone-42/run.json')
        assert sha256(source['prediction_path']) == source['prediction_sha256']
        p = pd.read_parquet(source['prediction_path'])
        np.testing.assert_array_equal(p.source_row, frame.source_row)
        scores = p.anomaly_score.to_numpy()
    else:
        data = np.load(BENCHMARK / 'graph_moments' / f'bank-{seed}' / 'bank.npz')
        np.testing.assert_array_equal(data['validation_source_rows'], frame.source_row)
        progress('scoring_confirmation_validation_graph', seed=seed)
        scores = isolation_scores(joblib.load(training['model_path']).estimator,
                                  representation(data['validation_profiles'], data['validation_src'], data['validation_dst'], data['validation_x'], 'mean_flow'))
        np.testing.assert_array_equal(joblib.load(training['model_path']).anomaly_score(frame), scores)
    auxiliary = empirical_percentile(scores)
    rows = []
    for gate, weight in recipes:
        folder = STUDY / f'{gate}-w{weight}-{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        old = read_json(folder / 'run.json')
        if old:
            assert old['plan_sha256'] == sha256(PLAN) and sha256(old['model_path']) == old['model_sha256'] and sha256(old['prediction_path']) == old['prediction_sha256']
            rows.append(old); continue
        mask = probe_mask(frame, gate)
        score = base.anomaly_score.to_numpy() if weight == 0 else blend(base.anomaly_score.to_numpy(), auxiliary, mask, weight)
        model = ProbeGatedFusion(component(prior['model_path']), component(training['model_path']), gate, weight, names)
        model.threshold = prior['threshold'] if weight == 0 else threshold_500(frame.Label, score)[0]
        model.metadata = {'seed': seed, 'plan_sha256': sha256(PLAN), 'gate': gate, 'evaluation': 'validation'}
        path = folder / 'model.joblib'
        joblib.dump(model, path, compress=3)
        predicted = (score > model.threshold).astype(np.int8)
        output = folder / 'validation_predictions.parquet'
        pd.DataFrame({'source_row': frame.source_row, 'truth': frame.Label, 'attack': frame.Attack.astype(str), 'anomaly_score': score, 'prediction': predicted}).to_parquet(output, index=False)
        components = {'base': model.base_reference, 'isolation': model.isolation_reference}
        write_json(folder / 'components.json', {'components': components, 'required_fields': IPS+names, 'classes': ['Benign', 'Attack']})
        record = {'id': f'probe_gating-{gate}-w{weight}-{seed}', 'benchmark': NAME, 'model': 'short_probe_gated_isolation', 'seed': seed,
                  'probe_gate': gate, 'isolation_weight': weight, 'evaluation': 'validation', 'status': 'complete',
                  'metrics': binary_metrics(frame.Label, score, model.threshold), 'threshold': model.threshold, 'evaluation_rows': len(frame),
                  'gated_rows': int(mask.sum()), 'infiltration_detection_fraction': float(predicted[frame.Attack.astype(str).eq('Infilteration')].mean()),
                  'model_path': str(path), 'model_sha256': sha256(path), 'prediction_path': str(output), 'prediction_sha256': sha256(output),
                  'training_source': training, 'components': components, 'plan_sha256': sha256(PLAN), 'new_test_evaluations': 0,
                  'sota_claim_allowed': False, 'finished_at': datetime.now(timezone.utc).isoformat()}
        write_json(folder / 'run.json', record)
        print(record['id'], record['metrics']['macro_f1'], record['infiltration_detection_fraction'], flush=True)
        rows.append(record)
    return rows


def replay(rows):
    names = read_json(PROCESSED / 'manifest.json')['edge_numeric_features']
    for r in rows:
        progress('cold_replaying_probe_gating', id=r['id'], seed=r['seed'])
        frame = read_rows(np.load(PROCESSED / f"split-{r['seed']}.npz")['validation'], IPS+names)
        np.testing.assert_array_equal(joblib.load(r['model_path']).anomaly_score(frame), pd.read_parquet(r['prediction_path']).anomaly_score)


def run():
    pa.set_cpu_count(4)
    audit = RESEARCH / 'nf_cic2018_isolation_models_validation.json'
    assert read_json(audit)['passed']
    plan = {'benchmark': NAME, 'study': 'post-first-test-short-probe-service-gating-v1', 'screening_seed': 42,
            'gates': GATES, 'weights': WEIGHTS, 'gate_definitions': {'short': '0<IN_PKTS<=2,0<=OUT_PKTS<=2,0<=duration_ms<=10',
            'admin': 'PROTOCOL=TCP6 andL4_DST_PORT in[135,139,445,3389]', 'short_and_admin': 'intersection', 'short_or_admin': 'union'},
            'gate_fields': GATE_FIELDS, 'admin_ports': ADMIN_PORTS,
            'service_reference': 'https://learn.microsoft.com/en-us/troubleshoot/windows-server/networking/service-overview-and-network-port-requirements',
            'development_exposure': 'Exploratorygate design follows disclosedseed42validationdiagnosis,notan a-prioripublishedmethod. Noattacklabel fitsweights orNormalIsolationForest; gates are fixedbefore thisscreen.',
            'motivation': 'Newlyrecoveredinfiltration median1ms/1packet eachdirection;newFPmedian140ms/2inpackets. Limitisolationfusion toshortflows orWindowsremote servicecontexts.',
            'diagnosis_sha256': sha256(RESEARCH / 'nf_cic2018_isolation_context_diagnosis.json'),
            'base': 'Verifiedsame-seedexpanded graph/copula fusion; preserve off-gate anomaly scores exactly.',
            'screening_recipes': 13, 'maximum_validation_recipes': 16, 'maximum_new_isolation_fits': 3,
            'isolation_parameters': PARAMETERS, 'isolation_representation': 'mean_flow245', 'normal_training_sample_rows': 50000,
            'selection': 'Oneunchangedbasecontrol plus4fixedgates*3weights. SelecthighestMacro-F1thenAP among>=base+.00025 andinfiltrationrecall>=base+.03. Freezeonegate/weightbefore2025/2026/24;otherwise stop13.',
            'confirmation_seeds': [2025, 2026, 24], 'project_mean_seeds': [42, 2025, 2026],
            'main_freeze_gate': 'Projectmean>=same-seedcopulabase+.0005 andoriginalgraphfusion+.001;everymatchingseedMacro-F1>=base-.0005;meaninfiltrationrecall>=base+.05;meanAP>=base-.0005. Noautomatic testscoring.',
            'threshold': 'Exactly500float32min/max validationthresholds,firstmaximum binaryMacro-F1,strictgreater;control retainsoriginalthreshold.',
            'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'), 'source_sha256': sha256(Path(__file__)),
            'dependencies_sha256': {n: sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_isolation.py', 'nf_cic2018_graph_moments.py', 'nf_cic2018_rank_calibration.py', 'nf_cic2018_dns_density.py', 'nf_extension.py']},
            'source_audit_sha256': sha256(audit), 'resource_budget': 'CPU4threads,22GiB process tree,2hours; zero boosting trials.',
            'prior_test_rounds': 1, 'prior_test_metric_records': 14, 'new_test_evaluations': 0, 'sota_claim_allowed': False,
            'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at')
    else: write_json(PLAN, plan)
    progress('screening_short_probe_gates', seed=42)
    rows = evaluate(42, [('none', 0.)]+[(g, w) for g in GATES for w in WEIGHTS])
    prior = read_json(BENCHMARK / 'copula_fusion/expanded-percentile-w0.2-42/run.json')
    passing = [r for r in rows if r['isolation_weight'] > 0 and r['metrics']['macro_f1'] >= prior['metrics']['macro_f1']+.00025
               and r['infiltration_detection_fraction'] >= prior['infiltration_detection_fraction']+.03]
    if not passing:
        best = max(rows, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
        replay([best])
        result = {'status': 'screen_rejected', 'validation_recipes': 13, 'run_ids': [r['id'] for r in rows], 'best_macro_recipe': best,
                  'freeze_eligible': False, 'reason': 'No short-probe/service gate met bothscreeninggates.'}
    else:
        chosen = max(passing, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
        selected = {k: chosen[k] for k in ['id', 'probe_gate', 'isolation_weight']}
        selection_path = STUDY / 'selection.json'
        selection = {'recipe': selected, 'plan_sha256': sha256(PLAN)}
        if selection_path.exists(): assert read_json(selection_path) == selection
        else: write_json(selection_path, selection)
        for seed in [2025, 2026, 24]: rows.extend(evaluate(seed, [(chosen['probe_gate'], chosen['isolation_weight'])]))
        matched = [r for r in rows if r['probe_gate'] == chosen['probe_gate'] and r['isolation_weight'] == chosen['isolation_weight']]
        replay(matched)
        values, old_values, original, gains, recall_gains, ap_gains = [], [], [], [], [], []
        for r in matched:
            if r['seed'] not in [42, 2025, 2026]: continue
            base = read_json(BENCHMARK / 'copula_fusion' / f"expanded-percentile-w0.2-{r['seed']}" / 'run.json')
            values.append(r['metrics']['macro_f1']); old_values.append(base['metrics']['macro_f1'])
            original.append(read_json(BENCHMARK / 'graph_fusion' / f"w0.2-{r['seed']}" / 'run.json')['metrics']['macro_f1'])
            gains.append(values[-1]-old_values[-1]); recall_gains.append(r['infiltration_detection_fraction']-base['infiltration_detection_fraction'])
            ap_gains.append(r['metrics']['pr_auc_average_precision']-base['metrics']['pr_auc_average_precision'])
        assert len(rows) == 16 and len(values) == 3
        result = {'status': 'complete', 'selected_recipe': selected, 'validation_recipes': 16, 'run_ids': [r['id'] for r in rows],
                  'project_mean_macro_f1': float(np.mean(values)), 'project_sample_std_macro_f1': float(np.std(values, ddof=1)),
                  'matching_seed_gains': gains, 'mean_infiltration_recall_gain': float(np.mean(recall_gains)),
                  'freeze_eligible': bool(np.mean(values) >= np.mean(old_values)+.0005 and np.mean(values) >= np.mean(original)+.001
                                          and min(gains) >= -.0005 and np.mean(recall_gains) >= .05 and np.mean(ap_gains) >= -.0005)}
    result.update(plan_sha256=sha256(PLAN), new_test_evaluations=0, sota_claim_allowed=False)
    write_json(RESEARCH / 'nf_cic2018_probe_gating_validation.json', result)
    progress(result['status'], **{k: v for k, v in result.items() if k not in ['status', 'best_macro_recipe']})
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_probe_gating import run
    run()

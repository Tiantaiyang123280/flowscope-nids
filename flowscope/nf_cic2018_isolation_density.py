"""Predeclared validation screening of isolation gains and normal-evidence veto."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_dns_density import component, load_component
from .nf_cic2018_rank_calibration import empirical_percentile
from .nf_extension import threshold_500, binary_metrics
from .paths import RESEARCH
from .io import read_json, write_json, sha256

PLAN = RESEARCH / 'nf_cic2018_isolation_density_plan.json'
STUDY = BENCHMARK / 'isolation_density'
ISOLATION_WEIGHTS = [.1, .2, .35]
DENSITY_WEIGHTS = [.025, .05, .1, .2, .4]
WIDTHS = [1, 8]


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_isolation_density_progress.json', {'status': status, 'new_test_evaluations': 0, **values})
    print(status, values, flush=True)


@dataclass
class IsolationDensityFusion:
    base_reference: dict
    isolation_reference: dict
    density_reference: dict
    isolation_weight: float
    density_weight: float
    numeric_features: list
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        base = load_component(self.base_reference).anomaly_score(frame)
        isolation = empirical_percentile(load_component(self.isolation_reference).anomaly_score(frame))
        mixed = np.asarray((1-self.isolation_weight)*base+self.isolation_weight*isolation, dtype=np.float32)
        if self.density_weight == 0:
            return mixed
        normal_evidence = 1-load_component(self.density_reference).anomaly_score(frame)
        return np.asarray(mixed-self.density_weight*normal_evidence, dtype=np.float32)


def run():
    pa.set_cpu_count(4)
    verified = {name: RESEARCH / f'nf_cic2018_{name}_models_validation.json' for name in ['isolation', 'dns_density']}
    for path in verified.values():
        assert read_json(path)['passed']
    plan = {'benchmark': NAME, 'study': 'post-first-test-isolation-density-screen-v1', 'screening_seed': 42,
            'isolation_representation': 'mean_flow', 'isolation_weights': ISOLATION_WEIGHTS, 'density_identity': 'service', 'density_byte_widths': WIDTHS,
            'density_weights': DENSITY_WEIGHTS, 'maximum_validation_recipes': 33, 'maximum_new_fits': 0,
            'formula': '(1-isolation_weight)*base+isolation_weight*max_rank_percentile(isolation_score)-density_weight*(1-normal_density_score)',
            'motivation': 'Verified245featureisolation fusion recovers236infiltrationmisses but adds303FP. NewinfiltrationTP Normal-density serviceb8median.81784 versusnewFP.71094 suggestscomplementary normal-evidence suppression.',
            'source_diagnosis_sha256': sha256(RESEARCH / 'nf_cic2018_isolation_error_diagnosis.json'),
            'training': 'Reuse only independently verified seed42train_benign models; no new fitting or test data.',
            'selection': 'Threezero-vetocontrols plus30fixedfusions. SelecthighestMacro-F1 thenAP amongpositiveveto recipes>=expandedcopulabase+.00025 andinfiltrationrecall>=base+.03. Freeze weights/width before any2025/2026/24confirmation.',
            'after_screen': 'Ifpassing,save immutable selection and require a separately registered3seedconfirmation stage. Thismodule never trains furtherseeds or opens test.',
            'threshold': 'Exactly500float32 min/max validation thresholds, firstmaximum binaryMacro-F1, strictgreater.',
            'source_sha256': sha256(Path(__file__)), 'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'),
            'dependencies_sha256': {n: sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_isolation.py', 'nf_cic2018_dns_density.py', 'nf_cic2018_rank_calibration.py', 'nf_extension.py']},
            'source_audit_sha256': {k: sha256(p) for k, p in verified.items()}, 'prior_test_rounds': 1, 'prior_test_metric_records': 14,
            'resource_budget': 'CPU4threads,22GiB process tree,45minutes; no new model fitting or boosting trials.',
            'declared_at': datetime.now(timezone.utc).isoformat(), 'new_test_evaluations': 0, 'sota_claim_allowed': False}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at')
    else:
        write_json(PLAN, plan)
    seed = 42
    split = np.load(PROCESSED / 'split-42.npz')
    names = read_json(PROCESSED / 'manifest.json')['edge_numeric_features']
    frame = read_rows(split['validation'], ['Label', 'Attack'] + IPS + names)
    source = BENCHMARK / 'copula_fusion/expanded-percentile-w0.2-42/run.json'
    prior = read_json(source)
    assert sha256(prior['prediction_path']) == prior['prediction_sha256'] and sha256(prior['model_path']) == prior['model_sha256']
    base = pd.read_parquet(prior['prediction_path'])
    isolation = read_json(BENCHMARK / 'isolation/mean_flow-standalone-42/run.json')
    assert sha256(isolation['prediction_path']) == isolation['prediction_sha256']
    aux = pd.read_parquet(isolation['prediction_path'])
    np.testing.assert_array_equal(aux.source_row, frame.source_row)
    np.testing.assert_array_equal(base.source_row, frame.source_row)
    percentile = empirical_percentile(aux.anomaly_score.to_numpy())
    isolation_training = read_json(BENCHMARK / 'isolation/aux-mean_flow-42/training.json')
    assert sha256(isolation_training['model_path']) == isolation_training['model_sha256']
    density_rows = [read_json(p) for p in (BENCHMARK / 'dns_density').glob('*/run.json')]
    recipes = [(i, 1, 0.) for i in ISOLATION_WEIGHTS] + [(i, b, v) for i in ISOLATION_WEIGHTS for b in WIDTHS for v in DENSITY_WEIGHTS]
    cached, rows = {}, []
    for i, width, v in recipes:
        if width not in cached:
            density = next(r for r in density_rows if r['identity'] == 'service' and r['byte_width'] == width and r['density_scale'] == 'standalone')
            assert sha256(density['prediction_path']) == density['prediction_sha256']
            p = pd.read_parquet(density['prediction_path'])
            np.testing.assert_array_equal(p.source_row, frame.source_row)
            training = read_json(BENCHMARK / 'dns_density' / f'aux-service-b{width}-42/training.json')
            assert sha256(training['model_path']) == training['model_sha256']
            cached[width] = (p.anomaly_score.to_numpy(), training)
        density, density_training = cached[width]
        folder = STUDY / f'i{i}-b{width}-v{v}-42'
        folder.mkdir(parents=True, exist_ok=True)
        old = read_json(folder / 'run.json')
        if old:
            assert old['plan_sha256'] == sha256(PLAN) and old['model_sha256'] == sha256(old['model_path']) and old['prediction_sha256'] == sha256(old['prediction_path'])
            rows.append(old)
            continue
        scores = np.asarray((1-i)*base.anomaly_score.to_numpy()+i*percentile, dtype=np.float32)
        if v:
            scores = np.asarray(scores-v*(1-density), dtype=np.float32)
        model = IsolationDensityFusion(component(prior['model_path']), component(isolation_training['model_path']), component(density_training['model_path']), i, v, names)
        model.threshold = threshold_500(frame.Label, scores)[0]
        model.metadata = {'seed': seed, 'plan_sha256': sha256(PLAN), 'evaluation': 'validation', 'training': 'OnlyNormaltrainmodels', 'byte_width': width}
        path = folder / 'model.joblib'
        joblib.dump(model, path, compress=3)
        prediction = (scores > model.threshold).astype(np.int8)
        output = folder / 'validation_predictions.parquet'
        pd.DataFrame({'source_row': frame.source_row, 'truth': frame.Label, 'attack': frame.Attack.astype(str), 'anomaly_score': scores, 'prediction': prediction}).to_parquet(output, index=False)
        components = {'base': model.base_reference, 'isolation': model.isolation_reference, 'density': model.density_reference}
        write_json(folder / 'components.json', {'components': components, 'required_fields': IPS + names, 'classes': ['Benign', 'Attack']})
        record = {'id': f'isolation_density-i{i}-b{width}-v{v}-42', 'benchmark': NAME, 'model': 'isolation_normal_density_fusion', 'seed': seed,
                  'isolation_weight': i, 'byte_width': width, 'density_weight': v, 'evaluation': 'validation', 'status': 'complete',
                  'metrics': binary_metrics(frame.Label, scores, model.threshold), 'threshold': model.threshold, 'evaluation_rows': len(frame),
                  'infiltration_detection_fraction': float(prediction[frame.Attack.astype(str).eq('Infilteration')].mean()),
                  'model_path': str(path), 'model_sha256': sha256(path), 'prediction_path': str(output), 'prediction_sha256': sha256(output),
                  'components': components, 'plan_sha256': sha256(PLAN), 'new_test_evaluations': 0, 'sota_claim_allowed': False,
                  'finished_at': datetime.now(timezone.utc).isoformat()}
        write_json(folder / 'run.json', record)
        rows.append(record)
        print(record['id'], record['metrics']['macro_f1'], record['infiltration_detection_fraction'], flush=True)
    passing = [r for r in rows if r['density_weight'] > 0 and r['metrics']['macro_f1'] >= prior['metrics']['macro_f1']+.00025
               and r['infiltration_detection_fraction'] >= prior['infiltration_detection_fraction']+.03]
    best = max(rows, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
    selected = max(passing, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision'])) if passing else None
    if selected:
        write_json(STUDY / 'selection.json', {'recipe': {k: selected[k] for k in ['id', 'isolation_weight', 'byte_width', 'density_weight']}, 'plan_sha256': sha256(PLAN)})
    for r in {r['id']: r for r in [best, selected] if r is not None}.values():
        progress('cold_replaying_isolation_density', id=r['id'])
        np.testing.assert_array_equal(joblib.load(r['model_path']).anomaly_score(frame[IPS+names]), pd.read_parquet(r['prediction_path']).anomaly_score)
    result = {'status': 'confirmation_required' if selected else 'screen_rejected', 'validation_recipes': len(rows), 'run_ids': [r['id'] for r in rows],
              'best_macro_recipe': best, 'selected_recipe': selected, 'freeze_eligible': False, 'new_model_fits': 0,
              'reason': 'Requiresseparatelyregistered3seedconfirmation' if selected else 'NoNormal-vetorecipe retainedisolationinfiltrationgains whilemeetingMacro-F1gate.',
              'plan_sha256': sha256(PLAN), 'new_test_evaluations': 0, 'sota_claim_allowed': False}
    assert len(rows) == 33
    write_json(RESEARCH / 'nf_cic2018_isolation_density_validation.json', result)
    progress(result['status'], validation_recipes=len(rows), best_macro_f1=best['metrics']['macro_f1'], freeze_eligible=False)
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_isolation_density import run
    run()

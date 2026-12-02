"""Predeclared conditional score-offset calibration, fixed before confirmation."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_probe_gating import probe_mask, GATES
from .nf_cic2018_dns_density import component, load_component
from .nf_extension import threshold_500, binary_metrics
from .paths import RESEARCH
from .io import read_json, write_json, sha256

PLAN = RESEARCH / 'nf_cic2018_probe_offsets_plan.json'
STUDY = BENCHMARK / 'probe_offsets'
OFFSETS = [.025, .05, .075, .1]


def mask_for(frame, gate):
    return np.ones(len(frame), dtype=bool) if gate == 'all' else probe_mask(frame, gate)


def offset_score(base, mask, offset):
    return np.asarray(np.asarray(base, dtype=np.float32)+offset*mask.astype(np.float32), dtype=np.float32)


@dataclass
class ProbeOffsetBundle:
    base_reference: dict
    gate: str
    offset: float
    numeric_features: list
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        base = load_component(self.base_reference).anomaly_score(frame)
        return base if self.offset == 0 else offset_score(base, mask_for(frame, self.gate), self.offset)


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_probe_offsets_progress.json', {'status': status, 'new_test_evaluations': 0, **values})
    print(status, values, flush=True)


def evaluate(seed, recipes):
    names = read_json(PROCESSED / 'manifest.json')['edge_numeric_features']
    frame = read_rows(np.load(PROCESSED / f'split-{seed}.npz')['validation'], ['Label', 'Attack']+IPS+names)
    source = read_json(BENCHMARK / 'copula_fusion' / f'expanded-percentile-w0.2-{seed}' / 'run.json')
    assert sha256(source['prediction_path']) == source['prediction_sha256'] and sha256(source['model_path']) == source['model_sha256']
    base = pd.read_parquet(source['prediction_path'])
    np.testing.assert_array_equal(base.source_row, frame.source_row)
    rows = []
    for gate, offset in recipes:
        folder = STUDY / f'{gate}-o{offset}-{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        old = read_json(folder / 'run.json')
        if old:
            assert old['plan_sha256'] == sha256(PLAN) and sha256(old['model_path']) == old['model_sha256'] and sha256(old['prediction_path']) == old['prediction_sha256']
            rows.append(old); continue
        mask = mask_for(frame, gate)
        score = base.anomaly_score.to_numpy() if offset == 0 else offset_score(base.anomaly_score.to_numpy(), mask, offset)
        model = ProbeOffsetBundle(component(source['model_path']), gate, offset, names)
        model.threshold = source['threshold'] if offset == 0 else threshold_500(frame.Label, score)[0]
        model.metadata = {'seed': seed, 'plan_sha256': sha256(PLAN), 'evaluation': 'validation', 'score_semantics': 'Conditionally shifted anomaly score, may exceed1; not attack probability.'}
        path = folder / 'model.joblib'
        joblib.dump(model, path, compress=3)
        pred = (score > model.threshold).astype(np.int8)
        output = folder / 'validation_predictions.parquet'
        pd.DataFrame({'source_row': frame.source_row, 'truth': frame.Label, 'attack': frame.Attack.astype(str), 'anomaly_score': score, 'prediction': pred}).to_parquet(output, index=False)
        write_json(folder / 'components.json', {'components': {'base': model.base_reference}, 'required_fields': IPS+names, 'classes': ['Benign', 'Attack']})
        record = {'id': f'probe_offsets-{gate}-o{offset}-{seed}', 'benchmark': NAME, 'model': 'conditional_probe_offset', 'seed': seed,
                  'probe_gate': gate, 'score_offset': offset, 'evaluation': 'validation', 'status': 'complete',
                  'metrics': binary_metrics(frame.Label, score, model.threshold), 'threshold': model.threshold, 'evaluation_rows': len(frame),
                  'gated_rows': int(mask.sum()), 'infiltration_detection_fraction': float(pred[frame.Attack.astype(str).eq('Infilteration')].mean()),
                  'model_path': str(path), 'model_sha256': sha256(path), 'prediction_path': str(output), 'prediction_sha256': sha256(output),
                  'components': {'base': model.base_reference}, 'plan_sha256': sha256(PLAN), 'new_model_fits': 0, 'new_test_evaluations': 0,
                  'sota_claim_allowed': False, 'finished_at': datetime.now(timezone.utc).isoformat()}
        write_json(folder / 'run.json', record)
        print(record['id'], record['metrics']['macro_f1'], record['infiltration_detection_fraction'], flush=True)
        rows.append(record)
    return rows


def replay(rows):
    names = read_json(PROCESSED / 'manifest.json')['edge_numeric_features']
    for r in rows:
        progress('cold_replaying_conditional_offset', id=r['id'], seed=r['seed'])
        frame = read_rows(np.load(PROCESSED / f"split-{r['seed']}.npz")['validation'], IPS+names)
        np.testing.assert_array_equal(joblib.load(r['model_path']).anomaly_score(frame), pd.read_parquet(r['prediction_path']).anomaly_score)


def run():
    pa.set_cpu_count(4)
    plan = {'benchmark': NAME, 'study': 'post-first-test-conditional-probe-offset-v1', 'screening_seed': 42,
            'gates': ['all']+GATES, 'offsets': OFFSETS, 'screening_recipes': 21, 'maximum_validation_recipes': 24, 'maximum_new_fits': 0,
            'score': 'base+offset*gate. Fixedgate usesrawper-flow fields; nolatentmodel training, no clippingorattackprobabilityclaim.',
            'gate_source_plan_sha256': sha256(RESEARCH / 'nf_cic2018_probe_gating_plan.json'),
            'motivation': 'Earlierinfiltrationrecovery occursmainlythroughglobalthresholdshift .899624 to.821692;only3.81%of recoveredinfiltration hadisolationpercentile>base. Conditionallyshiftanomalyscores forfixedshortprobe/servicegates instead ofconvexlyreducing existingattack scores.',
            'diagnosis_sha256': sha256(RESEARCH / 'nf_cic2018_isolation_score_movement_diagnosis.json'),
            'development_exposure': 'Hypothesisdevelopedafter disclosedseed42validation. Offset/gategrid fixedbeforethisscreen;realattacklabels areused onlyfortheexistingvalidationthresholdcriterion/configselection,not fittingbaseweights.',
            'selection': 'Oneunchangedbasecontrol and20fixedrecipes,includingglobaloffsetcontrols. SelectbestMacro-F1thenAP amongnon-globalrecipes>=base+.00025 andinfiltrationrecall>=base+.03. Freezeonegate/offsetbefore2025/2026/24;else stop21.',
            'confirmation_seeds': [2025, 2026, 24], 'project_mean_seeds': [42, 2025, 2026],
            'main_freeze_gate': 'Projectmean>=same-seedcopulabase+.0005 andoriginalgraphfusion+.001;eachmatchingseedMacro-F1>=base-.0005;meaninfiltrationrecall>=base+.05;meanAP>=base-.0005. Noautomatic testscoring.',
            'threshold': 'Exactly500float32min/max validationthresholds,firstmaximum binaryMacro-F1,strictgreater;control retainsoriginalthreshold. Globaloffsetcontrols expose500-grid effects.',
            'source_sha256': sha256(Path(__file__)), 'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'),
            'dependencies_sha256': {n: sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_probe_gating.py', 'nf_cic2018_dns_density.py', 'nf_extension.py']},
            'prior_test_rounds': 1, 'prior_test_metric_records': 14, 'new_test_evaluations': 0, 'sota_claim_allowed': False,
            'resource_budget': 'CPU4threads,22GiB process tree,1hour; zero model fitting or boosting trials.', 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN); assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at')
    else: write_json(PLAN, plan)
    progress('screening_conditional_offsets', seed=42)
    rows = evaluate(42, [('none', 0.)]+[(gate, offset) for gate in ['all']+GATES for offset in OFFSETS])
    prior = read_json(BENCHMARK / 'copula_fusion/expanded-percentile-w0.2-42/run.json')
    passing = [r for r in rows if r['probe_gate'] not in ['none', 'all'] and r['metrics']['macro_f1'] >= prior['metrics']['macro_f1']+.00025
               and r['infiltration_detection_fraction'] >= prior['infiltration_detection_fraction']+.03]
    if not passing:
        best = max(rows, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
        replay([best])
        result = {'status': 'screen_rejected', 'validation_recipes': 21, 'run_ids': [r['id'] for r in rows], 'best_macro_recipe': best,
                  'freeze_eligible': False, 'reason': 'Noconditionaloffset met bothscreeninggates.'}
    else:
        chosen = max(passing, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
        selected = {k: chosen[k] for k in ['id', 'probe_gate', 'score_offset']}
        selection_path = STUDY / 'selection.json'; selection = {'recipe': selected, 'plan_sha256': sha256(PLAN)}
        if selection_path.exists(): assert read_json(selection_path) == selection
        else: write_json(selection_path, selection)
        for seed in [2025, 2026, 24]: rows.extend(evaluate(seed, [(chosen['probe_gate'], chosen['score_offset'])]))
        matched = [r for r in rows if r['probe_gate'] == chosen['probe_gate'] and r['score_offset'] == chosen['score_offset']]
        replay(matched)
        values, old_values, original, gains, recall_gains, ap_gains = [], [], [], [], [], []
        for r in matched:
            if r['seed'] not in [42, 2025, 2026]: continue
            base = read_json(BENCHMARK / 'copula_fusion' / f"expanded-percentile-w0.2-{r['seed']}" / 'run.json')
            values.append(r['metrics']['macro_f1']); old_values.append(base['metrics']['macro_f1'])
            original.append(read_json(BENCHMARK / 'graph_fusion' / f"w0.2-{r['seed']}" / 'run.json')['metrics']['macro_f1'])
            gains.append(values[-1]-old_values[-1]); recall_gains.append(r['infiltration_detection_fraction']-base['infiltration_detection_fraction'])
            ap_gains.append(r['metrics']['pr_auc_average_precision']-base['metrics']['pr_auc_average_precision'])
        assert len(rows) == 24 and len(values) == 3
        result = {'status': 'complete', 'selected_recipe': selected, 'validation_recipes': 24, 'run_ids': [r['id'] for r in rows],
                  'project_mean_macro_f1': float(np.mean(values)), 'project_sample_std_macro_f1': float(np.std(values, ddof=1)),
                  'matching_seed_gains': gains, 'mean_infiltration_recall_gain': float(np.mean(recall_gains)),
                  'freeze_eligible': bool(np.mean(values) >= np.mean(old_values)+.0005 and np.mean(values) >= np.mean(original)+.001
                                          and min(gains) >= -.0005 and np.mean(recall_gains) >= .05 and np.mean(ap_gains) >= -.0005)}
    result.update(plan_sha256=sha256(PLAN), new_model_fits=0, new_test_evaluations=0, sota_claim_allowed=False)
    write_json(RESEARCH / 'nf_cic2018_probe_offsets_validation.json', result)
    progress(result['status'], **{k: v for k, v in result.items() if k not in ['status', 'best_macro_recipe']})
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_probe_offsets import run
    run()

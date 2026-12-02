"""Fixed normal-only MLP contrast learner on raw/graph-flow representations."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import psutil
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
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

PLAN = RESEARCH / 'nf_cic2018_neural_contrast_plan.json'
STUDY = BENCHMARK / 'neural_contrast'
KINDS = ['raw', 'mean_flow']
SCALES = ['raw', 'percentile']
WEIGHTS = [.01, .025, .05, .1, .2]
PARAMETERS = dict(hidden_layer_sizes=(128, 64), activation='relu', solver='adam', alpha=.001, batch_size=1024,
                  learning_rate_init=.001, max_iter=150, early_stopping=True, validation_fraction=.15,
                  n_iter_no_change=15, tol=.0001)


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_neural_contrast_progress.json', {'status': status, 'new_test_evaluations': 0, **values})
    print(status, values, flush=True)


@dataclass
class NormalContrastMLP:
    estimator: object
    numeric_scaler: object
    normal_standardizer: object
    numeric_features: list
    representation: str
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        x = np.clip(self.numeric_scaler.transform(frame[self.numeric_features]), -10, 10).astype(np.float32)
        if self.representation != 'raw':
            src, dst, nodes = endpoint_codes(frame)
            x = representation(graph_profiles(src, dst, x, nodes), src, dst, x, 'mean_flow')
        return score(self, x)


def score(model, x):
    output = np.empty(len(x), dtype=np.float32)
    with threadpool_limits(limits=4):
        for start in range(0, len(x), 25000):
            batch = np.clip(model.normal_standardizer.transform(x[start:start+25000]), -10, 10).astype(np.float32)
            output[start:start+len(batch)] = model.estimator.predict_proba(batch)[:, 1]
    return output


@dataclass
class ContrastNeuralFusion:
    base_reference: dict
    neural_reference: dict
    scale: str
    weight: float
    numeric_features: list
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def anomaly_score(self, frame):
        base = load_component(self.base_reference).anomaly_score(frame)
        auxiliary = load_component(self.neural_reference).anomaly_score(frame)
        if self.scale == 'percentile': auxiliary = empirical_percentile(auxiliary)
        return np.asarray((1-self.weight)*base+self.weight*auxiliary, dtype=np.float32)


def train(seed, kind):
    folder = STUDY / f'aux-{kind}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    old = read_json(folder / 'training.json')
    if old:
        assert old['plan_sha256'] == sha256(PLAN) and old['model_sha256'] == sha256(old['model_path'])
        return old
    source = BENCHMARK / 'graph_moments' / f'bank-{seed}'
    receipt = read_json(source / 'bank.json')
    assert sha256(source / 'bank.npz') == receipt['bank_sha256']
    bank = np.load(source / 'bank.npz')
    split = np.load(PROCESSED / f'split-{seed}.npz')
    ids = split['train_benign'][np.random.default_rng(seed).choice(len(split['train_benign']), 50000, replace=False)]
    np.testing.assert_array_equal(ids, bank['training_sample_source_rows'])
    assert not np.intersect1d(ids, np.r_[split['validation'], split['test']]).size
    assert read_rows(ids, ['Label']).Label.eq(0).all()
    positive = bank['sample_x'] if kind == 'raw' else representation(bank['training_profiles'], bank['training_src'], bank['training_dst'], bank['sample_x'], 'mean_flow')
    negative = positive.copy()
    rng = np.random.default_rng(seed+31000)
    blocks = [(i, i+1) for i in range(49)] if kind == 'raw' else [(0, 98), (98, 196), (196, 245)]
    permutations = {}
    for k, (low, high) in enumerate(blocks):
        permutation = rng.permutation(len(ids))
        permutations['permutation'+str(k)] = permutation
        negative[:, low:high] = positive[permutation, low:high]
    standardizer = StandardScaler().fit(positive)
    x = np.clip(standardizer.transform(np.r_[positive, negative]), -10, 10).astype(np.float32)
    y = np.r_[np.zeros(len(positive), dtype=np.int8), np.ones(len(negative), dtype=np.int8)]
    np.savez_compressed(folder / 'training_sample.npz', source_row=ids, **permutations)
    estimator = MLPClassifier(**PARAMETERS, random_state=seed)
    progress('fitting_normal_contrast_mlp', seed=seed, representation=kind, features=x.shape[1], auxiliary_rows=len(x), maximum_epochs=150)
    started = time.perf_counter()
    with threadpool_limits(limits=4): estimator.fit(x, y)
    seconds = time.perf_counter()-started
    names = read_json(PROCESSED / 'manifest.json')['edge_numeric_features']
    model = NormalContrastMLP(estimator, joblib.load(PROCESSED / f'scaler-{seed}.joblib'), standardizer, names, kind)
    model.metadata = {'seed': seed, 'protocol': NAME, 'plan_sha256': sha256(PLAN), 'training_role': 'train_benign_and_permutations',
                      'real_attack_training_rows': 0, 'normal_training_rows': len(ids), 'standardizer_fit_rows': len(ids),
                      'internal_early_stopping': '15%ofsyntheticauxiliarytrainingonly; nodeliberatedevelopmentorbenchmarktestinfit.'}
    path = folder / 'neural.joblib'; joblib.dump(model, path, compress=3)
    record = {'seed': seed, 'representation': kind, 'normal_rows': len(ids), 'synthetic_rows': len(ids), 'features': x.shape[1], 'fit_seconds': seconds,
              'iterations': estimator.n_iter_, 'loss_curve': estimator.loss_curve_, 'auxiliary_early_stopping_scores': estimator.validation_scores_,
              'model_path': str(path), 'model_sha256': sha256(path), 'sample_sha256': sha256(folder / 'training_sample.npz'),
              'split_sha256': sha256(PROCESSED / f'split-{seed}.npz'), 'bank_sha256': receipt['bank_sha256'], 'plan_sha256': sha256(PLAN),
              'process_peak_working_set_gib': psutil.Process().memory_info().peak_wset/2**30,
              'new_test_evaluations': 0, 'finished_at': datetime.now(timezone.utc).isoformat()}
    write_json(folder / 'training.json', record)
    return record


def evaluate(seed, kind, recipes, standalone):
    training = train(seed, kind)
    model = joblib.load(training['model_path']); names = model.numeric_features
    frame = read_rows(np.load(PROCESSED / f'split-{seed}.npz')['validation'], ['Label', 'Attack']+IPS+names)
    bank = np.load(BENCHMARK / 'graph_moments' / f'bank-{seed}' / 'bank.npz')
    np.testing.assert_array_equal(bank['validation_source_rows'], frame.source_row)
    x = bank['validation_x'] if kind == 'raw' else representation(bank['validation_profiles'], bank['validation_src'], bank['validation_dst'], bank['validation_x'], 'mean_flow')
    progress('scoring_neural_validation_graph', seed=seed, representation=kind)
    auxiliary = score(model, x); percentile = empirical_percentile(auxiliary)
    prior = read_json(BENCHMARK / 'copula_fusion' / f'expanded-percentile-w0.2-{seed}' / 'run.json')
    assert sha256(prior['prediction_path']) == prior['prediction_sha256'] and sha256(prior['model_path']) == prior['model_sha256']
    base = pd.read_parquet(prior['prediction_path']); np.testing.assert_array_equal(base.source_row, frame.source_row)
    rows = []
    for scale, weight in ([('standalone', 1.)] if standalone else [])+list(recipes):
        folder = STUDY / f'{kind}-{scale}-w{weight}-{seed}'
        folder.mkdir(parents=True, exist_ok=True)
        old = read_json(folder / 'run.json')
        if old:
            assert old['plan_sha256'] == sha256(PLAN) and sha256(old['model_path']) == old['model_sha256'] and sha256(old['prediction_path']) == old['prediction_sha256']
            rows.append(old); continue
        scores = auxiliary if scale == 'standalone' else np.asarray((1-weight)*base.anomaly_score.to_numpy()+weight*(percentile if scale == 'percentile' else auxiliary), dtype=np.float32)
        bundle = model if scale == 'standalone' else ContrastNeuralFusion(component(prior['model_path']), component(training['model_path']), scale, weight, names)
        bundle.threshold = threshold_500(frame.Label, scores)[0]
        bundle.metadata = {**bundle.metadata, 'seed': seed, 'plan_sha256': sha256(PLAN), 'evaluation': 'validation'}
        path = folder / 'model.joblib'; joblib.dump(bundle, path, compress=3)
        predicted = (scores > bundle.threshold).astype(np.int8)
        output = folder / 'validation_predictions.parquet'
        pd.DataFrame({'source_row': frame.source_row, 'truth': frame.Label, 'attack': frame.Attack.astype(str), 'anomaly_score': scores, 'prediction': predicted}).to_parquet(output, index=False)
        components = {} if scale == 'standalone' else {'base': bundle.base_reference, 'neural': bundle.neural_reference}
        write_json(folder / 'components.json', {'components': components, 'required_fields': IPS+names, 'classes': ['Benign', 'Attack']})
        record = {'id': f'neural_contrast-{kind}-{scale}-w{weight}-{seed}', 'benchmark': NAME, 'model': 'normal_neural_contrast',
                  'seed': seed, 'representation': kind, 'neural_scale': scale, 'neural_weight': weight, 'evaluation': 'validation', 'status': 'complete',
                  'metrics': binary_metrics(frame.Label, scores, bundle.threshold), 'threshold': bundle.threshold, 'evaluation_rows': len(frame),
                  'infiltration_detection_fraction': float(predicted[frame.Attack.astype(str).eq('Infilteration')].mean()),
                  'model_path': str(path), 'model_sha256': sha256(path), 'prediction_path': str(output), 'prediction_sha256': sha256(output),
                  'training_source': training, 'components': components, 'plan_sha256': sha256(PLAN), 'new_test_evaluations': 0,
                  'sota_claim_allowed': False, 'finished_at': datetime.now(timezone.utc).isoformat()}
        write_json(folder / 'run.json', record); rows.append(record)
        print(record['id'], record['metrics']['macro_f1'], record['infiltration_detection_fraction'], flush=True)
    progress('cold_replaying_neural_auxiliary', seed=seed, representation=kind)
    np.testing.assert_array_equal(joblib.load(training['model_path']).anomaly_score(frame[IPS+names]), auxiliary)
    return rows


def run():
    pa.set_cpu_count(4)
    plan = {'benchmark': NAME, 'study': 'post-first-test-normal-neural-contrast-v1', 'screening_seed': 42, 'representations': KINDS,
            'scales': SCALES, 'weights': WEIGHTS, 'normal_rows': 50000, 'synthetic_rows': 50000, 'parameters': {**PARAMETERS, 'hidden_layer_sizes': [128, 64]},
            'auxiliary_task': 'Normal50ksample versus49independentcolumnpermutations(raw) or3independentendpoint/flowblocks(graph245). RNGseed+31000. Zerorealattacktraining.',
            'preprocessing': 'PublishedNormaltrainMinMaxandclip[-10,10];245graphmeanfeaturesaspreviouslyaudited;StandardScalerfitonlypositiveNormal50k,theninternalclip[-10,10].',
            'early_stopping': 'sklearnMLPinternalstratified15%auxiliarytraining;max150epochs,noofficialvalidation/testdata.',
            'screening_recipes': 22, 'maximum_validation_recipes': 25, 'maximum_new_fits': 5,
            'selection': 'TwofixedstandaloneMLPs plus20fusions. SelectbestMacro-F1thenAP amongfusion>=base+.00025 andinfiltrationrecall>=base+.03. Freezeonekind/scale/weightbefore2025/2026/24;else stop22.',
            'confirmation_seeds': [2025, 2026, 24], 'project_mean_seeds': [42, 2025, 2026],
            'main_freeze_gate': 'Projectmean>=copulabase+.0005 andoriginalgraphfusion+.001;eachmatchingseedMacro-F1>=base-.0005;meaninfiltrationrecall>=base+.05;meanAP>=base-.0005. Noautomatictestscoring.',
            'threshold': 'Exactly500float32min/max validationthresholds,firstmaximum binaryMacro-F1,strictgreater.',
            'source_sha256': sha256(Path(__file__)), 'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'),
            'dependencies_sha256': {n: sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_graph_moments.py', 'nf_cic2018_dns_density.py', 'nf_cic2018_rank_calibration.py', 'nf_extension.py']},
            'prior_test_rounds': 1, 'prior_test_metric_records': 14, 'new_test_evaluations': 0, 'sota_claim_allowed': False,
            'resource_budget': 'CPU4threads,22GiB process tree,2hours; zero boosting trials.', 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN); assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at')
    else: write_json(PLAN, plan)
    rows = []
    for kind in KINDS: rows.extend(evaluate(42, kind, [(s, w) for s in SCALES for w in WEIGHTS], True))
    base = read_json(BENCHMARK / 'copula_fusion/expanded-percentile-w0.2-42/run.json')
    passing = [r for r in rows if r['neural_scale'] != 'standalone' and r['metrics']['macro_f1'] >= base['metrics']['macro_f1']+.00025
               and r['infiltration_detection_fraction'] >= base['infiltration_detection_fraction']+.03]
    if not passing:
        result = {'status': 'screen_rejected', 'validation_recipes': 22, 'run_ids': [r['id'] for r in rows], 'freeze_eligible': False,
                  'reason': 'NoMLPfusionmet bothfixedscreeninggates.'}
    else:
        chosen = max(passing, key=lambda r: (r['metrics']['macro_f1'], r['metrics']['pr_auc_average_precision']))
        selected = {k: chosen[k] for k in ['id', 'representation', 'neural_scale', 'neural_weight']}
        path = STUDY / 'selection.json'; selection = {'recipe': selected, 'plan_sha256': sha256(PLAN)}
        if path.exists(): assert read_json(path) == selection
        else: write_json(path, selection)
        for seed in [2025, 2026, 24]: rows.extend(evaluate(seed, chosen['representation'], [(chosen['neural_scale'], chosen['neural_weight'])], False))
        matched = [r for r in rows if all(r[k] == chosen[k] for k in ['representation', 'neural_scale', 'neural_weight'])]
        values, previous, original, gains, recall_gains, ap_gains = [], [], [], [], [], []
        names = read_json(PROCESSED / 'manifest.json')['edge_numeric_features']
        for r in matched:
            frame = read_rows(np.load(PROCESSED / f"split-{r['seed']}.npz")['validation'], IPS+names)
            np.testing.assert_array_equal(joblib.load(r['model_path']).anomaly_score(frame), pd.read_parquet(r['prediction_path']).anomaly_score)
            if r['seed'] not in [42, 2025, 2026]: continue
            b = read_json(BENCHMARK / 'copula_fusion' / f"expanded-percentile-w0.2-{r['seed']}" / 'run.json')
            values.append(r['metrics']['macro_f1']); previous.append(b['metrics']['macro_f1']); gains.append(values[-1]-previous[-1])
            original.append(read_json(BENCHMARK / 'graph_fusion' / f"w0.2-{r['seed']}" / 'run.json')['metrics']['macro_f1'])
            recall_gains.append(r['infiltration_detection_fraction']-b['infiltration_detection_fraction'])
            ap_gains.append(r['metrics']['pr_auc_average_precision']-b['metrics']['pr_auc_average_precision'])
        assert len(rows) == 25 and len(values) == 3
        result = {'status': 'complete', 'selected_recipe': selected, 'validation_recipes': 25, 'run_ids': [r['id'] for r in rows],
                  'project_mean_macro_f1': float(np.mean(values)), 'project_sample_std_macro_f1': float(np.std(values, ddof=1)),
                  'matching_seed_gains': gains, 'mean_infiltration_recall_gain': float(np.mean(recall_gains)),
                  'freeze_eligible': bool(np.mean(values) >= np.mean(previous)+.0005 and np.mean(values) >= np.mean(original)+.001
                                          and min(gains) >= -.0005 and np.mean(recall_gains) >= .05 and np.mean(ap_gains) >= -.0005)}
    result.update(plan_sha256=sha256(PLAN), new_test_evaluations=0, sota_claim_allowed=False)
    write_json(RESEARCH / 'nf_cic2018_neural_contrast_validation.json', result)
    progress(result['status'], **{k: v for k, v in result.items() if k != 'status'})
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_neural_contrast import run
    run()

"""Training-OOF breakpoint decision thresholds for weak attack classes."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold

from .confusion_focus import WEAK
from .data import CLASSES, load_development
from .ensembles import macro_fast
from .io import read_json, sha256, write_json
from .macro_decoder import fit_calibrator, log_features
from .metrics import evaluate
from .modeling import load_bundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN = RESEARCH / 'weak_thresholds_plan.json'
BASES = {
    'identity': 'macro_decoder-v1-identity-affine_gradient-w1.0-42',
    'calibrated': 'macro_decoder-v1-logistic_log_probabilities_C1-affine_gradient-w1.0-42',
}
REFERENCE = 'retrieval_fusion-42-5840236'


def coordinate_fit(y, p, class_ids, penalty, rounds=4, bound=2.):
    """Search single-class winner breakpoints, verifying every accepted update."""
    n, k = p.shape
    logp = np.log(np.clip(p, 1e-12, 1))
    bias = np.zeros(k)
    support = np.bincount(y, minlength=k)
    initial = macro_fast(y, logp.argmax(axis=1))
    best = initial
    history = []
    for sweep in range(rounds):
        changed = False
        for c in class_ids:
            scores = logp + bias
            scores[:, c] = -np.inf
            other = scores.argmax(axis=1)
            thresholds = scores[np.arange(n), other] - logp[:, c]
            order = np.argsort(thresholds, kind='stable')
            ordered_t = thresholds[order]
            ordered_y, ordered_other = y[order], other[order]
            # Baseline: class c loses every query; add changes for each prefix.
            pred_counts = np.bincount(other, minlength=k).astype(float)
            true_positive = np.bincount(y[y == other], minlength=k).astype(float)
            cumulative_other = np.stack([np.cumsum(ordered_other == j) for j in range(k)], axis=1)
            cumulative_tp_loss = np.stack([np.cumsum((ordered_other == j) & (ordered_y == j)) for j in range(k)], axis=1)
            counts = pred_counts - cumulative_other
            counts[:, c] = np.arange(1, n + 1)
            tp = true_positive - cumulative_tp_loss
            tp[:, c] = np.cumsum(ordered_y == c)
            f1 = np.divide(2 * tp, support + counts, out=np.zeros_like(tp), where=(support + counts) > 0).mean(axis=1)
            # Midpoints exclude ties and numerical near-ties; no rows are split by position.
            gaps = np.r_[np.diff(ordered_t), np.inf]
            candidates = ordered_t + np.minimum(gaps / 2, 1e-6)
            valid = (gaps > 1e-10) & (candidates >= -bound) & (candidates <= bound)
            objectives = f1 - penalty * (np.square(bias).sum() - bias[c]**2 + candidates**2)
            objectives[~valid] = -np.inf
            candidate_ids = np.argsort(objectives)[-5:][::-1]
            old_bias = bias[c]
            old_objective = best - penalty * np.square(bias).sum()
            winner = old_bias
            winner_score = best
            for candidate_id in candidate_ids:
                if not np.isfinite(objectives[candidate_id]):
                    continue
                bias[c] = candidates[candidate_id]
                score = macro_fast(y, (logp + bias).argmax(axis=1))
                actual_objective = score - penalty * np.square(bias).sum()
                if actual_objective > old_objective + 1e-8:
                    old_objective = actual_objective
                    winner, winner_score = bias[c], score
            bias[c] = winner
            changed |= winner != old_bias
            best = winner_score
        history.append({'sweep': sweep, 'training_oof_macro_f1': best, 'bias': bias.tolist()})
        if not changed:
            break
    return bias, {'initial_training_oof_macro_f1': initial, 'final_training_oof_macro_f1': best, 'history': history}


@dataclass
class WeakThresholdBundle:
    base_path: str
    base_sha256: str
    reference_path: str
    reference_sha256: str
    bias: np.ndarray
    weight: float
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = True
    metadata: dict = field(default_factory=dict)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ['_base', '_reference']}

    def predict_proba(self, frame):
        if not hasattr(self, '_base'):
            for path, checksum in [(self.base_path, self.base_sha256), (self.reference_path, self.reference_sha256)]:
                if sha256(resolve_record_path(path)) != checksum:
                    raise ValueError('Weak threshold model dependency changed')
            self._base = load_bundle(self.base_path)
            self._reference = load_bundle(self.reference_path)
        q = softmax(np.log(np.clip(self._base.predict_proba(frame), 1e-12, 1)) + self.bias, axis=1)
        return (1 - self.weight) * self._reference.predict_proba(frame) + self.weight * q


def run():
    started = time.perf_counter()
    records = {name: read_json(ARTIFACTS / 'runs' / run_id / 'run.json') for name, run_id in BASES.items()}
    reference = read_json(ARTIFACTS / 'runs' / REFERENCE / 'run.json')
    evidence = read_json(RESEARCH / 'ensemble_development.json')
    path = next(p for p in (ARTIFACTS / 'predictions').glob('oof-*.npz') if sha256(p) == evidence['oof_sha256'])
    plan = {'study': 'unsw-weak-thresholds-v1', 'base_run_ids': BASES, 'reference_run_id': REFERENCE,
        'base_model_sha256': {n: sha256(resolve_record_path(r['model_path'])) for n, r in records.items()},
        'reference_model_sha256': sha256(resolve_record_path(reference['model_path'])), 'oof_sha256': sha256(path),
        'target_classes': WEAK, 'penalties': [0., .0001], 'weights': [.25, .5, .75, 1.],
        'maximum_coordinate_sweeps': 4, 'absolute_log_bias_bound': 2., 'total_development_recipes': 16,
        'optimization': 'Single-class log-score breakpoints, tied thresholds never split; actual training-OOF objective verifies each update',
        'calibration': 'Repeat original3-fold cross-calibration on training OOF, then reuse fixed deployed full calibrator',
        'selection': 'Random validation only; promotion requires gain>=.002 over registered reference then independent group/order and seed confirmation',
        'official_test_opened_in_this_campaign': False, 'first_official_test_previously_opened': True,
        'source_sha256': sha256(Path(__file__)), 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        if any(old.get(k) != v for k, v in plan.items() if k != 'declared_at'):
            raise ValueError('Weak threshold plan changed')
    else:
        write_json(PLAN, plan)
    train, val, schema = load_development()
    y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    saved = np.load(path)
    np.testing.assert_array_equal(saved['source_id'], train.id)
    np.testing.assert_array_equal(saved['truth'], y)
    training_p = saved['probabilities'].reshape(len(train), len(evidence['source_run_ids']), len(CLASSES)).mean(axis=1).astype(float)
    reference_pred = pd.read_parquet(resolve_record_path(reference['prediction_path']))
    np.testing.assert_array_equal(reference_pred.source_id, val.id)
    np.testing.assert_array_equal(reference_pred.truth, truth)
    reference_p = reference_pred[['p_' + c for c in CLASSES]].to_numpy()
    published = []
    for name, source in records.items():
        base = load_bundle(source['model_path'])
        oof_p = training_p.copy()
        if name == 'calibrated':
            cache = ARTIFACTS / 'benchmarks/unsw-weak-thresholds-v1/cross_calibrated_training.npz'
            if cache.exists():
                cached = np.load(cache)
                np.testing.assert_array_equal(cached['source_id'], train.id)
                np.testing.assert_array_equal(cached['truth'], y)
                if str(cached['plan_sha256']) != sha256(PLAN):
                    raise ValueError('Cross-calibration cache plan changed')
                oof_p = cached['probabilities']
            else:
                oof_p = np.zeros_like(training_p)
                for fit, hold in StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(training_p, y):
                    calibration = fit_calibrator(training_p[fit], y[fit])
                    oof_p[hold] = calibration.predict_proba(log_features(training_p[hold]))
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, source_id=train.id.to_numpy(), truth=y, probabilities=oof_p, plan_sha256=sha256(PLAN))
        oof_p = softmax((oof_p * base.slope + base.intercept) / base.temperature, axis=1)
        validation_pred = pd.read_parquet(resolve_record_path(source['prediction_path']))
        np.testing.assert_array_equal(validation_pred.source_id, val.id)
        np.testing.assert_array_equal(validation_pred.truth, truth)
        validation_p = validation_pred[['p_' + c for c in CLASSES]].to_numpy()
        for penalty in plan['penalties']:
            bias, details = coordinate_fit(y, oof_p, [CLASSES.index(c) for c in WEAK], penalty)
            q = softmax(np.log(np.clip(validation_p, 1e-12, 1)) + bias, axis=1)
            for weight in plan['weights']:
                run_id = f'weak_thresholds-v1-{name}-r{penalty}-w{weight}-42'
                destination = ARTIFACTS / 'runs' / run_id / 'run.json'
                old = read_json(destination)
                if old and old.get('status') == 'complete':
                    if old['plan_sha256'] != sha256(PLAN):
                        raise ValueError('Saved threshold recipe plan changed')
                    for p, checksum in [(old['model_path'], old['model_sha256']), (old['prediction_path'], old['prediction_sha256'])]:
                        if sha256(resolve_record_path(p)) != checksum:
                            raise ValueError('Threshold artifact changed')
                    published.append(old)
                    continue
                p = (1 - weight) * reference_p + weight * q
                model = WeakThresholdBundle(source['model_path'], plan['base_model_sha256'][name], reference['model_path'],
                    plan['reference_model_sha256'], bias, weight, schema['features'], metadata={'evaluation': 'validation', 'plan_sha256': sha256(PLAN)})
                model_path = ARTIFACTS / 'models' / (run_id + '.joblib')
                joblib.dump(model, model_path, compress=3)
                actual = joblib.load(model_path).predict_proba(val.iloc[:131])
                np.testing.assert_allclose(actual, p[:131], atol=2e-7, rtol=0)
                predictions = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth, 'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
                for i, c in enumerate(CLASSES):
                    predictions['p_' + c] = p[:, i]
                prediction_path = ARTIFACTS / 'predictions' / (run_id + '.parquet')
                predictions.to_parquet(prediction_path, index=False)
                r = {'id': run_id, 'model': 'weak_class_thresholds', 'study': plan['study'], 'status': 'complete',
                    'evaluation': 'validation', 'seed': 42, 'calibration': name, 'penalty': penalty, 'weight': weight, 'bias': bias,
                    'training_oof_details': details, 'metrics': evaluate(truth, p, CLASSES), 'plan_sha256': sha256(PLAN),
                    'model_path': str(model_path), 'model_sha256': sha256(model_path), 'model_bytes': model_path.stat().st_size,
                    'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path),
                    'source_run_ids': [source['id'], REFERENCE], 'raw_feature_count': 42, 'feature_count': 55, 'engineered': True,
                    'train_rows': len(train), 'evaluation_rows': len(val), 'official_test_opened_in_this_campaign': False,
                    'sota_status': 'not_verified', 'started_at': datetime.now(timezone.utc).isoformat(),
                    'finished_at': datetime.now(timezone.utc).isoformat(), 'reproduction': 'python -m flowscope.weak_thresholds'}
                write_json(destination, r)
                published.append(r)
                print({'id': run_id, 'macro_f1': r['metrics']['macro_f1']}, flush=True)
    best = max(published, key=lambda r: r['metrics']['macro_f1'])
    result = {'status': 'complete', 'development_recipes': len(published), 'best_run_id': best['id'],
        'best_macro_f1': best['metrics']['macro_f1'], 'margin_over_original_reference': best['metrics']['macro_f1'] - reference['metrics']['macro_f1'],
        'eligible_for_group_order_confirmation': best['metrics']['macro_f1'] >= reference['metrics']['macro_f1'] + .002,
        'elapsed_seconds': time.perf_counter() - started, 'plan_sha256': sha256(PLAN), 'official_test_opened_in_this_campaign': False}
    write_json(RESEARCH / 'weak_thresholds_development.json', result)
    return result


if __name__ == '__main__':
    import_module('flowscope.weak_thresholds').run()

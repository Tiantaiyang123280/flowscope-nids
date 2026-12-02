"""OOF-only posterior calibration and affine Macro-F1 decision optimization.

The affine decoder is a finite empirical heuristic inspired by confusion-matrix
gradient plug-in classifiers. No claim of finding the global optimal decoder.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .data import CLASSES, load_development
from .ensembles import macro_fast
from .io import read_json, write_json, sha256
from .metrics import evaluate
from .modeling import load_bundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

REFERENCE = 'retrieval_fusion-42-5840236'
PLAN = RESEARCH / 'macro_decoder_plan.json'


def log_features(p):
    return np.log(np.clip(p, 1e-8, 1))


def fit_calibrator(p, y):
    model = LogisticRegression(C=1., max_iter=1000, random_state=42)
    with threadpool_limits(limits=4):
        model.fit(log_features(p), y)
    if not np.array_equal(model.classes_, np.arange(p.shape[1])):
        raise ValueError('Calibration class mapping changed')
    return model


def affine_fit(y, p, max_iterations=20):
    """Fit class slope/intercept by finite gradient proposals on training OOF."""
    k = p.shape[1]
    a, b = np.ones(k), np.zeros(k)
    pred = p.argmax(axis=1)
    best = macro_fast(y, pred)
    initial = best
    pi = np.bincount(y, minlength=k) / len(y)
    history = []
    for iteration in range(max_iterations):
        rho = np.bincount(pred, minlength=k) / len(y)
        tp = np.bincount(y[y == pred], minlength=k) / len(y)
        proposal_a = 1 / np.maximum(pi + rho, 1e-12)
        proposal_b = -tp / np.maximum(pi + rho, 1e-12)**2
        scale = np.exp(np.log(proposal_a).mean())
        proposal_a /= scale
        proposal_b /= scale
        winner = None
        for step in [1., .5, .25, .125, .0625]:
            candidate_a = (1 - step) * a + step * proposal_a
            candidate_b = (1 - step) * b + step * proposal_b
            candidate_pred = (p * candidate_a + candidate_b).argmax(axis=1)
            score = macro_fast(y, candidate_pred)
            if score > best + 1e-7:
                best = score
                winner = (candidate_a, candidate_b, candidate_pred, step)
        if winner is None:
            break
        a, b, pred, step = winner
        history.append({'iteration': iteration, 'step': step, 'training_oof_macro_f1': best})
    return a, b, {'initial_training_oof_macro_f1': initial, 'final_training_oof_macro_f1': best, 'history': history}


def temperature_fit(y, scores):
    def objective(log_temperature):
        z = scores / np.exp(log_temperature)
        return float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(y)), y]))
    result = minimize_scalar(objective, bounds=(-4, 4), method='bounded', options={'maxiter': 50})
    return float(np.exp(result.x))


@dataclass
class MacroDecisionBundle:
    source_paths: list
    source_sha256: list
    calibrator: object
    slope: np.ndarray
    intercept: np.ndarray
    temperature: float
    affine: bool
    reference_path: str
    reference_sha256: str
    decision_weight: float
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = True
    metadata: dict = field(default_factory=dict)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ['_models', '_reference']}

    def predict_proba(self, frame):
        if not hasattr(self, '_models'):
            for path, checksum in zip(self.source_paths + [self.reference_path], self.source_sha256 + [self.reference_sha256]):
                if sha256(resolve_record_path(path)) != checksum:
                    raise ValueError('Macro-F1 decoder model dependency changed')
            self._models = [load_bundle(p) for p in self.source_paths]
            self._reference = load_bundle(self.reference_path)
        p = np.mean([model.predict_proba(frame) for model in self._models], axis=0)
        if self.calibrator is not None:
            p = self.calibrator.predict_proba(log_features(p))
        if self.affine:
            p = softmax((p * self.slope + self.intercept) / self.temperature, axis=1)
        return (1 - self.decision_weight) * self._reference.predict_proba(frame) + self.decision_weight * p


def run():
    started = time.perf_counter()
    evidence = read_json(RESEARCH / 'ensemble_development.json')
    oof_path = next(p for p in (ARTIFACTS / 'predictions').glob('oof-*.npz') if sha256(p) == evidence['oof_sha256'])
    sources = [read_json(ARTIFACTS / 'runs' / run_id / 'run.json') for run_id in evidence['source_run_ids']]
    reference = read_json(ARTIFACTS / 'runs' / REFERENCE / 'run.json')
    plan = {'study': 'unsw-macro-decoder-v1', 'source_run_ids': evidence['source_run_ids'],
        'source_model_sha256': [sha256(resolve_record_path(r['model_path'])) for r in sources],
        'oof_sha256': sha256(oof_path), 'reference_run_id': REFERENCE,
        'reference_model_sha256': sha256(resolve_record_path(reference['model_path'])),
        'calibration': ['identity', 'logistic_log_probabilities_C1'], 'decisions': ['argmax', 'affine_gradient'],
        'calibration_crossfit': 'StratifiedKFold3shuffle42 on development-training OOF predictions; full calibrator refit only after cross-calibration',
        'decision_weights': [.0, .25, .5, .75, 1.], 'maximum_affine_iterations': 20,
        'affine_line_search': [1., .5, .25, .125, .0625],
        'temperature': 'Training OOF NLL, scalar bounded log-temperature[-4,4]; preserves standalone argmax',
        'total_development_recipes': 20, 'fitting_scope': 'Only development training labels and held-out base-model OOF probabilities',
        'promotion': 'Random validation gain >=.002 over reference, then group/order and three-seed development confirmation before a separately frozen test cohort',
        'official_test_opened_in_this_campaign': False, 'first_official_test_previously_opened': True,
        'boosting_hyperparameter_trials_added': 0, 'source_sha256': sha256(Path(__file__)),
        'reference_paper': 'https://arxiv.org/abs/1501.00287', 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        if any(old.get(k) != v for k, v in plan.items() if k != 'declared_at'):
            raise ValueError('Macro-F1 decoder plan changed')
    else:
        write_json(PLAN, plan)
    train, val, schema = load_development()
    training_y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    saved = np.load(oof_path)
    np.testing.assert_array_equal(saved['source_id'], train.id)
    np.testing.assert_array_equal(saved['truth'], training_y)
    training_p = saved['probabilities'].reshape(len(train), len(sources), len(CLASSES)).mean(axis=1).astype(float)
    val_p = []
    truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    for r in sources + [reference]:
        predictions = pd.read_parquet(resolve_record_path(r['prediction_path']))
        np.testing.assert_array_equal(predictions.source_id, val.id)
        np.testing.assert_array_equal(predictions.truth, truth)
        val_p.append(predictions[['p_' + c for c in CLASSES]].to_numpy())
    base_p = np.mean(val_p[:-1], axis=0)
    reference_p = val_p[-1]
    records = []
    for calibration in plan['calibration']:
        calibrator = None
        cross_p = training_p
        validation_p = base_p
        if calibration != 'identity':
            cross_p = np.zeros_like(training_p)
            for fit, hold in StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(training_p, training_y):
                fitted = fit_calibrator(training_p[fit], training_y[fit])
                cross_p[hold] = fitted.predict_proba(log_features(training_p[hold]))
            calibrator = fit_calibrator(training_p, training_y)
            validation_p = calibrator.predict_proba(log_features(base_p))
        for decision in plan['decisions']:
            a, b, details = np.ones(10), np.zeros(10), {}
            temperature = 1.
            candidate_p = validation_p
            if decision == 'affine_gradient':
                a, b, details = affine_fit(training_y, cross_p, plan['maximum_affine_iterations'])
                temperature = temperature_fit(training_y, cross_p * a + b)
                candidate_p = softmax((validation_p * a + b) / temperature, axis=1)
            for weight in plan['decision_weights']:
                run_id = f'macro_decoder-v1-{calibration}-{decision}-w{weight}-42'
                destination = ARTIFACTS / 'runs' / run_id / 'run.json'
                old = read_json(destination)
                if old and old.get('status') == 'complete':
                    if old['plan_sha256'] != sha256(PLAN):
                        raise ValueError('Saved decoder recipe belongs to a different plan')
                    for p, checksum in [(old['model_path'], old['model_sha256']), (old['prediction_path'], old['prediction_sha256'])]:
                        if sha256(resolve_record_path(p)) != checksum:
                            raise ValueError('Saved decoder evidence changed')
                    records.append(old)
                    continue
                proba = (1 - weight) * reference_p + weight * candidate_p
                model = MacroDecisionBundle([r['model_path'] for r in sources], plan['source_model_sha256'],
                    calibrator, a, b, temperature, decision == 'affine_gradient', reference['model_path'],
                    plan['reference_model_sha256'], weight, schema['features'], metadata={'evaluation': 'validation', 'plan_sha256': sha256(PLAN)})
                model_path = ARTIFACTS / 'models' / (run_id + '.joblib')
                joblib.dump(model, model_path, compress=3)
                actual = joblib.load(model_path).predict_proba(val.iloc[:131])
                np.testing.assert_allclose(actual, proba[:131], rtol=0, atol=2e-7)
                predictions = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth,
                    'prediction': proba.argmax(axis=1), 'confidence': proba.max(axis=1)})
                for i, c in enumerate(CLASSES):
                    predictions['p_' + c] = proba[:, i]
                pred_path = ARTIFACTS / 'predictions' / (run_id + '.parquet')
                predictions.to_parquet(pred_path, index=False)
                record = {'id': run_id, 'model': 'macro_f1_decoder', 'status': 'complete', 'evaluation': 'validation',
                    'seed': 42, 'study': plan['study'], 'calibration': calibration, 'decision': decision,
                    'decision_weight': weight, 'temperature': temperature, 'slope': a, 'intercept': b,
                    'training_oof_details': details, 'metrics': evaluate(truth, proba, CLASSES), 'plan_sha256': sha256(PLAN),
                    'raw_feature_count': 42, 'feature_count': 55, 'engineered': True, 'train_rows': len(train), 'evaluation_rows': len(val),
                    'model_path': str(model_path), 'model_sha256': sha256(model_path), 'model_bytes': model_path.stat().st_size,
                    'prediction_path': str(pred_path), 'prediction_sha256': sha256(pred_path),
                    'actual_save_load_max_difference': float(np.max(np.abs(actual - proba[:131]))),
                    'probability_semantics': 'Normalized class decision scores; affine temperature fitted on training OOF',
                    'source_run_ids': [r['id'] for r in sources] + [REFERENCE], 'official_test_opened_in_this_campaign': False,
                    'sota_status': 'not_verified', 'started_at': datetime.now(timezone.utc).isoformat(),
                    'finished_at': datetime.now(timezone.utc).isoformat(), 'reproduction': 'python -m flowscope.macro_decoder'}
                write_json(destination, record)
                records.append(record)
                print({'id': run_id, 'macro_f1': record['metrics']['macro_f1']}, flush=True)
    best = max(records, key=lambda r: r['metrics']['macro_f1'])
    result = {'status': 'complete', 'development_recipes': len(records), 'best_run_id': best['id'],
        'best_macro_f1': best['metrics']['macro_f1'], 'reference_macro_f1': reference['metrics']['macro_f1'],
        'margin': best['metrics']['macro_f1'] - reference['metrics']['macro_f1'],
        'eligible_for_group_order_confirmation': best['metrics']['macro_f1'] >= reference['metrics']['macro_f1'] + .002,
        'elapsed_seconds': time.perf_counter() - started, 'plan_sha256': sha256(PLAN),
        'official_test_opened_in_this_campaign': False,
        'ranking': sorted([{'id': r['id'], 'macro_f1': r['metrics']['macro_f1']} for r in records], key=lambda r: r['macro_f1'], reverse=True)}
    write_json(RESEARCH / 'macro_decoder_development.json', result)
    return result


if __name__ == '__main__':
    import_module('flowscope.macro_decoder').run()

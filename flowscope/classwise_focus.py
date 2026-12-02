"""Training-OOF class competence fusion of complementary weak-class decoders."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import precision_recall_fscore_support

from .data import CLASSES, load_development
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .modeling import load_bundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

IDS = ['weak_thresholds-v1-identity-r0.0001-w1.0-42', 'weak_thresholds-v1-calibrated-r0.0001-w1.0-42']
REFERENCE = 'retrieval_fusion-42-5840236'
PLAN = RESEARCH / 'classwise_focus_plan.json'


def fuse(probabilities, weights):
    q = sum(p * w for p, w in zip(probabilities, weights))
    return q / q.sum(axis=1, keepdims=True)


@dataclass
class ClasswiseFocusBundle:
    paths: list
    sha256s: list
    weights: np.ndarray
    reference_path: str
    reference_sha256: str
    mix: float
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = True
    metadata: dict = field(default_factory=dict)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ['_models', '_reference']}

    def predict_proba(self, frame):
        if not hasattr(self, '_models'):
            for p, checksum in zip(self.paths + [self.reference_path], self.sha256s + [self.reference_sha256]):
                if sha256(resolve_record_path(p)) != checksum:
                    raise ValueError('Classwise fusion dependency changed')
            self._models = [load_bundle(p) for p in self.paths]
            self._reference = load_bundle(self.reference_path)
        q = fuse([m.predict_proba(frame) for m in self._models], self.weights)
        return (1 - self.mix) * self._reference.predict_proba(frame) + self.mix * q


def run():
    started = time.perf_counter()
    sources = [read_json(ARTIFACTS / 'runs' / i / 'run.json') for i in IDS]
    reference = read_json(ARTIFACTS / 'runs' / REFERENCE / 'run.json')
    evidence = read_json(RESEARCH / 'ensemble_development.json')
    oof_path = next(p for p in (ARTIFACTS / 'predictions').glob('oof-*.npz') if sha256(p) == evidence['oof_sha256'])
    calibration_path = ARTIFACTS / 'benchmarks/unsw-weak-thresholds-v1/cross_calibrated_training.npz'
    plan = {'study': 'unsw-classwise-focus-v1', 'source_run_ids': IDS, 'source_model_sha256': [sha256(resolve_record_path(r['model_path'])) for r in sources],
        'reference_id': REFERENCE, 'reference_sha256': sha256(resolve_record_path(reference['model_path'])),
        'oof_sha256': sha256(oof_path), 'cross_calibration_sha256': sha256(calibration_path),
        'gating': ['hard_training_class_f1_winner', 'class_f1_softmax_temperature0.02', 'class_f1_softmax_temperature0.1'],
        'reference_mixes': [.5, 1.], 'fixed_global_calibrated_weights': [.1, .25, .5, .75, .9], 'development_recipes': 11,
        'fitting_scope': 'Class F1 competence from previously cross-calibrated TRAINING OOF outputs only; no outer validation fitting',
        'source_selection': 'Two complementary candidates selected from earlier disclosed development results',
        'promotion': 'Random Macro-F1>=.6778266717224057 with both Analysis/Backdoor F1 no lower than original reference; group/order and seeds next',
        'official_test_opened_in_this_campaign': False, 'first_official_test_previously_opened': True,
        'source_sha256': sha256(Path(__file__)), 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        if any(old.get(k) != v for k, v in plan.items() if k != 'declared_at'):
            raise ValueError('Classwise fusion plan changed')
    else:
        write_json(PLAN, plan)
    train, val, schema = load_development()
    saved = np.load(oof_path)
    calibration = np.load(calibration_path)
    y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    for cached in [saved, calibration]:
        np.testing.assert_array_equal(cached['source_id'], train.id)
        np.testing.assert_array_equal(cached['truth'], y)
    initial = saved['probabilities'].reshape(len(train), len(evidence['source_run_ids']), len(CLASSES)).mean(axis=1).astype(float)
    training_outputs, validation_outputs = [], []
    truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    for i, r in enumerate(sources):
        threshold = load_bundle(r['model_path'])
        decoder = load_bundle(threshold.base_path)
        posterior = initial if i == 0 else calibration['probabilities']
        q = softmax((posterior * decoder.slope + decoder.intercept) / decoder.temperature, axis=1)
        q = softmax(np.log(np.clip(q, 1e-12, 1)) + threshold.bias, axis=1)
        training_outputs.append(q)
        prediction = pd.read_parquet(resolve_record_path(r['prediction_path']))
        np.testing.assert_array_equal(prediction.source_id, val.id)
        np.testing.assert_array_equal(prediction.truth, truth)
        validation_outputs.append(prediction[['p_' + c for c in CLASSES]].to_numpy())
    competence = np.stack([precision_recall_fscore_support(y, q.argmax(axis=1), labels=np.arange(10), zero_division=0)[2] for q in training_outputs])
    winner = np.zeros_like(competence)
    winner[competence.argmax(axis=0), np.arange(10)] = 1
    policies = [('hard', winner), ('soft002', softmax(competence / .02, axis=0)), ('soft01', softmax(competence / .1, axis=0))]
    recipes = [(name, w, mix) for name, w in policies for mix in plan['reference_mixes']]
    recipes += [(f'global{w}', np.tile([[1 - w], [w]], (1, 10)), 1.) for w in plan['fixed_global_calibrated_weights']]
    reference_predictions = pd.read_parquet(resolve_record_path(reference['prediction_path']))
    np.testing.assert_array_equal(reference_predictions.source_id, val.id)
    np.testing.assert_array_equal(reference_predictions.truth, truth)
    reference_p = reference_predictions[['p_' + c for c in CLASSES]].to_numpy()
    rows = []
    for name, weights, mix in recipes:
        run_id = f'classwise_focus-v1-{name}-m{mix}-42'
        destination = ARTIFACTS / 'runs' / run_id / 'run.json'
        old = read_json(destination)
        if old and old.get('status') == 'complete':
            if old['plan_sha256'] != sha256(PLAN):
                raise ValueError('Classwise fusion recipe plan changed')
            for p, checksum in [(old['model_path'], old['model_sha256']), (old['prediction_path'], old['prediction_sha256'])]:
                if sha256(resolve_record_path(p)) != checksum:
                    raise ValueError('Classwise fusion artifact changed')
            rows.append(old); continue
        p = (1 - mix) * reference_p + mix * fuse(validation_outputs, weights)
        model = ClasswiseFocusBundle([r['model_path'] for r in sources], plan['source_model_sha256'], weights,
            reference['model_path'], plan['reference_sha256'], mix, schema['features'], metadata={'evaluation': 'validation', 'plan_sha256': sha256(PLAN)})
        model_path = ARTIFACTS / 'models' / (run_id + '.joblib')
        joblib.dump(model, model_path, compress=3)
        actual = joblib.load(model_path).predict_proba(val.iloc[:131])
        np.testing.assert_allclose(actual, p[:131], atol=2e-7, rtol=0)
        prediction = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth, 'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
        for c, label in enumerate(CLASSES):
            prediction['p_' + label] = p[:, c]
        prediction_path = ARTIFACTS / 'predictions' / (run_id + '.parquet')
        prediction.to_parquet(prediction_path, index=False)
        r = {'id': run_id, 'model': 'classwise_competence_fusion', 'study': plan['study'], 'status': 'complete', 'evaluation': 'validation', 'seed': 42,
            'weights': weights, 'reference_mix': mix, 'training_oof_competence': competence, 'metrics': evaluate(truth, p, CLASSES),
            'plan_sha256': sha256(PLAN), 'model_path': str(model_path), 'model_sha256': sha256(model_path), 'model_bytes': model_path.stat().st_size,
            'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path), 'source_run_ids': IDS + [REFERENCE],
            'raw_feature_count': 42, 'feature_count': 55, 'engineered': True, 'train_rows': len(train), 'evaluation_rows': len(val),
            'official_test_opened_in_this_campaign': False, 'sota_status': 'not_verified',
            'started_at': datetime.now(timezone.utc).isoformat(), 'finished_at': datetime.now(timezone.utc).isoformat(), 'reproduction': 'python -m flowscope.classwise_focus'}
        write_json(destination, r); rows.append(r)
        print({'id': run_id, 'macro_f1': r['metrics']['macro_f1']}, flush=True)
    best = max(rows, key=lambda r: r['metrics']['macro_f1'])
    old_f1 = {r['class']: r['f1'] for r in reference['metrics']['per_class']}
    new_f1 = {r['class']: r['f1'] for r in best['metrics']['per_class']}
    result = {'status': 'complete', 'development_recipes': len(rows), 'best_id': best['id'], 'best_macro_f1': best['metrics']['macro_f1'],
        'eligible_for_group_order_confirmation': best['metrics']['macro_f1'] >= .6778266717224057 and all(new_f1[c] >= old_f1[c] for c in ['Analysis', 'Backdoor']),
        'plan_sha256': sha256(PLAN), 'elapsed_seconds': time.perf_counter() - started, 'official_test_opened_in_this_campaign': False}
    write_json(RESEARCH / 'classwise_focus_development.json', result)
    return result


if __name__ == '__main__':
    import_module('flowscope.classwise_focus').run()

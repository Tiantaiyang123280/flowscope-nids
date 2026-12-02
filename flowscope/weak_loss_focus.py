"""Fixed warm-start ablation: cross entropy versus CE plus weak-class Soft-F1."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from scipy.special import logsumexp, softmax

from .confusion_focus import SOURCES, WEAK
from .data import CLASSES, load_development
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .modeling import features, load_bundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN = RESEARCH / 'weak_loss_focus_plan.json'


def loss_and_gradient(raw, y, weights, target_ids, strength):
    """Return actual scalar loss, N-scaled gradient and a positive diagonal proxy."""
    n, k = raw.shape
    p = softmax(raw, axis=1)
    onehot = np.eye(k)[y]
    ce = np.mean(weights * (logsumexp(raw, axis=1) - raw[np.arange(n), y]))
    grad = weights[:, None] * (p - onehot)
    hessian = 2 * weights[:, None] * p * (1 - p)
    if strength:
        denominator = p.sum(axis=0) + onehot.sum(axis=0)
        tp = (p * onehot).sum(axis=0)
        soft_f1 = 2 * tp[target_ids] / denominator[target_ids]
        ce += strength * (1 - soft_f1.mean())
        derivative = np.zeros_like(p)
        derivative[:, target_ids] = -2 / len(target_ids) * (
            onehot[:, target_ids] / denominator[target_ids] - tp[target_ids] / denominator[target_ids]**2)
        expected_derivative = (derivative * p).sum(axis=1, keepdims=True)
        grad += strength * n * p * (derivative - expected_derivative)
        # Soft-F1 has global, non-diagonal curvature. This is a conservative,
        # explicitly approximate positive proxy, rather than its exact Hessian.
        hessian += strength * n * p * (1 - p) * (np.abs(derivative) + (np.abs(derivative) * p).sum(axis=1, keepdims=True))
    return float(ce), grad, np.maximum(hessian, 1e-6)


@dataclass
class WeakLossBundle:
    booster: object
    preprocessor: object
    raw_features: list
    selected: object = None
    engineered: bool = True
    classes: list = field(default_factory=lambda: CLASSES.copy())
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, frame):
        built = features(frame, self.raw_features, self.engineered)
        if self.selected:
            built = built[self.selected]
        x = self.preprocessor.transform(built).astype(np.float32)
        return softmax(self.booster.predict(x, raw_score=True), axis=1)


def run():
    started = time.perf_counter()
    sources = {t: read_json(ARTIFACTS / 'runs' / i / 'run.json') for t, i in SOURCES.items()}
    plan = {'study': 'unsw-weak-loss-focus-v1', 'source_run_ids': SOURCES,
        'source_model_sha256': {t: sha256(resolve_record_path(r['model_path'])) for t, r in sources.items()},
        'tracks': list(SOURCES), 'weak_classes': WEAK, 'soft_f1_strengths': [0., 1.],
        'additional_boosting_rounds': 100, 'learning_rate_multiplier': .5, 'threads': 4, 'seed': 42,
        'training_objective': 'mean(weighted cross entropy) + strength*(1-mean Soft-F1 over four weak classes)',
        'curvature': 'Positive diagonal curvature proxy; exact N-scaled first derivative numerically verified',
        'fitting_scope': 'Current-track training rows only; original preprocessor and warm-start model from same track',
        'control': 'Same warm start, additional rounds and curvature convention, Soft-F1 strength0',
        'development_recipes': 6, 'new_boosting_hyperparameter_search_trials': 0,
        'stopping': 'Fixed100 new rounds, no validation early stopping or new architecture search',
        'promotion': 'Random Macro-F1>=.6795111418637143, order gain>=.005, group gain>=-.002; both Analysis/Backdoor F1 >=control in every track',
        'official_test_opened_in_this_campaign': False, 'first_official_test_previously_opened': True,
        'campaign_seconds_limit': 7200, 'process_tree_rss_gib_limit': 20,
        'source_sha256': sha256(Path(__file__)), 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        if any(old.get(k) != v for k, v in plan.items() if k != 'declared_at'):
            raise ValueError('Weak loss ablation plan changed')
    else:
        write_json(PLAN, plan)
    rows = []
    target_ids = [CLASSES.index(c) for c in WEAK]
    for track, source in sources.items():
        train, val, schema = load_development(track)
        y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        base = load_bundle(source['model_path'])
        if sha256(resolve_record_path(source['model_path'])) != plan['source_model_sha256'][track]:
            raise ValueError('Warm-start source changed')
        x = base.transform(train)
        counts = np.bincount(y, minlength=10)
        w = (len(y) / (10 * counts)) ** source.get('weight_power', 0)
        weights = w[y] / w[y].mean()
        params = dict(base.estimator.booster_.params)
        for key in ['num_iterations', 'n_estimators', 'num_boost_round', 'early_stopping_round', 'early_stopping_rounds', 'objective', 'metric']:
            params.pop(key, None)
        params.update(num_class=10, metric='None', verbosity=-1, num_threads=4,
            learning_rate=base.estimator.learning_rate * .5, seed=42)
        initial_trees = base.estimator.booster_.num_trees()
        for strength in plan['soft_f1_strengths']:
            run_id = f'weak_loss_focus-v1-{track}-soft{strength}-42'
            destination = ARTIFACTS / 'runs' / run_id / 'run.json'
            previous = read_json(destination)
            if previous and previous.get('status') == 'complete':
                if previous['plan_sha256'] != sha256(PLAN):
                    raise ValueError('Cached loss ablation plan changed')
                for p, checksum in [(previous['model_path'], previous['model_sha256']), (previous['prediction_path'], previous['prediction_sha256'])]:
                    if sha256(resolve_record_path(p)) != checksum:
                        raise ValueError('Cached loss ablation artifact changed')
                rows.append(previous); continue
            write_json(RESEARCH / 'weak_loss_focus_progress.json', {'status': 'training_weak_class_loss', 'track': track,
                'soft_f1_strength': strength, 'completed': len(rows), 'total': 6, 'pid': psutil.Process().pid,
                'elapsed_seconds': time.perf_counter() - started})
            fit_start = time.perf_counter()
            def objective(raw, dataset):
                _, gradient, curvature = loss_and_gradient(raw, y, weights, target_ids, strength)
                return gradient, curvature
            training = lgb.Dataset(x, label=y, free_raw_data=False)
            booster = lgb.train({**params, 'objective': objective}, training, num_boost_round=100,
                init_model=base.estimator.booster_)
            assert booster.num_trees() == initial_trees + 100 * 10
            seconds = time.perf_counter() - fit_start
            model = WeakLossBundle(booster, base.preprocessor, schema['features'], selected=base.selected,
                engineered=base.engineered, metadata={'evaluation': track, 'plan_sha256': sha256(PLAN)})
            p = model.predict_proba(val)
            model_path = ARTIFACTS / 'models' / (run_id + '.joblib')
            joblib.dump(model, model_path, compress=3)
            restored = joblib.load(model_path)
            np.testing.assert_array_equal(restored.predict_proba(val.iloc[:131]), p[:131])
            np.testing.assert_array_equal(restored.predict_proba(val.iloc[:131].iloc[::-1]), p[:131][::-1])
            prediction = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth,
                'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
            for c, name in enumerate(CLASSES):prediction['p_' + name] = p[:, c]
            prediction_path = ARTIFACTS / 'predictions' / (run_id + '.parquet')
            prediction.to_parquet(prediction_path, index=False)
            memory = psutil.Process().memory_info()
            r = {'id': run_id, 'model': 'weak_soft_f1_booster', 'study': plan['study'], 'status': 'complete', 'evaluation': track,
                'seed': 42, 'soft_f1_strength': strength, 'metrics': evaluate(truth, p, CLASSES),
                'train_seconds': seconds, 'source_run_ids': [source['id']], 'initial_tree_count': initial_trees,
                'new_tree_count': booster.num_trees() - initial_trees, 'peak_rss_mb': getattr(memory, 'peak_wset', memory.rss) / 1024**2,
                'model_path': str(model_path), 'model_sha256': sha256(model_path), 'model_bytes': model_path.stat().st_size,
                'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path), 'plan_sha256': sha256(PLAN),
                'raw_feature_count': 42, 'feature_count': source['feature_count'], 'engineered': base.engineered,
                'train_rows': len(train), 'evaluation_rows': len(val), 'official_test_opened_in_this_campaign': False,
                'sota_status': 'not_verified', 'started_at': datetime.now(timezone.utc).isoformat(),
                'finished_at': datetime.now(timezone.utc).isoformat(), 'reproduction': 'python scripts/research_tree_guard.py unsw-loss'}
            write_json(destination, r); rows.append(r)
            print({'id': run_id, 'macro_f1': r['metrics']['macro_f1']}, flush=True)
    tracks = {t: {r['soft_f1_strength']: r for r in rows if r['evaluation'] == t} for t in SOURCES}
    gains = {t: r[1.]['metrics']['macro_f1'] - r[0.]['metrics']['macro_f1'] for t, r in tracks.items()}
    weak_gains = {t: {c: next(v['f1'] for v in r[1.]['metrics']['per_class'] if v['class'] == c)
        - next(v['f1'] for v in r[0.]['metrics']['per_class'] if v['class'] == c) for c in WEAK[:2]} for t, r in tracks.items()}
    eligible = (tracks['validation'][1.]['metrics']['macro_f1'] >= .6795111418637143 and gains['order_validation'] >= .005
        and gains['group_validation'] >= -.002 and min(g for t in weak_gains.values() for g in t.values()) >= 0)
    result = {'status': 'complete', 'development_recipes': len(rows), 'gains_over_continued_ce_controls': gains,
        'rare_class_gains_over_controls': weak_gains, 'eligible_for_seed_confirmation': eligible,
        'best_random_macro_f1': max(r['metrics']['macro_f1'] for r in rows if r['evaluation'] == 'validation'),
        'plan_sha256': sha256(PLAN), 'elapsed_seconds': time.perf_counter() - started, 'official_test_opened_in_this_campaign': False}
    write_json(RESEARCH / 'weak_loss_focus_development.json', result)
    write_json(RESEARCH / 'weak_loss_focus_progress.json', {'status': 'complete', **result})
    return result


if __name__ == '__main__':
    import_module('flowscope.weak_loss_focus').run()

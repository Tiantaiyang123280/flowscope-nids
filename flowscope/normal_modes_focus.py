"""Train-only latent normal modes for rare-benign weighting and subclass learning."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from .confusion_focus import SOURCES
from .data import CLASSES, load_development
from .io import read_json, write_json, sha256
from .metrics import evaluate
from .modeling import features, make_preprocessor, make_estimator, load_bundle, ModelBundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN = RESEARCH / 'normal_modes_v2_focus_plan.json'
STUDY = ARTIFACTS / 'benchmarks/unsw-normal-modes-v2-focus'
COMPONENTS = 8


def mode_weights(y, modes, components=COMPONENTS):
    y = np.asarray(y, dtype=int)
    modes = np.asarray(modes, dtype=int)
    assert len(y) == len(modes) and np.array_equal(np.unique(y), np.arange(10))
    normal = y == 0
    assert np.all(modes[~normal] == -1)
    counts = np.bincount(y, minlength=10)
    weights = (len(y) / (10 * counts)) ** .5
    weights = weights[y] / weights[y].mean()
    mass = weights[normal].sum()
    sizes = np.bincount(modes[normal], minlength=components)
    assert len(sizes) == components and np.all(sizes > 0)
    weights[normal] *= (normal.sum() / (components * sizes[modes[normal]])) ** .5
    weights[normal] *= mass / weights[normal].sum()
    np.testing.assert_allclose(weights[normal].sum(), mass, atol=1e-8, rtol=1e-12)
    return weights


def subclass_targets(y, modes, components=COMPONENTS):
    y = np.asarray(y, dtype=int)
    result = y + components - 1
    result[y == 0] = np.asarray(modes)[y == 0]
    return result


def collapse_normal(probabilities, components=COMPONENTS):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != components + 9:
        raise ValueError('Unexpected normal-subclass probability shape')
    return np.column_stack([p[:, :components].sum(axis=1), p[:, components:]])


@dataclass
class NormalModesBundle:
    estimator: object
    preprocessor: object
    raw_features: list
    variant: str
    selected: list | None = None
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = True
    native_categorical: bool = False
    metadata: dict = field(default_factory=dict)

    def build_frame(self, frame):
        return ModelBundle.build_frame(self, frame)

    def predict_proba(self, frame):
        p = np.asarray(self.estimator.predict_proba(ModelBundle.transform(self, frame)), dtype=float)
        return collapse_normal(p) if self.variant == 'subclass' else p


def normal_modes(train, schema, role):
    folder = STUDY / role
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'normal_modes.npz'
    saved_model = folder / 'clustering.joblib'
    receipt = read_json(folder / 'clustering.json')
    y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    if receipt:
        assert receipt['plan_sha256'] == sha256(PLAN)
        assert receipt['assignments_sha256'] == sha256(path) and receipt['model_sha256'] == sha256(saved_model)
        saved = np.load(path)
        np.testing.assert_array_equal(saved['source_id'], train.id)
        np.testing.assert_array_equal(saved['truth'], y)
        return saved['modes'], receipt
    write_json(RESEARCH / 'normal_modes_v2_focus_progress.json', {'status': 'clustering_normal_training_rows', 'outer': role})
    normal = y == 0
    start = time.perf_counter()
    built = features(train.loc[normal], schema['features'], False)
    preprocessor = make_preprocessor(built, neural=True)
    x = np.asarray(preprocessor.fit_transform(built), dtype=np.float32)
    estimator = MiniBatchKMeans(n_clusters=COMPONENTS, batch_size=2048, n_init=5, max_iter=100,
                               reassignment_ratio=.01, random_state=42)
    with threadpool_limits(limits=4):
        assigned = estimator.fit_predict(x)
    modes = np.full(len(y), -1, dtype=int)
    modes[normal] = assigned
    assert len(np.unique(assigned)) == COMPONENTS
    seconds = time.perf_counter() - start
    joblib.dump({'preprocessor': preprocessor, 'estimator': estimator, 'raw_features': schema['features']}, saved_model, compress=3)
    np.savez_compressed(path, source_id=train.id.to_numpy(), truth=y, modes=modes)
    receipt = {'plan_sha256': sha256(PLAN), 'normal_training_rows': int(normal.sum()),
               'component_sizes': np.bincount(assigned, minlength=COMPONENTS).tolist(),
               'assignments_sha256': sha256(path), 'model_sha256': sha256(saved_model), 'cluster_seconds': seconds}
    write_json(folder / 'clustering.json', receipt)
    return modes, receipt


def fit(role, variant):
    identity = f'normal_modes_v2_focus-v1-{role}-{variant}-42'
    destination = ARTIFACTS / 'runs' / identity / 'run.json'
    old = read_json(destination)
    if old and old.get('status') == 'complete':
        assert old['plan_sha256'] == sha256(PLAN)
        for p, digest in [(old['model_path'], old['model_sha256']), (old['prediction_path'], old['prediction_sha256'])]:
            assert sha256(resolve_record_path(p)) == digest
        return old
    train, val, schema = load_development(role)
    y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    modes, receipt = normal_modes(train, schema, role)
    reference = read_json(ARTIFACTS / 'runs' / SOURCES[role] / 'run.json')
    assert sha256(resolve_record_path(reference['model_path'])) == reference['model_sha256']
    base = load_bundle(reference['model_path'])
    weights = mode_weights(y, modes)
    target = subclass_targets(y, modes) if variant == 'subclass' else y
    write_json(RESEARCH / 'normal_modes_v2_focus_progress.json', {'status': 'normal_mode_classifier_training', 'outer': role, 'variant': variant})
    estimator = make_estimator('lightgbm', 42, {**reference.get('params', {}), 'n_estimators': reference['best_iteration'], 'n_jobs': 4})
    stamp = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    estimator.fit(base.transform(train), target, sample_weight=weights)
    seconds = time.perf_counter() - start
    np.testing.assert_array_equal(estimator.classes_, np.arange(COMPONENTS + 9 if variant == 'subclass' else 10))
    bundle = NormalModesBundle(estimator, base.preprocessor, schema['features'], variant, selected=base.selected,
                               metadata={'evaluation': role, 'plan_sha256': sha256(PLAN), 'training_normal_components': COMPONENTS})
    model_path = ARTIFACTS / 'models' / (identity + '.joblib')
    joblib.dump(bundle, model_path, compress=3)
    start = time.perf_counter()
    p = bundle.predict_proba(val)
    inference = time.perf_counter() - start
    assert p.shape == (len(val), 10) and np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-7, rtol=0)
    np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:131].iloc[::-1]), p[:131][::-1], atol=2e-7, rtol=0)
    pred = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth, 'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
    for c, name in enumerate(CLASSES):
        pred['p_' + name] = p[:, c]
    prediction_path = ARTIFACTS / 'predictions' / (identity + '.parquet')
    pred.to_parquet(prediction_path, index=False)
    r = {'id': identity, 'model': 'normal_modes_lightgbm', 'study': 'unsw-normal-modes-v2-focus',
         'status': 'complete', 'evaluation': role, 'variant': variant, 'seed': 42, 'metrics': evaluate(truth, p, CLASSES),
         'normal_components': COMPONENTS, 'normal_component_sizes': receipt['component_sizes'],
         'clustering_receipt': str(STUDY / role / 'clustering.json'), 'clustering_receipt_sha256': sha256(STUDY / role / 'clustering.json'),
         'source_run_ids': [reference['id']], 'train_rows': len(train), 'evaluation_rows': len(val),
         'raw_feature_count': 42, 'feature_count': 55, 'engineered': True,
         'params': {**reference.get('params', {}), 'n_estimators': reference['best_iteration'], 'n_jobs': 4},
         'train_seconds': seconds, 'shared_clustering_seconds': receipt['cluster_seconds'],
         'training_cost_scope': 'Classifier fit; shared normal clustering cost recorded separately; same-track training-only preprocessor reused.',
         'inference_seconds': inference, 'model_path': str(model_path), 'model_sha256': sha256(model_path),
         'model_bytes': model_path.stat().st_size, 'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path),
         'plan_sha256': sha256(PLAN), 'started_at': stamp, 'finished_at': datetime.now(timezone.utc).isoformat(),
         'official_test_opened_in_this_campaign': False, 'sota_status': 'not_verified',
         'reproduction': 'python scripts/research_tree_guard.py unsw-normal-modes'}
    write_json(destination, r)
    print({'id': identity, 'macro_f1': r['metrics']['macro_f1'], 'false_positive_rate': r['metrics']['false_positive_rate']}, flush=True)
    return r


def passes(row, threshold):
    ref = read_json(ARTIFACTS / 'runs' / SOURCES[row['evaluation']] / 'run.json')
    a = {v['class']: v['f1'] for v in row['metrics']['per_class']}
    b = {v['class']: v['f1'] for v in ref['metrics']['per_class']}
    return row['metrics']['macro_f1'] >= threshold and all(a[c] >= b[c] - .005 for c in ['Analysis', 'Backdoor'])


def run():
    plan = {'study': 'unsw-normal-modes-v2-focus',
            'recovery_receipt_sha256': sha256(RESEARCH / 'normal_modes_focus_failure.json'),
            'recovery_scope': 'Identical scientific choices to the aborted v1. Feature-building wrapper fixed before any v1 validation predictions or score. Old source/plan/unscored fits retained; new cache and result IDs.',
            'hypothesis': 'Normal traffic has multiple modes; underrepresented training-normal modes may explain the large Normal/Fuzzers order-track confusion. Learn8 latent components from fitting Normal rows only.',
            'cluster_inputs': 'Raw42: training-Normal-only median, signed log1p, numeric standardization, one-hot categoricals with unknown ignore. No IDs/labels/time indices enter clustering.',
            'clustering': {'n_clusters': 8, 'batch_size': 2048, 'n_init': 5, 'max_iter': 100, 'reassignment_ratio': .01, 'random_state': 42},
            'variants': ['weighted', 'subclass'],
            'normal_weights': 'Inverse-square-root training mode frequency, renormalized to preserve the original total Normal weight. Attack weights and total per-class masses unchanged.',
            'subclass': 'Replace Normal with8 latent targets, leave9 attacks intact; sum8 probabilities back to Normal. Use exactly the same sample weights as the weighted10-class control.',
            'classifier': 'Same-track source LightGBM parameters and best_iteration, seed42,4threads; no validation early stopping or architecture tuning.',
            'controls': SOURCES, 'screening_recipes': 2, 'maximum_development_recipes': 4, 'maximum_clustering_fits': 3,
            'selection': 'Screen2 variants on order; pick highest passing Macro-F1 once, then same variant random and group. Stop on first failed track.',
            'order_gate': '>=.5698788218057896 and Analysis/Backdoor F1>=same-track control-.005',
            'random_gate': '>=.6738266717224057 and both rare F1>=same-track control-.005',
            'group_gate': '>=.6491016071673437 and both rare F1>=same-track control-.005',
            'next_step': 'A separate three-seed development confirmation is required before a newly declared official-test cohort.',
            'boosting_hyperparameter_trials_added': 0, 'official_test_opened_in_this_campaign': False,
            'source_sha256': sha256(Path(__file__)), 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at'), 'Normal-modes plan changed'
    else:
        write_json(PLAN, plan)
    rows = [fit('order_validation', v) for v in plan['variants']]
    eligible = [r for r in rows if passes(r, .5698788218057896)]
    result = {'status': 'complete', 'order_screening_passed': bool(eligible), 'eligible_for_seed_confirmation': False,
              'best_order_macro_f1': max(r['metrics']['macro_f1'] for r in rows),
              'plan_sha256': sha256(PLAN), 'official_test_opened_in_this_campaign': False}
    if eligible:
        chosen = max(eligible, key=lambda r: r['metrics']['macro_f1'])['variant']
        result['selected_variant'] = chosen
        for role, threshold in [('validation', .6738266717224057), ('group_validation', .6491016071673437)]:
            row = fit(role, chosen)
            rows.append(row)
            result[role + '_macro_f1'] = row['metrics']['macro_f1']
            if not passes(row, threshold):
                break
            if role == 'group_validation':
                result['eligible_for_seed_confirmation'] = True
    result['total_development_recipes'] = len(rows)
    write_json(RESEARCH / 'normal_modes_v2_focus_development.json', result)
    write_json(RESEARCH / 'normal_modes_v2_focus_progress.json', result)
    return result


if __name__ == '__main__':
    import_module('flowscope.normal_modes_focus').run()

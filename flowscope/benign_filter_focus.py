"""Fixed published benign-anchored feature filters with train-only statistics."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from .confusion_focus import SOURCES
from .data import CLASSES, CATEGORICAL, load_development
from .io import read_json, write_json, sha256
from .metrics import evaluate
from .modeling import features, make_estimator
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN = RESEARCH / 'benign_filter_focus_plan.json'
STUDY = ARTIFACTS / 'benchmarks/unsw-benign-filter-focus-v1'
VARIANTS = [('full', 0), ('rank', 20), ('rank', 40), ('bars', 20), ('bars', 40)]


def select_features(scores, variance, correlation, budget, decorrelate):
    eligible = np.flatnonzero(np.asarray(variance) >= 1e-4)
    ranked = eligible[np.argsort(-np.asarray(scores)[eligible], kind='stable')]
    if not decorrelate:
        return ranked[:budget]
    selected = []
    for j in ranked:
        if not selected or np.max(np.abs(correlation[j, selected])) < .85:
            selected.append(int(j))
        if len(selected) == budget:
            break
    if len(selected) < budget:
        selected.extend(int(j) for j in ranked if j not in selected)
    return np.asarray(selected[:budget], dtype=int)


def fitted_statistics(x, y):
    means = np.asarray([x[y == c].mean(axis=0, dtype=np.float64) for c in range(10)])
    scores = np.abs(means[1:] - means[0]).sum(axis=0)
    variance = x.var(axis=0, dtype=np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        correlation = np.nan_to_num(np.corrcoef(x, rowvar=False), nan=0.)
    np.fill_diagonal(correlation, 1.)
    return scores, variance, correlation


@dataclass
class BenignFilterBundle:
    estimator: object
    preprocessor: object
    raw_features: list
    selected_indices: object
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = False
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, frame):
        x = np.asarray(self.preprocessor.transform(features(frame, self.raw_features)), dtype=np.float32)
        return np.asarray(self.estimator.predict_proba(x[:, self.selected_indices]), dtype=float)


def bank(role):
    train, val, schema = load_development(role)
    y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    folder = STUDY / role
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / 'preprocessing.joblib'
    statistics_path = folder / 'statistics.npz'
    receipt = read_json(folder / 'preprocessing.json')
    built = features(train, schema['features'])
    if receipt:
        assert receipt['plan_sha256'] == sha256(PLAN)
        assert receipt['model_sha256'] == sha256(model_path) and receipt['statistics_sha256'] == sha256(statistics_path)
        prep = joblib.load(model_path)
        saved = np.load(statistics_path)
        np.testing.assert_array_equal(saved['source_id'], train.id)
        np.testing.assert_array_equal(saved['truth'], y)
        scores, variance, correlation = saved['scores'], saved['variance'], saved['correlation']
        x = np.asarray(prep.transform(built), dtype=np.float32)
    else:
        write_json(RESEARCH / 'benign_filter_focus_progress.json', {'status': 'training_feature_statistics', 'outer': role})
        num = [c for c in built if c not in CATEGORICAL]
        cat = [c for c in built if c in CATEGORICAL]
        prep = ColumnTransformer([
            ('num', Pipeline([('impute', SimpleImputer(strategy='mean', keep_empty_features=True)), ('scale', MinMaxScaler())]), num),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32), cat)])
        x = np.asarray(prep.fit_transform(built), dtype=np.float32)
        scores, variance, correlation = fitted_statistics(x, y)
        joblib.dump(prep, model_path, compress=3)
        np.savez_compressed(statistics_path, source_id=train.id.to_numpy(), truth=y,
                            scores=scores, variance=variance, correlation=correlation)
        write_json(folder / 'preprocessing.json', {'plan_sha256': sha256(PLAN), 'model_sha256': sha256(model_path),
                   'statistics_sha256': sha256(statistics_path), 'fitted_rows': len(train), 'encoded_columns': x.shape[1]})
    return train, val, schema, y, truth, prep, x, scores, variance, correlation


def fit(role, method, budget):
    identity = f'benign_filter_focus-v1-{role}-{method}{budget}-42'
    destination = ARTIFACTS / 'runs' / identity / 'run.json'
    old = read_json(destination)
    if old and old.get('status') == 'complete':
        assert old['plan_sha256'] == sha256(PLAN)
        for p, digest in [(old['model_path'], old['model_sha256']), (old['prediction_path'], old['prediction_sha256'])]:
            assert sha256(resolve_record_path(p)) == digest
        return old
    train, val, schema, y, truth, prep, x, scores, variance, correlation = bank(role)
    selected = np.arange(x.shape[1]) if method == 'full' else select_features(scores, variance, correlation, budget, method == 'bars')
    assert len(selected) > 0 and len(np.unique(selected)) == len(selected)
    ref = read_json(ARTIFACTS / 'runs' / SOURCES[role] / 'run.json')
    params = {**ref.get('params', {}), 'n_estimators': ref['best_iteration'], 'n_jobs': 4}
    estimator = make_estimator('lightgbm', 42, params)
    counts = np.bincount(y, minlength=10)
    weights = (len(y) / (10 * counts)) ** .5
    weights = weights[y] / weights[y].mean()
    stamp = datetime.now(timezone.utc).isoformat()
    write_json(RESEARCH / 'benign_filter_focus_progress.json', {'status': 'benign_filtered_classifier_training', 'outer': role, 'method': method, 'budget': budget})
    start = time.perf_counter()
    estimator.fit(x[:, selected], y, sample_weight=weights)
    seconds = time.perf_counter() - start
    bundle = BenignFilterBundle(estimator, prep, schema['features'], selected,
                               metadata={'evaluation': role, 'plan_sha256': sha256(PLAN), 'method': method, 'budget': budget})
    model_path = ARTIFACTS / 'models' / (identity + '.joblib')
    joblib.dump(bundle, model_path, compress=3)
    start = time.perf_counter()
    p = bundle.predict_proba(val)
    inference = time.perf_counter() - start
    np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:131].iloc[::-1]), p[:131][::-1], atol=2e-7, rtol=0)
    prediction_path = ARTIFACTS / 'predictions' / (identity + '.parquet')
    pred = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth, 'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
    for i, c in enumerate(CLASSES):
        pred['p_' + c] = p[:, i]
    pred.to_parquet(prediction_path, index=False)
    names = prep.get_feature_names_out()
    r = {'id': identity, 'model': 'benign_anchored_filter_lightgbm', 'study': 'unsw-benign-filter-focus-v1', 'status': 'complete',
         'evaluation': role, 'seed': 42, 'method': method, 'budget': budget, 'metrics': evaluate(truth, p, CLASSES),
         'params': params, 'raw_feature_count': 42, 'feature_count': len(selected), 'encoded_feature_count': len(names),
         'feature_count_scope': 'Selected encoded columns; input contract remains42 raw fields.', 'selected_features': names[selected].tolist(),
         'importance': sorted([{'feature': str(n), 'importance': float(v)} for n, v in zip(names[selected], estimator.feature_importances_)], key=lambda v: -v['importance']),
         'engineered': False, 'train_rows': len(train), 'evaluation_rows': len(val), 'source_run_ids': [ref['id']],
         'train_seconds': seconds, 'inference_seconds': inference, 'model_path': str(model_path), 'model_sha256': sha256(model_path),
         'model_bytes': model_path.stat().st_size, 'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path),
         'plan_sha256': sha256(PLAN), 'started_at': stamp, 'finished_at': datetime.now(timezone.utc).isoformat(),
         'official_test_opened_in_this_campaign': False, 'sota_status': 'not_verified',
         'reproduction': 'python scripts/research_tree_guard.py unsw-benign-filter'}
    write_json(destination, r)
    print({'id': identity, 'macro_f1': r['metrics']['macro_f1'], 'false_positive_rate': r['metrics']['false_positive_rate']}, flush=True)
    return r


def passes(row, threshold):
    ref = read_json(ARTIFACTS / 'runs' / SOURCES[row['evaluation']] / 'run.json')
    a = {v['class']: v['f1'] for v in row['metrics']['per_class']}
    b = {v['class']: v['f1'] for v in ref['metrics']['per_class']}
    return row['metrics']['macro_f1'] >= threshold and all(a[c] >= b[c] - .005 for c in ['Analysis', 'Backdoor'])


def run():
    paper = RESEARCH / 'sources/literature-20261102/2607.13203v2.pdf'
    plan = {'study': 'unsw-benign-filter-focus-v1', 'paper_url': 'https://arxiv.org/abs/2607.13203v2', 'paper_sha256': sha256(paper),
            'scope': 'Adapt the published benign-anchored scoring and order-preserving decorrelation to the fixed local LightGBM; not a reproduction of the paper classifier or its entire tuning protocol.',
            'preprocessing': 'Training-only numeric mean imputation+MinMax, unknown-ignore categorical onehot. Exclude IDs and both target columns.',
            'score': 'Sum over9 attack classes of absolute encoded-feature class mean minus Normal mean; train statistics only.',
            'variance_threshold': .0001, 'correlation_threshold': .85, 'correlation_threshold_source': 'Published UNSW selected value fixed externally, no new search.',
            'variants': VARIANTS, 'budgets': [20, 40], 'full_control': 'All encoded features with identical preprocessing and class weights.',
            'classifier': 'Same-track source fixed LightGBM parameters and best_iteration,4threads,seed42,inverse-square-root class weights.',
            'maximum_development_recipes': 7, 'screening_recipes': 5,
            'selection': 'Order first. Select highest passing filtered variant and freeze its method/budget, then random and grouped; stop on failed track.',
            'order_gate': '>=.5698788218057896 and both rare F1>=same-track original control-.005; filtered method only.',
            'random_gate': '>=.6738266717224057 and both rare F1>=same-track original control-.005',
            'group_gate': '>=.6491016071673437 and both rare F1>=same-track original control-.005',
            'next_step': 'Separate3seed confirmation before any new official-test cohort.', 'boosting_hyperparameter_trials_added': 0,
            'official_test_opened_in_this_campaign': False, 'source_sha256': sha256(Path(__file__)), 'declared_at': datetime.now(timezone.utc).isoformat()}
    # JSON normalizes the tuple variant declarations into lists.
    plan['variants'] = [list(v) for v in VARIANTS]
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at'), 'Benign-filter plan changed'
    else:
        write_json(PLAN, plan)
    rows = [fit('order_validation', method, budget) for method, budget in VARIANTS]
    eligible = [r for r in rows if r['method'] != 'full' and passes(r, .5698788218057896)]
    result = {'status': 'complete', 'order_screening_passed': bool(eligible), 'eligible_for_seed_confirmation': False,
              'best_order_macro_f1': max(r['metrics']['macro_f1'] for r in rows),
              'plan_sha256': sha256(PLAN), 'official_test_opened_in_this_campaign': False}
    if eligible:
        chosen = max(eligible, key=lambda r: r['metrics']['macro_f1'])
        result['selected_method'] = chosen['method']
        result['selected_budget'] = chosen['budget']
        for role, threshold in [('validation', .6738266717224057), ('group_validation', .6491016071673437)]:
            row = fit(role, chosen['method'], chosen['budget'])
            rows.append(row)
            result[role + '_macro_f1'] = row['metrics']['macro_f1']
            if not passes(row, threshold):
                break
            if role == 'group_validation':
                result['eligible_for_seed_confirmation'] = True
    result['total_development_recipes'] = len(rows)
    write_json(RESEARCH / 'benign_filter_focus_development.json', result)
    write_json(RESEARCH / 'benign_filter_focus_progress.json', result)
    return result


if __name__ == '__main__':
    import_module('flowscope.benign_filter_focus').run()

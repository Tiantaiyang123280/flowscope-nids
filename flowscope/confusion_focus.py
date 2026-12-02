"""Training-only diagnosis and balanced-bootstrap experts for weak UNSW classes.

This is a new development campaign after the first disclosed official test.
No official-test file is opened. Existing boosting search budgets are unchanged.
"""
import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import psutil
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .data import CATEGORICAL, CLASSES, load_development
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .modeling import features, load_bundle
from .paths import ARTIFACTS, DATA, RESEARCH, ROOT, resolve_record_path

NAME = 'unsw-confusion-focus-v1'
GROUP = ['Normal', 'Analysis', 'Backdoor', 'DoS', 'Exploits', 'Fuzzers']
WEAK = ['Analysis', 'Backdoor', 'DoS', 'Fuzzers']
SOURCES = {
    'validation': 'lightgbm-fe-42-e779497',
    'group_validation': 'lightgbm-fe-42-4c80998',
    'order_validation': 'lightgbm-fe-42-bfff7a5',
}
PLAN = RESEARCH / 'confusion_focus_plan.json'
STUDY = ARTIFACTS / 'benchmarks' / NAME


def now():
    return datetime.now(timezone.utc).isoformat()


def targets_for_counts(counts, balance):
    counts = np.asarray(counts, dtype=np.int64)
    if np.any(counts < 1) or not 0 <= balance <= 1:
        raise ValueError('Each expert class needs training examples and a valid balance power')
    return np.maximum(1, np.rint(counts.min() ** balance * counts ** (1 - balance))).astype(int)


def bootstrap_indices(y, targets, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y == c), int(n), replace=True)
                           for c, n in enumerate(targets)])


def fit_tree(x, y, targets, leaf, seed):
    indices = bootstrap_indices(y, targets, seed)
    estimator = DecisionTreeClassifier(max_features=.7, min_samples_leaf=leaf, random_state=seed)
    estimator.fit(x[indices], y[indices])
    return estimator


@dataclass
class BootstrapExpert:
    preprocessor: object
    trees: list
    raw_features: list
    group: list
    training_prior: np.ndarray
    sampled_prior: np.ndarray
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, frame):
        x = self.preprocessor.transform(features(frame, self.raw_features, True)).astype(np.float32)
        # Reduce trees in a fixed order: results do not depend on the query batch.
        out = np.zeros((len(frame), len(self.group)), dtype=np.float64)
        for tree in self.trees:
            out[:, tree.classes_.astype(int)] += tree.predict_proba(x)
        return out / len(self.trees)


def combine(base, conditional, group, train_prior, sampled_prior, prior_power, mix):
    q = np.asarray(conditional, dtype=float) * (train_prior / sampled_prior) ** prior_power
    q /= q.sum(axis=1, keepdims=True)
    output = np.array(base, dtype=float, copy=True)
    mass = output[:, group].sum(axis=1, keepdims=True)
    output[:, group] = (1 - mix) * output[:, group] + mix * mass * q
    return output


@dataclass
class ConfusionFocusBundle:
    base_path: str
    base_sha256: str
    expert_path: str
    expert_sha256: str
    group: list
    prior_power: float
    mix: float
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = True
    metadata: dict = field(default_factory=dict)

    def _load(self):
        if not hasattr(self, '_base'):
            for path, checksum in [(self.base_path, self.base_sha256),
                                   (self.expert_path, self.expert_sha256)]:
                if sha256(resolve_record_path(path)) != checksum:
                    raise ValueError('A confusion-expert dependency changed')
            self._base = load_bundle(self.base_path)
            self._expert = load_bundle(self.expert_path)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ['_base', '_expert']}

    def predict_proba(self, frame):
        self._load()
        return combine(self._base.predict_proba(frame), self._expert.predict_proba(frame),
                       self.group, self._expert.training_prior, self._expert.sampled_prior,
                       self.prior_power, self.mix)


def canonical(frame, raw):
    out = features(frame, raw, False)
    for column in out:
        if column not in CATEGORICAL:
            out[column] = out[column].astype(np.float64)
    return out


def audit():
    """Inspect train/validation ambiguity; no test labels or test rows are loaded."""
    reports = {}
    for track, source_id in SOURCES.items():
        train, val, schema = load_development(track)
        a, b = canonical(train, schema['features']), canonical(val, schema['features'])
        all_features = pd.concat([a, b], ignore_index=True)
        all_hashes = pd.util.hash_pandas_object(all_features, index=False).to_numpy()
        distinct = all_features.assign(_signature=all_hashes).drop_duplicates()
        if distinct['_signature'].duplicated().any():
            raise ValueError('Feature hash collision; audit requires exact feature groups')
        ah, bh = all_hashes[:len(a)], all_hashes[len(a):]
        counts = pd.crosstab(ah, train.attack_cat.to_numpy()).reindex(columns=CLASSES, fill_value=0)
        conflicting = (counts > 0).sum(axis=1) > 1
        mapped = counts.reindex(bh).fillna(0).to_numpy()
        seen = mapped.sum(axis=1) > 0
        seen_conflict = (mapped > 0).sum(axis=1) > 1
        pred = pd.read_parquet(ARTIFACTS / 'predictions' / (source_id + '.parquet'))
        truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        np.testing.assert_array_equal(pred.source_id, val.id)
        np.testing.assert_array_equal(pred.truth, truth)
        classes = []
        for name in WEAK:
            c = CLASSES.index(name)
            mask = truth == c
            train_mask = train.attack_cat.to_numpy() == name
            classes.append({'class': name, 'validation_support': int(mask.sum()),
                'baseline_recall': float((pred.prediction.to_numpy()[mask] == c).mean()),
                'train_rows_in_label_conflict_groups_fraction': float(np.isin(ah[train_mask], counts.index[conflicting]).mean()),
                'validation_exact_training_match_fraction': float(seen[mask].mean()),
                'validation_match_to_conflicting_training_group_fraction': float(seen_conflict[mask].mean()),
                'common_wrong_predictions': {CLASSES[int(k)]: int(v) for k, v in
                    pred.loc[mask & (pred.prediction.to_numpy() != c), 'prediction'].value_counts().head(4).items()}})
        reports[track] = {'source_run_id': source_id, 'train_rows': len(train), 'validation_rows': len(val),
            'training_distinct_feature_groups': len(counts), 'training_label_conflict_groups': int(conflicting.sum()),
            'validation_training_group_overlap_rows': int(seen.sum()), 'weak_classes': classes}
    result = {'status': 'complete', 'created_at': now(), 'task': 'UNSW-NB15 official ten-class / training-only diagnosis',
        'signature': 'All42 raw model inputs after numeric/missing-value normalization; IDs and labels excluded; hash collisions checked',
        'tracks': reports, 'official_test_opened_for_this_audit': False}
    write_json(RESEARCH / 'confusion_focus_diagnosis.json', result)
    return result


def plan():
    sources = {track: read_json(ARTIFACTS / 'runs' / run_id / 'run.json') for track, run_id in SOURCES.items()}
    configs = [{'balance': balance, 'leaf': leaf} for balance in [.5, 1.] for leaf in [2, 10]]
    value = {'study': NAME, 'group_classes': GROUP, 'weak_classes': WEAK, 'source_run_ids': SOURCES,
        'scientific_source_sha256': sha256(Path(__file__)),
        'processed_training_sha256': sha256(DATA / 'processed/unsw-nb15/official_train.parquet'),
        'split_sha256': {t: sha256(DATA / 'processed/unsw-nb15' / f) for t, f in
            [('validation', 'development_split.npz'), ('group_validation', 'group_development_split.npz'),
             ('order_validation', 'order_development_split.npz')]},
        'source_model_sha256': {t: sha256(resolve_record_path(r['model_path'])) for t, r in sources.items()},
        'tracks': list(SOURCES), 'configs': configs, 'prior_powers': [0., .5, 1.], 'mixes': [.25, .5, 1.],
        'forest': {'n_estimators': 384, 'max_features': .7, 'seed': 42, 'threads': 4,
            'sampling': 'Per-tree independent within-class bootstrap; count_c=round(min_count^balance * count_c^(1-balance))',
            'preprocessing': 'Train-group-only median imputation and categorical one-hot;42 raw plus13 derived inputs'},
        'total_expert_fits': 12, 'total_development_recipes': 108,
        'fitting_scope': 'Each track training partition, subgroup labels only; no validation fitting or early stopping',
        'probability_semantics': 'Training-prior corrected conditional class scores, preserving total subgroup mass',
        'strongest_registered_random_development_reference': .6758266717224057,
        'promotion': {'random_gain_over_registered_best': .002, 'order_gain_over_track_control': .005,
            'group_minimum_gain_over_track_control': -.002, 'minimum_mean_weak_class_f1_gain_each_track': .01,
            'next_step': 'Separate three-seed development confirmation before a separately frozen second official test cohort'},
        'boosting_hyperparameter_trials_added': 0, 'official_test_opened_in_this_campaign': False,
        'first_official_test_previously_opened': True, 'worker_seconds_limit': 1800,
        'campaign_seconds_limit': 14400, 'process_tree_rss_gib_limit': 20,
        'source_reference': 'https://imbalanced-learn.org/stable/references/generated/imblearn.ensemble.BalancedRandomForestClassifier.html',
        'implementation': 'Project-specific partially balanced subgroup bootstrap using sklearn DecisionTreeClassifier; not the imblearn estimator',
        'declared_at': now()}
    if PLAN.exists():
        old = read_json(PLAN)
        if any(old.get(k) != v for k, v in value.items() if k != 'declared_at'):
            raise ValueError('Frozen development plan changed')
    else:
        write_json(PLAN, value)
    return read_json(PLAN)


def weak_mean(metrics):
    return float(np.mean([r['f1'] for r in metrics['per_class'] if r['class'] in WEAK]))


def worker(track, balance, leaf):
    frozen = read_json(PLAN)
    if track not in frozen['tracks'] or {'balance': balance, 'leaf': leaf} not in frozen['configs']:
        raise ValueError('Worker is outside the declared campaign')
    started = time.perf_counter()
    source = read_json(ARTIFACTS / 'runs' / SOURCES[track] / 'run.json')
    base_path = resolve_record_path(source['model_path'])
    if sha256(base_path) != frozen['source_model_sha256'][track]:
        raise ValueError('Source model changed')
    train, val, schema = load_development(track)
    group = [CLASSES.index(c) for c in GROUP]
    subset = train.loc[train.attack_cat.isin(GROUP)].copy()
    y = subset.attack_cat.map({c: i for i, c in enumerate(GROUP)}).to_numpy()
    counts = np.bincount(y, minlength=len(GROUP))
    targets = targets_for_counts(counts, balance)
    key = f'{track}-b{balance}-leaf{leaf}'
    folder = STUDY / key
    folder.mkdir(parents=True, exist_ok=True)
    model_file = folder / 'expert.joblib'
    state_file = folder / 'expert.json'
    state = read_json(state_file)
    if state and state.get('status') == 'complete':
        if sha256(model_file) != state['model_sha256'] or state['plan_sha256'] != sha256(PLAN):
            raise ValueError('Cached expert artifact changed')
        expert = joblib.load(model_file)
        fitting_seconds = state['train_seconds']
    else:
        built = features(subset, schema['features'], True)
        numerical = [c for c in built if c not in CATEGORICAL]
        preprocessing = ColumnTransformer([
            ('num', Pipeline([('median', SimpleImputer(strategy='median', keep_empty_features=True))]), numerical),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32), CATEGORICAL)])
        x = preprocessing.fit_transform(built).astype(np.float32)
        start = time.perf_counter()
        with threadpool_limits(limits=4):
            trees = Parallel(n_jobs=4, prefer='threads')(
                delayed(fit_tree)(x, y, targets, leaf, 42 + i * 104729) for i in range(384))
        fitting_seconds = time.perf_counter() - start
        expert = BootstrapExpert(preprocessing, trees, schema['features'], group, counts / counts.sum(),
            targets / targets.sum(), {'track': track, 'counts': counts.tolist(), 'sample_counts_per_tree': targets.tolist()})
        joblib.dump(expert, model_file, compress=3)
        memory = psutil.Process().memory_info()
        write_json(state_file, {'status': 'complete', 'plan_sha256': sha256(PLAN), 'train_seconds': fitting_seconds,
            'model_sha256': sha256(model_file), 'group_class_counts': counts, 'sample_counts_per_tree': targets,
            'peak_rss_mb': getattr(memory, 'peak_wset', memory.rss) / 1024**2, 'created_at': now()})
    base = load_bundle(base_path)
    p = base.predict_proba(val)
    cached = pd.read_parquet(resolve_record_path(source['prediction_path']))
    np.testing.assert_array_equal(cached.source_id, val.id)
    np.testing.assert_allclose(p, cached[['p_' + c for c in CLASSES]], atol=2e-7, rtol=0)
    truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    np.testing.assert_array_equal(cached.truth, truth)
    score_start = time.perf_counter()
    q = expert.predict_proba(val)
    score_seconds = time.perf_counter() - score_start
    check = val.iloc[:131]
    np.testing.assert_array_equal(expert.predict_proba(check), q[:131])
    permutation = np.arange(131)[::-1]
    np.testing.assert_array_equal(expert.predict_proba(check.iloc[permutation]), q[:131][permutation])
    ids = []
    for power in frozen['prior_powers']:
        for mix in frozen['mixes']:
            run_id = f'confusion_forest-v1-{key}-p{power}-m{mix}-42'
            destination = ARTIFACTS / 'runs' / run_id / 'run.json'
            old = read_json(destination)
            if old and old.get('status') == 'complete':
                for path, checksum in [(old['model_path'], old['model_sha256']),
                                       (old['prediction_path'], old['prediction_sha256'])]:
                    if sha256(resolve_record_path(path)) != checksum:
                        raise ValueError('Saved development evidence changed')
                ids.append(run_id)
                continue
            proba = combine(p, q, group, expert.training_prior, expert.sampled_prior, power, mix)
            metric = evaluate(truth, proba, CLASSES)
            model = ConfusionFocusBundle(str(base_path), sha256(base_path), str(model_file), sha256(model_file),
                group, power, mix, schema['features'], metadata={'study': NAME, 'plan_sha256': sha256(PLAN), 'evaluation': track})
            saved_model = ARTIFACTS / 'models' / (run_id + '.joblib')
            joblib.dump(model, saved_model, compress=3)
            loaded = joblib.load(saved_model)
            actual = loaded.predict_proba(check)
            np.testing.assert_allclose(actual, proba[:131], atol=1e-12, rtol=0)
            prediction = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth,
                'prediction': proba.argmax(axis=1), 'confidence': proba.max(axis=1)})
            for c, name in enumerate(CLASSES):
                prediction['p_' + name] = proba[:, c]
            saved_prediction = ARTIFACTS / 'predictions' / (run_id + '.parquet')
            prediction.to_parquet(saved_prediction, index=False)
            memory = psutil.Process().memory_info()
            record = {'id': run_id, 'model': 'confusion_balanced_forest', 'benchmark': 'UNSW-NB15',
                'status': 'complete', 'evaluation': track, 'seed': 42, 'started_at': now(), 'finished_at': now(),
                'study': NAME, 'balance_power': balance, 'min_samples_leaf': leaf, 'prior_power': power, 'mix': mix,
                'source_run_ids': [source['id']], 'group_classes': GROUP, 'raw_feature_count': 42,
                'feature_count': 55, 'engineered': True, 'train_rows': len(train), 'expert_train_rows': len(subset),
                'evaluation_rows': len(val), 'train_seconds': fitting_seconds, 'inference_seconds': score_seconds,
                'cost_scope': 'Shared expert training and scoring once per balance/leaf/track; nine prior/mix recipes reuse it; source model cost separate',
                'peak_rss_mb': getattr(memory, 'peak_wset', memory.rss) / 1024**2,
                'metrics': metric, 'weak_class_mean_f1': weak_mean(metric), 'plan_sha256': sha256(PLAN),
                'model_path': str(saved_model), 'model_sha256': sha256(saved_model), 'model_bytes': saved_model.stat().st_size,
                'expert_path': str(model_file), 'expert_sha256': sha256(model_file),
                'prediction_path': str(saved_prediction), 'prediction_sha256': sha256(saved_prediction),
                'probability_semantics': frozen['probability_semantics'], 'actual_save_load_max_difference': float(np.max(np.abs(actual - proba[:131]))),
                'query_batch_and_permutation_invariance': True, 'official_test_opened_in_this_campaign': False,
                'sota_status': 'not_verified', 'reproduction': 'python -m flowscope.confusion_focus run'}
            write_json(destination, record)
            ids.append(run_id)
            print({'id': run_id, 'macro_f1': metric['macro_f1'], 'weak_mean_f1': weak_mean(metric)}, flush=True)
    result = {'status': 'complete', 'track': track, 'balance': balance, 'leaf': leaf, 'runs': ids,
        'elapsed_seconds': time.perf_counter() - started, 'plan_sha256': sha256(PLAN)}
    write_json(folder / 'worker.json', result)
    return result


def summarize():
    frozen = read_json(PLAN)
    rows = [read_json(p) for p in (ARTIFACTS / 'runs').glob('confusion_forest-v1-*/run.json')]
    rows = [r for r in rows if r.get('status') == 'complete' and r.get('plan_sha256') == sha256(PLAN)]
    grouped = {}
    for r in rows:
        key = (r['balance_power'], r['min_samples_leaf'], r['prior_power'], r['mix'])
        grouped.setdefault(key, {})[r['evaluation']] = r
    ranking = []
    for key, tracks in grouped.items():
        if set(tracks) != set(SOURCES):
            continue
        gains, weak_gains = {}, {}
        for track, r in tracks.items():
            control = read_json(ARTIFACTS / 'runs' / SOURCES[track] / 'run.json')
            gains[track] = r['metrics']['macro_f1'] - control['metrics']['macro_f1']
            weak_gains[track] = weak_mean(r['metrics']) - weak_mean(control['metrics'])
        eligible = (tracks['validation']['metrics']['macro_f1'] >= frozen['strongest_registered_random_development_reference'] + .002
            and gains['order_validation'] >= .005 and gains['group_validation'] >= -.002
            and min(weak_gains.values()) >= .01)
        ranking.append({'config': dict(zip(['balance', 'leaf', 'prior_power', 'mix'], key)),
            'tracks': {t: {'id': r['id'], 'macro_f1': r['metrics']['macro_f1'], 'weak_mean_f1': weak_mean(r['metrics'])} for t, r in tracks.items()},
            'gains_over_track_controls': gains, 'weak_class_gains_over_track_controls': weak_gains,
            'eligible_for_three_seed_confirmation': eligible})
    ranking.sort(key=lambda r: (r['eligible_for_three_seed_confirmation'], r['gains_over_track_controls']['order_validation']), reverse=True)
    value = {'status': 'complete' if len(rows) == 108 else 'incomplete', 'completed_development_recipes': len(rows),
        'expert_fits': len(list(STUDY.glob('*/expert.json'))), 'ranking': ranking,
        'best_per_track': {t: max(({'id': r['id'], 'macro_f1': r['metrics']['macro_f1']} for r in rows if r['evaluation'] == t),
            key=lambda r: r['macro_f1'], default=None) for t in SOURCES},
        'eligible_candidates': sum(r['eligible_for_three_seed_confirmation'] for r in ranking),
        'plan_sha256': sha256(PLAN), 'finished_at': now(), 'official_test_opened_in_this_campaign': False}
    write_json(RESEARCH / 'confusion_focus_development.json', value)
    return value


def run():
    frozen = plan()
    if not (RESEARCH / 'confusion_focus_diagnosis.json').exists():
        audit()
    started = time.monotonic()
    completed = 0
    for track in SOURCES:
        for config in frozen['configs']:
            if time.monotonic() - started > frozen['campaign_seconds_limit']:
                raise TimeoutError('Declared campaign budget reached')
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
            command = [sys.executable, '-m', 'flowscope.confusion_focus', 'worker', '--track', track,
                '--balance', str(config['balance']), '--leaf', str(config['leaf'])]
            child = subprocess.Popen(command, cwd=ROOT, env=env, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            process = psutil.Process(child.pid)
            worker_start = time.monotonic()
            peak = 0.
            while child.poll() is None:
                try:
                    tree = [process] + process.children(recursive=True)
                except psutil.NoSuchProcess:
                    break
                rss = 0
                for item in tree:
                    try:
                        rss += item.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, rss / 1024**3)
                write_json(RESEARCH / 'confusion_focus_progress.json', {'status': 'fitting_and_validation',
                    'track': track, 'config': config, 'completed_expert_fits': completed, 'total_expert_fits': 12,
                    'worker_pid': child.pid, 'worker_seconds': time.monotonic() - worker_start,
                    'worker_tree_rss_gib': rss / 1024**3, 'worker_observed_peak_rss_gib': peak,
                    'elapsed_seconds': time.monotonic() - started, 'official_test_opened_in_this_campaign': False})
                if (rss > frozen['process_tree_rss_gib_limit'] * 1024**3 or
                    time.monotonic() - worker_start > frozen['worker_seconds_limit'] or
                    time.monotonic() - started > frozen['campaign_seconds_limit']):
                    for item in reversed(tree):
                        try:
                            item.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    child.wait()
                    raise TimeoutError('Declared resource limit reached; completed evidence retained')
                time.sleep(3)
            if child.returncode:
                raise RuntimeError(f'Expert worker failed: {track} {config}, code={child.returncode}')
            completed += 1
    result = summarize()
    write_json(RESEARCH / 'confusion_focus_progress.json', {'status': result['status'], 'completed_expert_fits': completed,
        'completed_development_recipes': result['completed_development_recipes'], 'eligible_candidates': result['eligible_candidates'],
        'elapsed_seconds': time.monotonic() - started, 'official_test_opened_in_this_campaign': False})
    return result


if __name__ == '__main__':
    # Instantiate persistent model classes under their importable module name.
    from importlib import import_module
    entry = import_module('flowscope.confusion_focus')
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['audit', 'plan', 'worker', 'run', 'summarize'])
    parser.add_argument('--track', choices=list(SOURCES))
    parser.add_argument('--balance', type=float)
    parser.add_argument('--leaf', type=int)
    args = parser.parse_args()
    if args.action == 'worker':
        entry.worker(args.track, args.balance, args.leaf)
    else:
        getattr(entry, args.action)()

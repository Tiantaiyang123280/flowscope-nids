"""Pair-specific balanced forests and log-odds coupling for weak UNSW attacks."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from itertools import combinations
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import psutil
from joblib import Parallel, delayed
from scipy.special import softmax
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from .confusion_focus import BootstrapExpert, SOURCES, fit_tree, targets_for_counts
from .data import CATEGORICAL, CLASSES, load_development
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .modeling import features, load_bundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

GROUP = ['Analysis', 'Backdoor', 'DoS', 'Exploits']
PLAN = RESEARCH / 'pairwise_focus_plan.json'
STUDY = ARTIFACTS / 'benchmarks/unsw-pairwise-focus-v1'


def couple(probabilities, pairs, counts, targets, power, k):
    logits = np.zeros((len(probabilities[0]), k))
    for p, (i, j), n, t in zip(probabilities, pairs, counts, targets):
        clipped = np.clip(p, 1e-5, 1 - 1e-5)
        odds = np.log(clipped[:, 0]) - np.log(clipped[:, 1])
        odds += power * np.log((n[0] / t[0]) / (n[1] / t[1]))
        logits[:, i] += odds
        logits[:, j] -= odds
    # Complete-graph least-squares projection of pair log-odds to class logits.
    return softmax(logits / k, axis=1)


def redistribute(base, q, group, mix):
    output = np.array(base, copy=True)
    mass = output[:, group].sum(axis=1, keepdims=True)
    output[:, group] = (1 - mix) * output[:, group] + mix * mass * q
    return output


@dataclass
class PairwiseFocusBundle:
    base_path: str
    base_sha256: str
    expert_paths: list
    expert_sha256: list
    pairs: list
    counts: list
    targets: list
    group: list
    prior_power: float
    mix: float
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = True
    metadata: dict = field(default_factory=dict)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ['_base', '_experts']}

    def predict_proba(self, frame):
        if not hasattr(self, '_base'):
            for path, checksum in zip([self.base_path] + self.expert_paths, [self.base_sha256] + self.expert_sha256):
                if sha256(resolve_record_path(path)) != checksum:
                    raise ValueError('Pairwise model dependency changed')
            self._base = load_bundle(self.base_path)
            self._experts = [joblib.load(resolve_record_path(p)) for p in self.expert_paths]
        q = couple([e.predict_proba(frame) for e in self._experts], self.pairs,
            self.counts, self.targets, self.prior_power, len(self.group))
        return redistribute(self._base.predict_proba(frame), q, self.group, self.mix)


def run():
    started = time.perf_counter()
    sources = {t: read_json(ARTIFACTS / 'runs' / run_id / 'run.json') for t, run_id in SOURCES.items()}
    pairs = list(combinations(range(4), 2))
    plan = {'study': 'unsw-pairwise-focus-v1', 'source_run_ids': SOURCES,
        'source_model_sha256': {t: sha256(resolve_record_path(r['model_path'])) for t, r in sources.items()},
        'group': GROUP, 'pairs': [list(p) for p in pairs], 'trees_per_pair': 256,
        'sampler_balance_power': .5, 'min_samples_leaf': 4, 'max_features': .7,
        'prior_powers': [0., .5], 'mixes': [.25, .5, 1.], 'expert_fits': 18, 'development_recipes': 18,
        'algorithm': 'Independent per-pair bootstrap forests; complete-graph least-squares log-odds coupling; preserve subgroup mass',
        'fitting_scope': 'Current-track training only; shared subgroup one-hot/median fit; no validation early stopping',
        'promotion': 'Random Macro-F1>=.6778266717224057, order gain>=.005, group gain>=-.002; Analysis and Backdoor F1 both no worse than control-.005 in every track',
        'official_test_opened_in_this_campaign': False, 'first_official_test_previously_opened': True,
        'source_sha256': sha256(Path(__file__)), 'declared_at': datetime.now(timezone.utc).isoformat()}
    # Store JSON-compatible tuples as lists before the immutable comparison.
    if PLAN.exists():
        old = read_json(PLAN)
        if any(old.get(k) != v for k, v in plan.items() if k != 'declared_at'):
            raise ValueError('Pairwise focus plan changed')
    else:
        write_json(PLAN, plan)
    results = []
    group = [CLASSES.index(c) for c in GROUP]
    for track, source in sources.items():
        train, val, schema = load_development(track)
        subset = train.loc[train.attack_cat.isin(GROUP)]
        built = features(subset, schema['features'], True)
        preprocessing = ColumnTransformer([
            ('num', SimpleImputer(strategy='median', keep_empty_features=True), [c for c in built if c not in CATEGORICAL]),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32), CATEGORICAL)])
        x = preprocessing.fit_transform(built).astype(np.float32)
        y = subset.attack_cat.map({c: i for i, c in enumerate(GROUP)}).to_numpy()
        paths, checksums, pair_counts, pair_targets, probabilities = [], [], [], [], []
        for pair_no, (i, j) in enumerate(pairs):
            folder = STUDY / track / f'pair-{i}-{j}'
            folder.mkdir(parents=True, exist_ok=True)
            model_path, state_path = folder / 'expert.joblib', folder / 'fit.json'
            selected = (y == i) | (y == j)
            binary_y = (y[selected] == j).astype(int)
            counts = np.bincount(binary_y, minlength=2)
            targets = targets_for_counts(counts, .5)
            state = read_json(state_path)
            if state and state.get('status') == 'complete':
                if state['plan_sha256'] != sha256(PLAN) or state['model_sha256'] != sha256(model_path):
                    raise ValueError('Cached pairwise expert changed')
                expert = joblib.load(model_path)
            else:
                write_json(RESEARCH / 'pairwise_focus_progress.json', {'status': 'fitting_pairwise_expert', 'track': track,
                    'pair': [GROUP[i], GROUP[j]], 'completed_pairs': pair_no, 'pairs_per_track': 6,
                    'pid': psutil.Process().pid, 'elapsed_seconds': time.perf_counter() - started})
                fit_start = time.perf_counter()
                with threadpool_limits(limits=4):
                    trees = Parallel(n_jobs=4, prefer='threads')(
                        delayed(fit_tree)(x[selected], binary_y, targets, 4, 42 + pair_no * 1009 + tree * 104729)
                        for tree in range(256))
                expert = BootstrapExpert(preprocessing, trees, schema['features'], [i, j], counts / counts.sum(), targets / targets.sum())
                joblib.dump(expert, model_path, compress=3)
                memory = psutil.Process().memory_info()
                write_json(state_path, {'status': 'complete', 'plan_sha256': sha256(PLAN), 'model_sha256': sha256(model_path),
                    'train_seconds': time.perf_counter() - fit_start, 'training_class_counts': counts,
                    'sampled_counts_per_tree': targets, 'peak_process_rss_mb': getattr(memory, 'peak_wset', memory.rss) / 1024**2})
            paths.append(str(model_path)); checksums.append(sha256(model_path))
            pair_counts.append(counts); pair_targets.append(targets)
            probabilities.append(expert.predict_proba(val))
        prediction = pd.read_parquet(resolve_record_path(source['prediction_path']))
        truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        np.testing.assert_array_equal(prediction.source_id, val.id)
        np.testing.assert_array_equal(prediction.truth, truth)
        base_p = prediction[['p_' + c for c in CLASSES]].to_numpy()
        for power in plan['prior_powers']:
            q = couple(probabilities, pairs, pair_counts, pair_targets, power, 4)
            for mix in plan['mixes']:
                run_id = f'pairwise_focus-v1-{track}-p{power}-m{mix}-42'
                destination = ARTIFACTS / 'runs' / run_id / 'run.json'
                old = read_json(destination)
                if old and old.get('status') == 'complete':
                    if old['plan_sha256'] != sha256(PLAN):
                        raise ValueError('Saved pairwise recipe plan changed')
                    for p, checksum in [(old['model_path'], old['model_sha256']), (old['prediction_path'], old['prediction_sha256'])]:
                        if sha256(resolve_record_path(p)) != checksum:
                            raise ValueError('Saved pairwise evidence changed')
                    results.append(old)
                    continue
                p = redistribute(base_p, q, group, mix)
                model = PairwiseFocusBundle(source['model_path'], plan['source_model_sha256'][track], paths,
                    checksums, pairs, pair_counts, pair_targets, group, power, mix, schema['features'],
                    metadata={'evaluation': track, 'plan_sha256': sha256(PLAN)})
                model_path = ARTIFACTS / 'models' / (run_id + '.joblib')
                joblib.dump(model, model_path, compress=3)
                actual = joblib.load(model_path).predict_proba(val.iloc[:131])
                np.testing.assert_allclose(actual, p[:131], atol=2e-7, rtol=0)
                output = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth, 'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
                for c, name in enumerate(CLASSES):
                    output['p_' + name] = p[:, c]
                pred_path = ARTIFACTS / 'predictions' / (run_id + '.parquet')
                output.to_parquet(pred_path, index=False)
                record = {'id': run_id, 'model': 'pairwise_balanced_expert', 'study': plan['study'], 'status': 'complete',
                    'evaluation': track, 'seed': 42, 'prior_power': power, 'mix': mix, 'metrics': evaluate(truth, p, CLASSES),
                    'plan_sha256': sha256(PLAN), 'model_path': str(model_path), 'model_sha256': sha256(model_path),
                    'model_bytes': model_path.stat().st_size, 'prediction_path': str(pred_path), 'prediction_sha256': sha256(pred_path),
                    'source_run_ids': [source['id']], 'raw_feature_count': 42, 'feature_count': 55, 'engineered': True,
                    'train_rows': len(train), 'evaluation_rows': len(val), 'official_test_opened_in_this_campaign': False,
                    'sota_status': 'not_verified', 'started_at': datetime.now(timezone.utc).isoformat(),
                    'finished_at': datetime.now(timezone.utc).isoformat(), 'reproduction': 'python -m flowscope.pairwise_focus'}
                write_json(destination, record); results.append(record)
                print({'id': run_id, 'macro_f1': record['metrics']['macro_f1']}, flush=True)
    grouped = {}
    for r in results:
        grouped.setdefault((r['prior_power'], r['mix']), {})[r['evaluation']] = r
    ranking = []
    for config, tracks in grouped.items():
        gains = {t: r['metrics']['macro_f1'] - sources[t]['metrics']['macro_f1'] for t, r in tracks.items()}
        rare_gains = {t: {c: next(x['f1'] for x in r['metrics']['per_class'] if x['class'] == c)
            - next(x['f1'] for x in sources[t]['metrics']['per_class'] if x['class'] == c) for c in GROUP[:2]} for t, r in tracks.items()}
        eligible = (tracks['validation']['metrics']['macro_f1'] >= .6778266717224057 and gains['order_validation'] >= .005
            and gains['group_validation'] >= -.002 and min(g for t in rare_gains.values() for g in t.values()) >= -.005)
        ranking.append({'prior_power': config[0], 'mix': config[1], 'gains': gains, 'rare_class_gains': rare_gains,
            'tracks': {t: {'id': r['id'], 'macro_f1': r['metrics']['macro_f1']} for t, r in tracks.items()},
            'eligible_for_seed_confirmation': eligible})
    result = {'status': 'complete', 'development_recipes': len(results), 'ranking': ranking,
        'eligible_candidates': sum(r['eligible_for_seed_confirmation'] for r in ranking), 'plan_sha256': sha256(PLAN),
        'elapsed_seconds': time.perf_counter() - started, 'official_test_opened_in_this_campaign': False}
    write_json(RESEARCH / 'pairwise_focus_development.json', result)
    write_json(RESEARCH / 'pairwise_focus_progress.json', {'status': 'complete', 'development_recipes': len(results), 'elapsed_seconds': result['elapsed_seconds']})
    return result


if __name__ == '__main__':
    import_module('flowscope.pairwise_focus').run()

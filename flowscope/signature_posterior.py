"""Training-only exact-feature posterior correction for ambiguous attack flows."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from .confusion_focus import SOURCES, WEAK, canonical
from .data import CLASSES, load_development
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .modeling import load_bundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN = RESEARCH / 'signature_posterior_plan.json'
STUDY = ARTIFACTS / 'benchmarks/unsw-signature-posterior-v1'


@dataclass
class SignatureIndex:
    raw_features: list
    keys: np.ndarray
    feature_rows: pd.DataFrame
    counts: np.ndarray
    prior: np.ndarray

    @classmethod
    def fit(cls, frame, raw):
        built = canonical(frame, raw)
        keys = pd.util.hash_pandas_object(built, index=False).to_numpy()
        distinct = built.assign(_key=keys).drop_duplicates()
        if distinct._key.duplicated().any():
            raise ValueError('Training feature hash collision')
        counts = pd.crosstab(keys, frame.attack_cat.to_numpy()).reindex(columns=CLASSES, fill_value=0)
        weak = [CLASSES.index(c) for c in WEAK]
        keep = (counts.sum(axis=1) >= 2) & (counts.iloc[:, weak].sum(axis=1) > 0)
        selected = counts.loc[keep]
        lookup = distinct.set_index('_key').reindex(selected.index)[raw]
        y = frame.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        prior = np.bincount(y, minlength=len(CLASSES)).astype(float) / len(frame)
        return cls(raw, selected.index.to_numpy(), lookup.reset_index(drop=True), selected.to_numpy(), prior)

    def query(self, frame, minimum_count, prior_power):
        built = canonical(frame, self.raw_features)
        keys = pd.util.hash_pandas_object(built, index=False).to_numpy()
        positions = pd.Index(self.keys).get_indexer(keys)
        hit = positions >= 0
        # Verify all42 actual values, so a query hash collision cannot acquire labels.
        if hit.any():
            query = built.iloc[np.flatnonzero(hit)].reset_index(drop=True)
            stored = self.feature_rows.iloc[positions[hit]].reset_index(drop=True)
            equal = ((query == stored) | (query.isna() & stored.isna())).all(axis=1).to_numpy()
            hit[np.flatnonzero(hit)[~equal]] = False
        posterior = np.zeros((len(frame), len(CLASSES)), dtype=float)
        if hit.any():
            selected = self.counts[positions[hit]]
            enough = selected.sum(axis=1) >= minimum_count
            indices = np.flatnonzero(hit)
            hit[indices[~enough]] = False
            q = selected[enough] + .5 * self.prior
            q *= self.prior ** (-prior_power)
            q /= q.sum(axis=1, keepdims=True)
            posterior[indices[enough]] = q
        return posterior, hit


@dataclass
class SignaturePosteriorBundle:
    base_path: str
    base_sha256: str
    index_path: str
    index_sha256: str
    minimum_count: int
    prior_power: float
    mix: float
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    engineered: bool = True
    metadata: dict = field(default_factory=dict)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ['_base', '_index']}

    def predict_proba(self, frame):
        if not hasattr(self, '_base'):
            for path, checksum in [(self.base_path, self.base_sha256), (self.index_path, self.index_sha256)]:
                if sha256(resolve_record_path(path)) != checksum:
                    raise ValueError('Signature correction dependency changed')
            self._base = load_bundle(self.base_path)
            self._index = joblib.load(resolve_record_path(self.index_path))
        p = self._base.predict_proba(frame)
        q, hit = self._index.query(frame, self.minimum_count, self.prior_power)
        p[hit] = (1 - self.mix) * p[hit] + self.mix * q[hit]
        return p


def run():
    started = time.perf_counter()
    sources = {t: read_json(ARTIFACTS / 'runs' / run_id / 'run.json') for t, run_id in SOURCES.items()}
    plan = {'study': 'unsw-signature-posterior-v1', 'source_run_ids': SOURCES,
        'source_model_sha256': {t: sha256(resolve_record_path(r['model_path'])) for t, r in sources.items()},
        'tracks': list(SOURCES), 'minimum_counts': [2, 5], 'prior_powers': [0., .5], 'mixes': [.5, 1.],
        'total_development_recipes': 24, 'dirichlet_smoothing_total_mass': .5,
        'lookup': 'All42 canonical raw inputs, exact equality verified after hash lookup; labels/IDs/order excluded',
        'index_scope': 'Only current-track training groups, count>=2 and at least one training label in weak classes',
        'unmatched_rows': 'Original base prediction exactly preserved', 'weak_classes': WEAK,
        'first_official_test_previously_opened': True, 'official_test_opened_in_this_campaign': False,
        'promotion': 'Random Macro-F1>=.6778266717224057, order gain>=.005, group unchanged expected by definition; independent seed confirmation next',
        'source_sha256': sha256(Path(__file__)), 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        if any(old.get(k) != v for k, v in plan.items() if k != 'declared_at'):
            raise ValueError('Signature posterior plan changed')
    else:
        write_json(PLAN, plan)
    rows = []
    for track, source in sources.items():
        train, val, schema = load_development(track)
        index = SignatureIndex.fit(train, schema['features'])
        path = STUDY / track / 'index.joblib'
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            joblib.dump(index, path, compress=3)
        else:
            restored = joblib.load(path)
            np.testing.assert_array_equal(index.keys, restored.keys)
            np.testing.assert_array_equal(index.counts, restored.counts)
            np.testing.assert_array_equal(index.prior, restored.prior)
            pd.testing.assert_frame_equal(index.feature_rows, restored.feature_rows)
        cached = pd.read_parquet(resolve_record_path(source['prediction_path']))
        truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        np.testing.assert_array_equal(cached.source_id, val.id)
        np.testing.assert_array_equal(cached.truth, truth)
        base_p = cached[['p_' + c for c in CLASSES]].to_numpy()
        for minimum in plan['minimum_counts']:
            for power in plan['prior_powers']:
                q, hit = index.query(val, minimum, power)
                if track == 'group_validation' and hit.any():
                    raise ValueError('Grouped holdout contains a matching training feature group')
                for mix in plan['mixes']:
                    run_id = f'signature_posterior-v1-{track}-n{minimum}-p{power}-m{mix}-42'
                    destination = ARTIFACTS / 'runs' / run_id / 'run.json'
                    old = read_json(destination)
                    if old and old.get('status') == 'complete':
                        if old['plan_sha256'] != sha256(PLAN):
                            raise ValueError('Cached signature run belongs to a different plan')
                        for f, checksum in [(old['model_path'], old['model_sha256']), (old['prediction_path'], old['prediction_sha256'])]:
                            if sha256(resolve_record_path(f)) != checksum:
                                raise ValueError('Cached signature evidence changed')
                        rows.append(old)
                        continue
                    p = base_p.copy()
                    p[hit] = (1 - mix) * p[hit] + mix * q[hit]
                    model = SignaturePosteriorBundle(source['model_path'], plan['source_model_sha256'][track], str(path), sha256(path),
                        minimum, power, mix, schema['features'], metadata={'evaluation': track, 'plan_sha256': sha256(PLAN)})
                    model_path = ARTIFACTS / 'models' / (run_id + '.joblib')
                    joblib.dump(model, model_path, compress=3)
                    actual = joblib.load(model_path).predict_proba(val.iloc[:257])
                    np.testing.assert_allclose(actual, p[:257], atol=2e-7, rtol=0)
                    np.testing.assert_array_equal(p[~hit], base_p[~hit])
                    predictions = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth,
                        'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
                    for c, name in enumerate(CLASSES):
                        predictions['p_' + name] = p[:, c]
                    prediction_path = ARTIFACTS / 'predictions' / (run_id + '.parquet')
                    predictions.to_parquet(prediction_path, index=False)
                    record = {'id': run_id, 'model': 'signature_posterior', 'study': plan['study'], 'status': 'complete',
                        'evaluation': track, 'seed': 42, 'minimum_count': minimum, 'prior_power': power, 'mix': mix,
                        'metrics': evaluate(truth, p, CLASSES), 'matched_validation_rows': int(hit.sum()), 'training_index_groups': len(index.keys),
                        'plan_sha256': sha256(PLAN), 'model_path': str(model_path), 'model_sha256': sha256(model_path),
                        'model_bytes': model_path.stat().st_size, 'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path),
                        'source_run_ids': [source['id']], 'raw_feature_count': 42, 'feature_count': 55, 'engineered': True,
                        'train_rows': len(train), 'evaluation_rows': len(val), 'unmatched_predictions_bitwise_unchanged': True,
                        'official_test_opened_in_this_campaign': False, 'sota_status': 'not_verified',
                        'started_at': datetime.now(timezone.utc).isoformat(), 'finished_at': datetime.now(timezone.utc).isoformat(),
                        'reproduction': 'python -m flowscope.signature_posterior'}
                    write_json(destination, record)
                    rows.append(record)
                    print({'id': run_id, 'macro_f1': record['metrics']['macro_f1'], 'matched': int(hit.sum())}, flush=True)
    grouped = {}
    for row in rows:
        grouped.setdefault((row['minimum_count'], row['prior_power'], row['mix']), {})[row['evaluation']] = row
    ranking = []
    for config, tracks in grouped.items():
        gains = {t: r['metrics']['macro_f1'] - sources[t]['metrics']['macro_f1'] for t, r in tracks.items()}
        ranking.append({'minimum_count': config[0], 'prior_power': config[1], 'mix': config[2],
            'tracks': {t: {'id': r['id'], 'macro_f1': r['metrics']['macro_f1'], 'matched_rows': r['matched_validation_rows']} for t, r in tracks.items()},
            'gains': gains, 'eligible_for_three_seed_confirmation': tracks['validation']['metrics']['macro_f1'] >= .6778266717224057
                and gains['order_validation'] >= .005 and abs(gains['group_validation']) < 1e-12})
    ranking.sort(key=lambda r: r['tracks']['validation']['macro_f1'], reverse=True)
    result = {'status': 'complete', 'development_recipes': len(rows), 'ranking': ranking,
        'eligible_candidates': sum(r['eligible_for_three_seed_confirmation'] for r in ranking), 'plan_sha256': sha256(PLAN),
        'elapsed_seconds': time.perf_counter() - started, 'official_test_opened_in_this_campaign': False}
    write_json(RESEARCH / 'signature_posterior_development.json', result)
    return result


if __name__ == '__main__':
    import_module('flowscope.signature_posterior').run()

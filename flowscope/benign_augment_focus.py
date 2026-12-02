"""Counterfactual benign-only network-condition augmentation, with class mass fixed."""
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from .confusion_focus import SOURCES
from .data import CLASSES, load_development
from .domain_random_focus import augment
from .io import read_json, write_json, sha256
from .metrics import evaluate
from .modeling import features, make_preprocessor, make_estimator, ModelBundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN = RESEARCH / 'benign_augment_focus_plan.json'
STUDY = ARTIFACTS / 'benchmarks/unsw-benign-augment-focus-v1'


def fixed_class_mass_weights(original_y, augmented_normal_rows):
    counts = np.bincount(original_y, minlength=10)
    value = (len(original_y) / (10 * counts)) ** .5
    base = value[original_y] / value[original_y].mean()
    if not augmented_normal_rows:
        return base
    assert augmented_normal_rows == np.count_nonzero(original_y == 0)
    output = np.r_[base, np.full(augmented_normal_rows, base[original_y == 0][0])]
    output[:len(original_y)][original_y == 0] *= .5
    output[len(original_y):] *= .5
    return output


def fit(role, variant):
    identity = f'benign_augment_focus-v1-{role}-{variant}-42'
    destination = ARTIFACTS / 'runs' / identity / 'run.json'
    old = read_json(destination)
    if old and old.get('status') == 'complete':
        assert old['plan_sha256'] == sha256(PLAN)
        for p, digest in [(old['model_path'], old['model_sha256']), (old['prediction_path'], old['prediction_sha256'])]:
            assert sha256(resolve_record_path(p)) == digest
        return old
    train, val, schema = load_development(role)
    original_y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    ref = read_json(ARTIFACTS / 'runs' / SOURCES[role] / 'run.json')
    normal = train.loc[train.attack_cat == 'Normal']
    folder = STUDY / role / variant
    folder.mkdir(parents=True, exist_ok=True)
    augmentation_rows = 0
    start_stamp = datetime.now(timezone.utc).isoformat()
    write_json(RESEARCH / 'benign_augment_focus_progress.json', {'status': 'benign_augmentation_training', 'outer': role, 'variant': variant})
    if variant == 'control':
        mixed = train
    else:
        artificial, scales = augment(normal, variant == 'ttl_latency', 42)
        assert artificial.attack_cat.eq('Normal').all()
        mixed = pd.concat([train, artificial], ignore_index=True)
        augmentation_rows = len(artificial)
        np.savez_compressed(folder / 'transform.npz', source_id=normal.id.to_numpy(), scale=scales,
                            sttl=artificial.sttl.to_numpy(), dttl=artificial.dttl.to_numpy())
    y = mixed.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    weight = fixed_class_mass_weights(original_y, augmentation_rows)
    base_weights = fixed_class_mass_weights(original_y, 0)
    for c in range(10):
        np.testing.assert_allclose(weight[y == c].sum(), base_weights[original_y == c].sum(), atol=1e-8, rtol=1e-12)
    built = features(mixed, schema['features'], True).drop(columns='ct_state_ttl')
    selected = list(built)
    prep = make_preprocessor(built)
    x = prep.fit_transform(built).astype(np.float32)
    estimator = make_estimator('lightgbm', 42, {**ref.get('params', {}), 'n_estimators': ref['best_iteration'], 'n_jobs': 4})
    started = time.perf_counter()
    estimator.fit(x, y, sample_weight=weight)
    seconds = time.perf_counter() - started
    model = ModelBundle(estimator, prep, schema['features'], engineered=True, selected=selected,
                        metadata={'evaluation': role, 'plan_sha256': sha256(PLAN), 'variant': variant})
    model_path = ARTIFACTS / 'models' / (identity + '.joblib')
    joblib.dump(model, model_path, compress=3)
    started = time.perf_counter()
    p = model.predict_proba(val)
    inference = time.perf_counter() - started
    np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:131].iloc[::-1]), p[:131][::-1], atol=2e-7, rtol=0)
    pred = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth, 'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
    for i, c in enumerate(CLASSES):
        pred['p_' + c] = p[:, i]
    prediction_path = ARTIFACTS / 'predictions' / (identity + '.parquet')
    pred.to_parquet(prediction_path, index=False)
    record = {'id': identity, 'model': 'benign_augmented_lightgbm', 'study': 'unsw-benign-augment-focus-v1', 'status': 'complete',
              'evaluation': role, 'variant': variant, 'seed': 42, 'metrics': evaluate(truth, p, CLASSES),
              'raw_feature_count': 42, 'feature_count': len(selected), 'engineered': True, 'selected_features': selected,
              'train_rows': len(train), 'augmented_normal_rows': augmentation_rows, 'fitted_rows': len(mixed), 'evaluation_rows': len(val),
              'original_class_weight_mass_preserved': True, 'source_run_ids': [ref['id']], 'train_seconds': seconds, 'inference_seconds': inference,
              'model_path': str(model_path), 'model_sha256': sha256(model_path), 'model_bytes': model_path.stat().st_size,
              'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path), 'plan_sha256': sha256(PLAN),
              'started_at': start_stamp, 'finished_at': datetime.now(timezone.utc).isoformat(), 'official_test_opened_in_this_campaign': False,
              'sota_status': 'not_verified', 'reproduction': 'python scripts/research_tree_guard.py unsw-benign-augment'}
    if augmentation_rows:
        record.update(transform_path=str(folder / 'transform.npz'), transform_sha256=sha256(folder / 'transform.npz'))
    write_json(destination, record)
    print({'id': identity, 'macro_f1': record['metrics']['macro_f1'], 'false_positive_rate': record['metrics']['false_positive_rate']}, flush=True)
    return record


def passes(row, threshold):
    ref = read_json(ARTIFACTS / 'runs' / SOURCES[row['evaluation']] / 'run.json')
    a = {v['class']: v['f1'] for v in row['metrics']['per_class']}
    b = {v['class']: v['f1'] for v in ref['metrics']['per_class']}
    return row['metrics']['macro_f1'] >= threshold and all(a[c] >= b[c] - .005 for c in ['Analysis', 'Backdoor']) and row['metrics']['false_positive_rate'] <= ref['metrics']['false_positive_rate']


def run():
    plan = {'study': 'unsw-benign-augment-focus-v1', 'variants': ['control', 'ttl_only', 'ttl_latency'],
            'hypothesis': 'Restrict previously studied network-condition randomization to Normal training flows; do not alter attack training distributions.',
            'augmentation': 'One additional copy per Normal fitting row; original and copied Normal weights each half, other class weights unchanged. Preserve every original class total weight mass.',
            'transformation': 'Existing fixed host initialTTL randomization preserving estimated hops; optional coherent log-uniform flow-time scale1/128..128. Raw payload and packet sizes unchanged.',
            'features': 'Original55 engineered columns minusct_state_ttl for all3variants; no outer validation fitted or augmented.',
            'classifier': 'Same-track fixed LightGBM parameters/tree count, seed42,4threads; no new parameter search.',
            'screening_recipes': 3, 'maximum_development_recipes': 5,
            'selection': 'Highest passing augmented order variant frozen before random then group; stop at first failed gate.',
            'order_gate': '>=.5698788218057896; Analysis/Backdoor F1>=control-.005; FPR<=same-track original control.',
            'random_gate': '>=.6738266717224057; same rare/FPR requirements', 'group_gate': '>=.6491016071673437; same rare/FPR requirements',
            'next_step': 'Separate3seed development confirmation before any new official-test cohort.', 'official_test_opened_in_this_campaign': False,
            'boosting_hyperparameter_trials_added': 0, 'source_sha256': sha256(Path(__file__)),
            'augmentation_source_sha256': sha256(Path(__file__).parent / 'domain_random_focus.py'), 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at'), 'Benign augmentation plan changed'
    else:
        write_json(PLAN, plan)
    rows = [fit('order_validation', v) for v in plan['variants']]
    eligible = [r for r in rows if r['variant'] != 'control' and passes(r, .5698788218057896)]
    result = {'status': 'complete', 'order_screening_passed': bool(eligible), 'eligible_for_seed_confirmation': False,
              'best_order_macro_f1': max(r['metrics']['macro_f1'] for r in rows), 'plan_sha256': sha256(PLAN), 'official_test_opened_in_this_campaign': False}
    if eligible:
        chosen = max(eligible, key=lambda r: r['metrics']['macro_f1'])
        result['selected_variant'] = chosen['variant']
        for role, threshold in [('validation', .6738266717224057), ('group_validation', .6491016071673437)]:
            row = fit(role, chosen['variant'])
            rows.append(row)
            result[role + '_macro_f1'] = row['metrics']['macro_f1']
            if not passes(row, threshold):
                break
            if role == 'group_validation':
                result['eligible_for_seed_confirmation'] = True
    result['total_development_recipes'] = len(rows)
    write_json(RESEARCH / 'benign_augment_focus_development.json', result)
    write_json(RESEARCH / 'benign_augment_focus_progress.json', result)
    return result


if __name__ == '__main__':
    import_module('flowscope.benign_augment_focus').run()

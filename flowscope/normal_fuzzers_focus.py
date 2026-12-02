"""Pair specialists target the largest observed Normal-to-Fuzzers failure mode."""
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from .confusion_focus import SOURCES
from .data import CLASSES, load_development
from .io import read_json, write_json, sha256
from .metrics import evaluate
from .modeling import features, make_preprocessor, make_estimator, ModelBundle
from .pairwise_focus import PairwiseFocusBundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path

PLAN = RESEARCH / 'normal_fuzzers_focus_plan.json'
STUDY = ARTIFACTS / 'benchmarks/unsw-normal-fuzzers-focus-v1'
DROP = {'sttl', 'dttl', 'stcpb', 'dtcpb', 'swin', 'dwin', 'tcprtt', 'synack', 'ackdat',
        'fe_ttl_gap', 'fe_synack_fraction', 'fe_window_asymmetry'}


def expert(role, family, mask):
    train, _, schema = load_development(role)
    train = train.loc[train.attack_cat.isin(['Normal', 'Fuzzers'])].copy()
    folder = STUDY / role / (family + '-' + mask)
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / 'model.joblib'
    receipt_path = folder / 'fit.json'
    old = read_json(receipt_path)
    if old:
        assert old['plan_sha256'] == sha256(PLAN) and old['model_sha256'] == sha256(model_path)
        return old
    built = features(train, schema['features'], True)
    selected = list(built) if mask == 'full' else [c for c in built if c not in DROP and not c.startswith('ct_') and c != 'fe_context_locality']
    y = train.attack_cat.eq('Fuzzers').astype(int).to_numpy()
    counts = np.bincount(y, minlength=2)
    weights = (len(y) / (2 * counts)) ** .5
    weights = weights[y] / weights[y].mean()
    write_json(RESEARCH / 'normal_fuzzers_focus_progress.json', {'status': 'pair_expert_training', 'outer': role, 'family': family, 'mask': mask})
    prep = make_preprocessor(built[selected])
    x = np.asarray(prep.fit_transform(built[selected]), dtype=np.float32)
    estimator = make_estimator(family, 42, {'n_estimators': 300, 'max_features': .8, 'min_samples_leaf': 10, 'n_jobs': 4})
    start = time.perf_counter()
    estimator.fit(x, y, sample_weight=weights)
    seconds = time.perf_counter() - start
    bundle = ModelBundle(estimator, prep, schema['features'], classes=['Normal', 'Fuzzers'], selected=selected, engineered=True)
    joblib.dump(bundle, model_path, compress=3)
    np.savez_compressed(folder / 'training_rows.npz', source_id=train.id.to_numpy(), truth=y)
    record = {'plan_sha256': sha256(PLAN), 'model_path': str(model_path), 'model_sha256': sha256(model_path),
              'train_rows': len(train), 'class_counts': counts.tolist(), 'selected_features': selected,
              'training_rows_sha256': sha256(folder / 'training_rows.npz'), 'train_seconds': seconds}
    write_json(receipt_path, record)
    return record


def fit(role, family, mask, mix):
    identity = f'normal_fuzzers_focus-v1-{role}-{family}-{mask}-m{mix}-42'
    destination = ARTIFACTS / 'runs' / identity / 'run.json'
    old = read_json(destination)
    if old and old.get('status') == 'complete':
        assert old['plan_sha256'] == sha256(PLAN)
        for p, digest in [(old['model_path'], old['model_sha256']), (old['prediction_path'], old['prediction_sha256'])]:
            assert sha256(resolve_record_path(p)) == digest
        return old
    fitted = expert(role, family, mask)
    train, val, schema = load_development(role)
    truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    ref = read_json(ARTIFACTS / 'runs' / SOURCES[role] / 'run.json')
    assert sha256(resolve_record_path(ref['model_path'])) == ref['model_sha256']
    bundle = PairwiseFocusBundle(ref['model_path'], ref['model_sha256'], [fitted['model_path']], [fitted['model_sha256']],
                                [[0, 1]], [fitted['class_counts']], [fitted['class_counts']], [0, 5], 0., mix, schema['features'],
                                metadata={'evaluation': role, 'plan_sha256': sha256(PLAN), 'pair': ['Normal', 'Fuzzers']})
    path = ARTIFACTS / 'models' / (identity + '.joblib')
    joblib.dump(bundle, path, compress=3)
    start = time.perf_counter()
    p = joblib.load(path).predict_proba(val)
    inference = time.perf_counter() - start
    np.testing.assert_allclose(joblib.load(path).predict_proba(val.iloc[:131].iloc[::-1]), p[:131][::-1], atol=2e-7, rtol=0)
    saved = pd.read_parquet(resolve_record_path(ref['prediction_path']))
    np.testing.assert_array_equal(saved.source_id, val.id)
    untouched = [c for c in range(10) if c not in [0, 5]]
    np.testing.assert_allclose(p[:, untouched], saved[['p_' + CLASSES[c] for c in untouched]], atol=2e-7, rtol=0)
    np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-7, rtol=0)
    pred = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth, 'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
    for i, c in enumerate(CLASSES):
        pred['p_' + c] = p[:, i]
    prediction_path = ARTIFACTS / 'predictions' / (identity + '.parquet')
    pred.to_parquet(prediction_path, index=False)
    record = {'id': identity, 'model': 'normal_fuzzers_pair_specialist', 'study': 'unsw-normal-fuzzers-focus-v1', 'status': 'complete',
              'evaluation': role, 'seed': 42, 'family': family, 'mask': mask, 'mix': mix, 'metrics': evaluate(truth, p, CLASSES),
              'train_rows': len(train), 'expert_training_rows': fitted['train_rows'], 'expert_selected_feature_count': len(fitted['selected_features']),
              'evaluation_rows': len(val), 'raw_feature_count': 42, 'feature_count': 55, 'engineered': True,
              'train_seconds': fitted['train_seconds'], 'training_cost_scope': 'Shared pair expert fit, reused by two mixture records; parent multiclass source trained separately.',
              'inference_seconds': inference, 'source_run_ids': [ref['id']], 'model_path': str(path), 'model_sha256': sha256(path), 'model_bytes': path.stat().st_size,
              'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path), 'plan_sha256': sha256(PLAN),
              'finished_at': datetime.now(timezone.utc).isoformat(), 'official_test_opened_in_this_campaign': False, 'sota_status': 'not_verified',
              'reproduction': 'python scripts/research_tree_guard.py unsw-normal-fuzzers'}
    write_json(destination, record)
    print({'id': identity, 'macro_f1': record['metrics']['macro_f1'], 'false_positive_rate': record['metrics']['false_positive_rate']}, flush=True)
    return record


def passes(row, threshold):
    ref = read_json(ARTIFACTS / 'runs' / SOURCES[row['evaluation']] / 'run.json')
    a = {v['class']: v['f1'] for v in row['metrics']['per_class']}
    b = {v['class']: v['f1'] for v in ref['metrics']['per_class']}
    return row['metrics']['macro_f1'] >= threshold and all(a[c] >= b[c] - .005 for c in ['Analysis', 'Backdoor']) and row['metrics']['false_positive_rate'] <= ref['metrics']['false_positive_rate']


def run():
    plan = {'study': 'unsw-normal-fuzzers-focus-v1', 'diagnosis_sha256': sha256(RESEARCH / 'order_shift_diagnosis.json'),
            'motivation': 'Order-track source wrongly labels5211of11200Normal flows asFuzzers; target this pair with conditional experts.',
            'families': ['random_forest', 'extra_trees'], 'masks': ['full', 'intrinsic'], 'mixes': [.5, 1.],
            'intrinsic_mask': 'DropTTL,initialTCPsequence,windows,handshake timing,allct_context counters and their derived features; keep42raw input contract.',
            'fixed_forest': {'n_estimators': 300, 'max_features': .8, 'min_samples_leaf': 10, 'n_jobs': 4, 'random_state': 42},
            'weights': 'Train-pair inverse-square-root class weights; no resampling or new prior tuning.',
            'coupling': 'Existing two-node pair log-odds operator, prior_power0; redistribute only Normal/Fuzzers total mass, preserving other class scores.',
            'maximum_development_recipes': 10, 'maximum_new_forest_fits': 6, 'screening_recipes': 8,
            'selection': 'Eight order recipes from4expert fits. Freeze highest passing family/mask/mix before random then group; stop on failure.',
            'order_gate': '>=.5698788218057896; rare F1>=same-track control-.005; FPR no higher than control.',
            'random_gate': '>=.6738266717224057; same rare/FPR conditions', 'group_gate': '>=.6491016071673437; same rare/FPR conditions',
            'next_step': 'Separate3seed confirmation before any new frozen official cohort.', 'boosting_hyperparameter_trials_added': 0,
            'official_test_opened_in_this_campaign': False, 'source_sha256': sha256(Path(__file__)),
            'coupling_source_sha256': sha256(Path(__file__).parent / 'pairwise_focus.py'), 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at'), 'Normal/Fuzzers plan changed'
    else:
        write_json(PLAN, plan)
    rows = [fit('order_validation', family, mask, mix) for family in plan['families'] for mask in plan['masks'] for mix in plan['mixes']]
    eligible = [r for r in rows if passes(r, .5698788218057896)]
    result = {'status': 'complete', 'order_screening_passed': bool(eligible), 'eligible_for_seed_confirmation': False,
              'best_order_macro_f1': max(r['metrics']['macro_f1'] for r in rows), 'plan_sha256': sha256(PLAN), 'official_test_opened_in_this_campaign': False}
    if eligible:
        chosen = max(eligible, key=lambda r: r['metrics']['macro_f1'])
        result['selection'] = {k: chosen[k] for k in ['family', 'mask', 'mix']}
        for role, threshold in [('validation', .6738266717224057), ('group_validation', .6491016071673437)]:
            row = fit(role, chosen['family'], chosen['mask'], chosen['mix'])
            rows.append(row)
            result[role + '_macro_f1'] = row['metrics']['macro_f1']
            if not passes(row, threshold):
                break
            if role == 'group_validation':
                result['eligible_for_seed_confirmation'] = True
    result['total_development_recipes'] = len(rows)
    write_json(RESEARCH / 'normal_fuzzers_focus_development.json', result)
    write_json(RESEARCH / 'normal_fuzzers_focus_progress.json', result)
    return result


if __name__ == '__main__':
    import_module('flowscope.normal_fuzzers_focus').run()

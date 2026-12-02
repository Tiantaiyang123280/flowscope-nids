"""Group-disjoint training OOF for weak-class posterior/decision learning."""
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import psutil
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold

from .confusion_focus import WEAK, canonical
from .data import CLASSES, load_development
from .ensembles import fixed_fold_fit
from .io import read_json, sha256, write_json
from .macro_decoder import MacroDecisionBundle, affine_fit, fit_calibrator, log_features, temperature_fit
from .metrics import evaluate
from .modeling import load_bundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path
from .weak_thresholds import WeakThresholdBundle, coordinate_fit

PLAN = RESEARCH / 'group_oof_focus_plan.json'
STUDY = ARTIFACTS / 'benchmarks/unsw-group-oof-focus-v1'
REFERENCE = 'retrieval_fusion-42-5840236'


def run():
    started = time.perf_counter()
    evidence = read_json(RESEARCH / 'ensemble_development.json')
    sources = [read_json(ARTIFACTS / 'runs' / i / 'run.json') for i in evidence['source_run_ids']]
    reference = read_json(ARTIFACTS / 'runs' / REFERENCE / 'run.json')
    plan = {'study': 'unsw-group-oof-focus-v1', 'source_run_ids': evidence['source_run_ids'],
        'reference_model_sha256': sha256(resolve_record_path(reference['model_path'])),
        'source_model_sha256': [sha256(resolve_record_path(r['model_path'])) for r in sources],
        'source_fixed_tree_counts': [r['best_iteration'] for r in sources],
        'outer_track': 'Existing random development validation; grouped folds below are inside its TRAINING rows',
        'training_folds': 'StratifiedGroupKFold3shuffle42 by all42 canonical raw features, index/labels excluded',
        'base_model_fits': 9, 'calibration': '3-fold group-disjoint log-probability logistic C1, full refit on all training OOF',
        'decisions': ['calibrated_argmax', 'affine_macro_f1', 'affine_weak_bias0', 'affine_weak_bias0.0001'],
        'reference_mixes': [.5, 1.], 'development_recipes': 8,
        'boosting_new_parameter_trials': 0, 'stopping': 'Source fixed tree counts, no outer validation early stopping',
        'promotion': 'Random Macro-F1>=.6795111418637143 and Analysis/Backdoor F1 both>=original reference, then outer group/order and independent seeds',
        'official_test_opened_in_this_campaign': False, 'first_official_test_previously_opened': True,
        'campaign_seconds_limit': 7200, 'process_rss_gib_limit': 20,
        'source_sha256': {p: sha256(Path(__file__).parent / p) for p in
            ['group_oof_focus.py', 'macro_decoder.py', 'weak_thresholds.py', 'ensembles.py']},
        'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        if any(old.get(k) != v for k, v in plan.items() if k != 'declared_at'):
            raise ValueError('Grouped OOF plan changed')
    else:
        write_json(PLAN, plan)
    train, val, schema = load_development()
    y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    built = canonical(train, schema['features'])
    groups = pd.util.hash_pandas_object(built, index=False).to_numpy()
    if built.assign(_key=groups).drop_duplicates()._key.duplicated().any():
        raise ValueError('Training feature hash collision')
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(train, y, groups))
    STUDY.mkdir(parents=True, exist_ok=True)
    for fold, (fit, hold) in enumerate(folds):
        if np.intersect1d(groups[fit], groups[hold]).size:
            raise ValueError('Duplicate feature group crossed training OOF fold')
        if len(np.unique(y[fit])) != 10 or len(np.unique(y[hold])) != 10:
            raise ValueError('A training fold lacks a class')
    oof = np.zeros((len(train), len(sources), 10), dtype=np.float64)
    for m, source in enumerate(sources):
        for fold, (fit, hold) in enumerate(folds):
            folder = STUDY / f'{m}-{source["model"]}-fold{fold}'
            folder.mkdir(parents=True, exist_ok=True)
            state_path = folder / 'fit.json'
            weight_path, pred_path = folder / 'model.joblib', folder / 'held_predictions.npz'
            state = read_json(state_path)
            if state and state.get('status') == 'complete':
                if (state['plan_sha256'] != sha256(PLAN) or sha256(weight_path) != state['model_sha256']
                    or sha256(pred_path) != state['predictions_sha256']):
                    raise ValueError('Cached grouped OOF artifacts changed')
                saved = np.load(pred_path)
                np.testing.assert_array_equal(saved['source_id'], train.id.to_numpy()[hold])
                np.testing.assert_array_equal(saved['truth'], y[hold])
                probabilities = saved['probabilities']
            else:
                if time.perf_counter() - started > plan['campaign_seconds_limit']:
                    raise TimeoutError('Grouped OOF campaign budget reached')
                if psutil.Process().memory_info().rss > plan['process_rss_gib_limit'] * 1024**3:
                    raise MemoryError('Grouped OOF process memory budget reached')
                write_json(RESEARCH / 'group_oof_focus_progress.json', {'status': 'training_grouped_oof',
                    'source_model': source['model'], 'fold': fold + 1, 'folds': 3, 'completed_base_fits': m * 3 + fold,
                    'base_fits': 9, 'pid': psutil.Process().pid, 'elapsed_seconds': time.perf_counter() - started,
                    'official_test_opened_in_this_campaign': False})
                fit_start = time.perf_counter()
                bundle = fixed_fold_fit(source, train.iloc[fit], y[fit], schema['features'])
                probabilities = bundle.predict_proba(train.iloc[hold])
                joblib.dump(bundle, weight_path, compress=3)
                np.savez_compressed(pred_path, source_id=train.id.to_numpy()[hold], truth=y[hold],
                    probabilities=probabilities, training_indices=fit, held_indices=hold)
                memory = psutil.Process().memory_info()
                write_json(state_path, {'status': 'complete', 'plan_sha256': sha256(PLAN),
                    'source_run_id': source['id'], 'fold': fold, 'training_rows': len(fit), 'held_rows': len(hold),
                    'overlapping_raw_feature_groups': 0, 'model_sha256': sha256(weight_path),
                    'predictions_sha256': sha256(pred_path), 'fit_and_score_seconds': time.perf_counter() - fit_start,
                    'peak_process_rss_mb': getattr(memory, 'peak_wset', memory.rss) / 1024**2})
                del bundle
            oof[hold, m] = probabilities
            print('Grouped OOF complete', source['model'], fold + 1, flush=True)
    p = oof.mean(axis=1)
    np.savez_compressed(STUDY / 'training_oof.npz', source_id=train.id.to_numpy(), truth=y, probabilities=p,
        raw_feature_groups=groups, plan_sha256=sha256(PLAN))
    write_json(RESEARCH / 'group_oof_focus_progress.json', {'status': 'training_group_calibration',
        'completed_base_fits': 9, 'base_fits': 9, 'pid': psutil.Process().pid})
    calibrated_oof = np.zeros_like(p)
    for fit, hold in folds:
        calibration = fit_calibrator(p[fit], y[fit])
        calibrated_oof[hold] = calibration.predict_proba(log_features(p[hold]))
    calibration = fit_calibrator(p, y)
    val_p = []
    for r in sources + [reference]:
        pred = pd.read_parquet(resolve_record_path(r['prediction_path']))
        np.testing.assert_array_equal(pred.source_id, val.id)
        np.testing.assert_array_equal(pred.truth, truth)
        val_p.append(pred[['p_' + c for c in CLASSES]].to_numpy())
    probabilities = calibration.predict_proba(log_features(np.mean(val_p[:-1], axis=0)))
    a, b, details = affine_fit(y, calibrated_oof)
    temperature = temperature_fit(y, calibrated_oof * a + b)
    affine_oof = softmax((calibrated_oof * a + b) / temperature, axis=1)
    affine_val = softmax((probabilities * a + b) / temperature, axis=1)
    affine_model = MacroDecisionBundle([r['model_path'] for r in sources], plan['source_model_sha256'],
        calibration, a, b, temperature, True, reference['model_path'], plan['reference_model_sha256'],
        1., schema['features'])
    affine_path = STUDY / 'affine_decoder.joblib'
    joblib.dump(affine_model, affine_path, compress=3)
    rows = []
    for decision in plan['decisions']:
        bias = np.zeros(10)
        candidate = probabilities
        decision_details = details
        if decision != 'calibrated_argmax':
            candidate = affine_val
        if decision.startswith('affine_weak_bias'):
            penalty = float(decision.removeprefix('affine_weak_bias'))
            bias, decision_details = coordinate_fit(y, affine_oof, [CLASSES.index(c) for c in WEAK], penalty)
            candidate = softmax(np.log(np.clip(affine_val, 1e-12, 1)) + bias, axis=1)
        for mix in plan['reference_mixes']:
            run_id = f'group_oof_focus-v1-{decision}-m{mix}-42'
            destination = ARTIFACTS / 'runs' / run_id / 'run.json'
            previous = read_json(destination)
            if previous and previous.get('status') == 'complete':
                if previous['plan_sha256'] != sha256(PLAN):
                    raise ValueError('Grouped OOF recipe plan changed')
                rows.append(previous); continue
            if decision.startswith('affine_weak_bias'):
                model = WeakThresholdBundle(str(affine_path), sha256(affine_path), reference['model_path'],
                    sha256(resolve_record_path(reference['model_path'])), bias, mix, schema['features'])
            else:
                model = MacroDecisionBundle([r['model_path'] for r in sources], plan['source_model_sha256'], calibration,
                    a, b, temperature, decision != 'calibrated_argmax', reference['model_path'],
                    sha256(resolve_record_path(reference['model_path'])), mix, schema['features'])
            model.metadata = {'evaluation': 'validation', 'plan_sha256': sha256(PLAN)}
            actual_p = (1 - mix) * val_p[-1] + mix * candidate
            model_path = ARTIFACTS / 'models' / (run_id + '.joblib')
            joblib.dump(model, model_path, compress=3)
            actual = joblib.load(model_path).predict_proba(val.iloc[:131])
            np.testing.assert_allclose(actual, actual_p[:131], atol=2e-7, rtol=0)
            pred = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth,
                'prediction': actual_p.argmax(axis=1), 'confidence': actual_p.max(axis=1)})
            for c, name in enumerate(CLASSES):pred['p_' + name] = actual_p[:, c]
            prediction_path = ARTIFACTS / 'predictions' / (run_id + '.parquet')
            pred.to_parquet(prediction_path, index=False)
            r = {'id': run_id, 'model': 'grouped_oof_decoder', 'study': plan['study'], 'status': 'complete', 'evaluation': 'validation',
                'seed': 42, 'decision': decision, 'mix': mix, 'bias': bias, 'training_oof_details': decision_details,
                'metrics': evaluate(truth, actual_p, CLASSES), 'plan_sha256': sha256(PLAN),
                'model_path': str(model_path), 'model_sha256': sha256(model_path), 'model_bytes': model_path.stat().st_size,
                'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path),
                'source_run_ids': evidence['source_run_ids'] + [REFERENCE], 'raw_feature_count': 42, 'feature_count': 55, 'engineered': True,
                'train_rows': len(train), 'evaluation_rows': len(val), 'official_test_opened_in_this_campaign': False,
                'sota_status': 'not_verified', 'started_at': datetime.now(timezone.utc).isoformat(),
                'finished_at': datetime.now(timezone.utc).isoformat(), 'reproduction': 'python -m flowscope.group_oof_focus'}
            write_json(destination, r); rows.append(r)
            print({'id': run_id, 'macro_f1': r['metrics']['macro_f1']}, flush=True)
    best = max(rows, key=lambda r: r['metrics']['macro_f1'])
    before = {r['class']: r['f1'] for r in reference['metrics']['per_class']}
    after = {r['class']: r['f1'] for r in best['metrics']['per_class']}
    result = {'status': 'complete', 'base_model_fits': 9, 'development_recipes': len(rows), 'best_id': best['id'],
        'best_macro_f1': best['metrics']['macro_f1'], 'eligible_for_group_order_confirmation': best['metrics']['macro_f1'] >= .6795111418637143
            and all(after[c] >= before[c] for c in ['Analysis', 'Backdoor']),
        'elapsed_seconds': time.perf_counter() - started, 'plan_sha256': sha256(PLAN), 'official_test_opened_in_this_campaign': False}
    write_json(RESEARCH / 'group_oof_focus_development.json', result)
    write_json(RESEARCH / 'group_oof_focus_progress.json', {'status': 'complete', **result})
    return result


if __name__ == '__main__':
    import_module('flowscope.group_oof_focus').run()

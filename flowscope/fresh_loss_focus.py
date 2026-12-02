"""Fresh fixed-budget training with the numerically verified weak Soft-F1 loss."""
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil

from .confusion_focus import SOURCES, WEAK
from .data import CLASSES, load_development
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .modeling import load_bundle
from .paths import ARTIFACTS, RESEARCH, resolve_record_path
from .weak_loss_focus import WeakLossBundle, loss_and_gradient

PLAN = RESEARCH / 'fresh_loss_focus_plan.json'


def run():
    started = time.perf_counter()
    sources = {t: read_json(ARTIFACTS / 'runs' / i / 'run.json') for t, i in SOURCES.items()}
    reference = read_json(ARTIFACTS / 'runs/retrieval_fusion-42-5840236/run.json')
    plan = {'study': 'unsw-fresh-loss-focus-v1', 'source_run_ids': SOURCES,
        'source_model_sha256': {t: sha256(resolve_record_path(r['model_path'])) for t, r in sources.items()},
        'tracks': list(SOURCES), 'soft_f1_strengths': [0., 1.], 'trees_per_class': {t: r['best_iteration'] for t, r in sources.items()},
        'training': 'Fresh trees with current-track training-only preprocessing reused; fixed original learning rate/architecture/weights/count',
        'weak_classes': WEAK, 'curvature_scale': 'Multiply shared proxy by K/(2*(K-1)); CE component matches native multiclass diagonal factor',
        'control': 'Fresh weighted CE with identical fixed optimization budget and initialization',
        'new_boosting_parameter_search_trials': 0, 'development_recipes': 6,
        'promotion': 'Method Macro-F1>=.6795111418637143, order gain over freshCE>=.005, group gain>=-.002; random Analysis/Backdoor F1 both>=original registered reference',
        'official_test_opened_in_this_campaign': False, 'first_official_test_previously_opened': True,
        'source_sha256': sha256(Path(__file__)), 'gradient_source_sha256': sha256(Path(__file__).parent / 'weak_loss_focus.py'),
        'campaign_seconds_limit': 7200, 'process_tree_rss_gib_limit': 20, 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        if any(old.get(k) != v for k, v in plan.items() if k != 'declared_at'):
            raise ValueError('Fresh weak-loss plan changed')
    else:write_json(PLAN, plan)
    rows = []
    for track, source in sources.items():
        train, val, schema = load_development(track)
        base = load_bundle(source['model_path'])
        if sha256(resolve_record_path(source['model_path'])) != plan['source_model_sha256'][track]:
            raise ValueError('Source preprocessing/configuration model changed')
        y = train.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        x = base.transform(train)
        counts = np.bincount(y, minlength=10)
        w = (len(y) / (10 * counts)) ** source.get('weight_power', 0)
        weights = w[y] / w[y].mean()
        params = dict(base.estimator.booster_.params)
        for key in ['num_iterations', 'n_estimators', 'num_boost_round', 'early_stopping_round', 'early_stopping_rounds', 'objective', 'metric']:
            params.pop(key, None)
        params.update(num_class=10, metric='None', verbosity=-1, num_threads=4,
            learning_rate=base.estimator.learning_rate, seed=42)
        for strength in plan['soft_f1_strengths']:
            run_id = f'fresh_loss_focus-v1-{track}-soft{strength}-42'
            destination = ARTIFACTS / 'runs' / run_id / 'run.json'
            previous = read_json(destination)
            if previous and previous.get('status') == 'complete':
                if previous['plan_sha256'] != sha256(PLAN):raise ValueError('Fresh loss record plan changed')
                for p, checksum in [(previous['model_path'], previous['model_sha256']), (previous['prediction_path'], previous['prediction_sha256'])]:
                    if sha256(resolve_record_path(p)) != checksum:raise ValueError('Fresh loss artifact changed')
                rows.append(previous);continue
            write_json(RESEARCH / 'fresh_loss_focus_progress.json', {'status': 'fresh_weak_loss_training', 'track': track,
                'soft_f1_strength': strength, 'rounds': source['best_iteration'], 'completed': len(rows), 'total': 6,
                'pid': psutil.Process().pid, 'elapsed_seconds': time.perf_counter() - started})
            fit_start = time.perf_counter()
            def objective(raw, dataset):
                _, g, h = loss_and_gradient(raw, y, weights, [CLASSES.index(c) for c in WEAK], strength)
                return g, h * 10 / 18
            booster = lgb.train({**params, 'objective': objective}, lgb.Dataset(x, label=y), num_boost_round=source['best_iteration'])
            assert booster.num_trees() == source['best_iteration'] * 10
            seconds = time.perf_counter() - fit_start
            bundle = WeakLossBundle(booster, base.preprocessor, schema['features'], selected=base.selected, engineered=base.engineered,
                metadata={'evaluation': track, 'plan_sha256': sha256(PLAN)})
            p = bundle.predict_proba(val)
            model_path = ARTIFACTS / 'models' / (run_id + '.joblib')
            joblib.dump(bundle, model_path, compress=3)
            np.testing.assert_array_equal(joblib.load(model_path).predict_proba(val.iloc[:131]), p[:131])
            pred = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth,
                'prediction': p.argmax(axis=1), 'confidence': p.max(axis=1)})
            for c, name in enumerate(CLASSES):pred['p_' + name] = p[:, c]
            prediction_path = ARTIFACTS / 'predictions' / (run_id + '.parquet')
            pred.to_parquet(prediction_path, index=False)
            r = {'id': run_id, 'model': 'fresh_weak_soft_f1', 'study': plan['study'], 'status': 'complete', 'evaluation': track, 'seed': 42,
                'soft_f1_strength': strength, 'train_seconds': seconds, 'fixed_boosting_rounds': source['best_iteration'], 'metrics': evaluate(truth, p, CLASSES),
                'plan_sha256': sha256(PLAN), 'model_path': str(model_path), 'model_sha256': sha256(model_path), 'model_bytes': model_path.stat().st_size,
                'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path), 'source_run_ids': [source['id']],
                'raw_feature_count': 42, 'feature_count': source['feature_count'], 'engineered': base.engineered,
                'train_rows': len(train), 'evaluation_rows': len(val), 'peak_rss_mb': psutil.Process().memory_info().peak_wset / 1024**2,
                'official_test_opened_in_this_campaign': False, 'sota_status': 'not_verified',
                'started_at': datetime.now(timezone.utc).isoformat(), 'finished_at': datetime.now(timezone.utc).isoformat(),
                'reproduction': 'python scripts/research_tree_guard.py unsw-fresh'}
            write_json(destination, r);rows.append(r)
            print({'id': run_id, 'macro_f1': r['metrics']['macro_f1']}, flush=True)
    tracks = {t: {r['soft_f1_strength']: r for r in rows if r['evaluation'] == t} for t in SOURCES}
    gains = {t: r[1.]['metrics']['macro_f1'] - r[0.]['metrics']['macro_f1'] for t, r in tracks.items()}
    before = {r['class']: r['f1'] for r in reference['metrics']['per_class']}
    after = {r['class']: r['f1'] for r in tracks['validation'][1.]['metrics']['per_class']}
    eligible = (tracks['validation'][1.]['metrics']['macro_f1'] >= .6795111418637143 and gains['order_validation'] >= .005
        and gains['group_validation'] >= -.002 and all(after[c] >= before[c] for c in WEAK[:2]))
    result = {'status': 'complete', 'development_recipes': len(rows), 'gains_over_fresh_ce': gains,
        'method_random_macro_f1': tracks['validation'][1.]['metrics']['macro_f1'], 'eligible_for_seed_confirmation': eligible,
        'elapsed_seconds': time.perf_counter() - started, 'plan_sha256': sha256(PLAN), 'official_test_opened_in_this_campaign': False}
    write_json(RESEARCH / 'fresh_loss_focus_development.json', result)
    write_json(RESEARCH / 'fresh_loss_focus_progress.json', {'status': 'complete', **result})
    return result


if __name__ == '__main__':import_module('flowscope.fresh_loss_focus').run()

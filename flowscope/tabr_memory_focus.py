"""Finite full/deduplicated training-memory challenge for the pinned nativeTabR."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import random, time, os
import joblib
import numpy as np
import pandas as pd
import psutil
import torch
import faiss
from .vendor.tabr import Model
from .retrieval import TabRBundle, excluded_candidate_positions
from .retrieval_stable import StableTabRBundle
from .neural import fit_preprocessor, transform
from .data import CLASSES, load_development
from .metrics import evaluate
from .paths import ARTIFACTS, RESEARCH, DATA, resolve_record_path
from .io import read_json, write_json, sha256

PLAN = RESEARCH / 'tabr_memory_focus_plan.json'
STUDY = 'unsw-tabr-memory-focus-v1'
FOLDER = ARTIFACTS / 'benchmarks' / STUDY
MODES = ['full', 'feature_label_unique']
BLENDS = [.05, .1, .2]
REFERENCE = 'nonlinear_seed_focus-v1-validation-stack-2026'
WEAK = ['Analysis', 'Backdoor', 'DoS', 'Fuzzers']
MODEL = dict(num_embeddings=None, d_main=96, d_multiplier=2., encoder_n_blocks=0, predictor_n_blocks=1,
             mixer_normalization=False, context_dropout=.1, dropout0=.1, dropout1=0., normalization='LayerNorm',
             activation='ReLU', memory_efficient=True, candidate_encoding_batch_size=2048)
TRAINING = dict(epochs=20, patience=6, batch_size=512, learning_rate=.001, weight_decay=.0001, recipe_timeout_seconds=2700)


def now(): return datetime.now(timezone.utc).isoformat()


def progress(status, **values):
    write_json(RESEARCH / 'tabr_memory_focus_progress.json', {'status': status, 'new_official_test_evaluations': 0, **values})
    print(status, values, flush=True)


def memory_positions(frame, features, mode):
    if mode == 'full': return np.arange(len(frame), dtype=np.int64)
    if mode == 'feature_label_unique':
        return np.flatnonzero(~frame.duplicated(features+['attack_cat'], keep='first').to_numpy())
    raise ValueError('Unknown TabR training-memory mode')


@dataclass
class MemoryTabRBlend:
    base_path: str
    base_sha256: str
    retrieval_path: str
    retrieval_sha256: str
    retrieval_weight: float
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, frame):
        base, retrieval = resolve_record_path(self.base_path), resolve_record_path(self.retrieval_path)
        if sha256(base) != self.base_sha256 or sha256(retrieval) != self.retrieval_sha256:
            raise ValueError('TabR记忆融合组件校验失败')
        return (1-self.retrieval_weight)*joblib.load(base).predict_proba(frame)+self.retrieval_weight*joblib.load(retrieval).predict_proba(frame)


def weak_f1(metrics):
    return float(np.mean([r['f1'] for r in metrics['per_class'] if r['class'] in WEAK]))


def train(mode):
    identity = f'tabr_memory_focus-v1-validation-{mode}-42'
    destination = ARTIFACTS / 'runs' / identity
    destination.mkdir(parents=True, exist_ok=True)
    old = read_json(destination / 'run.json')
    if old and old.get('status') == 'complete':
        assert old['plan_sha256'] == sha256(PLAN) and sha256(old['model_path']) == old['model_sha256'] and sha256(old['prediction_path']) == old['prediction_sha256']
        return old
    if old and old.get('status') in ['failed', 'budget_terminated']:
        raise RuntimeError('ClosedTabRmemoryfit cannotbe silently restarted; preservefailedrecord anddeclare a separate follow-up.')
    fit, val, schema = load_development('validation')
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4); faiss.omp_set_num_threads(4)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    record = {'id': identity, 'model': 'tabr_memory', 'study': STUDY, 'seed': seed, 'engineered': False, 'weight_power': .5,
              'evaluation': 'validation', 'status': 'running', 'memory_mode': mode, 'params': TRAINING,
              'plan_sha256': sha256(PLAN), 'started_at': now(), 'pid': os.getpid(), 'history': [],
              'raw_feature_count': 42, 'feature_count': 42, 'official_test_opened_in_this_campaign': False,
              'sota_status': 'not_verified'}
    write_json(destination / 'run.json', record)
    started = time.perf_counter()
    try:
        preprocessing = fit_preprocessor(fit, schema['features'])
        xn, xc = transform(fit, schema['features'], False, preprocessing)
        y = fit.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
        pool = memory_positions(fit, schema['features'], mode)
        pool_ids = fit.id.to_numpy()[pool]
        assert not np.intersect1d(pool_ids, val.id.to_numpy()).size
        assert len(np.unique(pool)) == len(pool) and np.all(pool[:-1] < pool[1:])
        assert set(y[pool]) == set(range(10))
        memory_file = destination / 'memory.npz'
        np.savez_compressed(memory_file, training_position=pool, source_id=pool_ids, truth=y[pool])
        configuration = {**MODEL, 'n_num_features': xn.shape[1], 'n_bin_features': 0,
                         'cat_cardinalities': [len(preprocessing['vocabulary'][c])+1 for c in preprocessing['categorical']], 'n_classes': 10}
        model = Model(**configuration)
        optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING['learning_rate'], weight_decay=TRAINING['weight_decay'])
        x = {'num': torch.from_numpy(xn), 'cat': torch.from_numpy(xc)}
        target = torch.from_numpy(y)
        counts = np.bincount(y, minlength=10)
        loss_weight = torch.tensor((len(y)/(10*counts))**.5, dtype=torch.float32)
        truth = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        best, best_epoch, state, exhausted = -1., 0, None, False
        fit_started = time.perf_counter()
        for epoch in range(1, TRAINING['epochs']+1):
            model.train(); permutation = torch.randperm(len(fit)); loss_sum = 0.; batches = 0
            for positions in permutation.split(TRAINING['batch_size']):
                if time.perf_counter()-fit_started > TRAINING['recipe_timeout_seconds']:
                    exhausted = True; break
                candidate = pool[excluded_candidate_positions(pool, positions.numpy())]
                assert not np.intersect1d(candidate, positions.numpy()).size
                optimizer.zero_grad(set_to_none=True)
                logits = model(x_={k: v[positions] for k, v in x.items()}, y=target[positions],
                               candidate_x_={k: v[candidate] for k, v in x.items()}, candidate_y=target[candidate],
                               context_size=32, is_train=True)
                loss = torch.nn.functional.cross_entropy(logits, target[positions], weight=loss_weight)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
                loss_sum += float(loss.detach()); batches += 1
                if batches % 20 == 0:
                    progress('training_tabr_memory', run_id=identity, memory_mode=mode, memory_rows=len(pool), epoch=epoch,
                             batches=batches, total_batches=int(np.ceil(len(fit)/512)), elapsed_fit_seconds=time.perf_counter()-fit_started)
            if exhausted: break
            current = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
            bundle = StableTabRBundle(TabRBundle(configuration, current, preprocessing, schema['features'],
                                                xn[pool].copy(), xc[pool].copy(), y[pool].copy(), pool_ids.copy(), 32))
            probability = bundle.predict_proba(val)
            metrics = evaluate(truth, probability, CLASSES)
            score = metrics['macro_f1']
            if score > best+.0001:
                best, best_epoch, state = score, epoch, current
                joblib.dump(state, destination / 'best_state.joblib', compress=3)
            row = {'epoch': epoch, 'training_mean_batch_loss': loss_sum/max(batches, 1),
                   'development_macro_f1': score, 'weak_mean_f1': weak_f1(metrics),
                   'elapsed_fit_and_validation_seconds': time.perf_counter()-fit_started}
            record['history'].append(row); write_json(destination / 'run.json', record)
            progress('tabr_memory_epoch_complete', run_id=identity, memory_mode=mode, memory_rows=len(pool), best_macro_f1=best, **row)
            del bundle
            if epoch-best_epoch >= TRAINING['patience']: break
        if state is None: raise RuntimeError('No complete TabRmemoryepoch finished within the declared fitbudget')
        fit_seconds = time.perf_counter()-fit_started
        base = TabRBundle(configuration, state, preprocessing, schema['features'], xn[pool].copy(), xc[pool].copy(), y[pool].copy(), pool_ids.copy(), 32,
                          metadata={'run_id': identity, 'source_commit': '17baa9082506f8e7a0f8d11bb1e08212926a1507',
                                    'training_memory_only': True, 'memory_mode': mode, 'plan_sha256': sha256(PLAN)})
        bundle = StableTabRBundle(base, metadata={'run_id': identity, 'query_batch_size': 512, 'pad_last_query_batch': True, 'study': STUDY})
        inference_started = time.perf_counter(); probability = bundle.predict_proba(val); inference = time.perf_counter()-inference_started
        metrics = evaluate(truth, probability, CLASSES)
        model_path = ARTIFACTS / 'models' / (identity+'.joblib'); joblib.dump(bundle, model_path, compress=3)
        check = joblib.load(model_path).predict_proba(val.iloc[:131].iloc[::-1])
        np.testing.assert_allclose(check, probability[:131][::-1], rtol=0, atol=2e-7)
        np.testing.assert_array_equal(check.argmax(axis=1), probability[:131][::-1].argmax(axis=1))
        predictions = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': truth, 'prediction': probability.argmax(axis=1), 'confidence': probability.max(axis=1)})
        for j, c in enumerate(CLASSES): predictions['p_'+c] = probability[:, j]
        prediction_path = ARTIFACTS / 'predictions' / (identity+'.parquet'); predictions.to_parquet(prediction_path, index=False)
        record.update(status='complete', finished_at=now(), metrics=metrics, train_rows=len(fit), evaluation_rows=len(val),
                      train_seconds=fit_seconds, train_seconds_scope='Traininganddevelopmentvalidation; noofficialtest', inference_seconds=inference,
                      elapsed_seconds=time.perf_counter()-started, best_iteration=best_epoch, completed_epochs=len(record['history']), budget_exhausted=exhausted,
                      model_path=str(model_path), model_sha256=sha256(model_path), model_bytes=model_path.stat().st_size,
                      prediction_path=str(prediction_path), prediction_sha256=sha256(prediction_path), retrieval_memory_rows=len(pool),
                      retrieval_memory_manifest=str(memory_file), retrieval_memory_sha256=sha256(memory_file), retrieval_validation_id_overlap=0,
                      retrieval_memory_class_counts=np.bincount(y[pool], minlength=10).tolist(),
                      peak_rss_mb=psutil.Process().memory_info().peak_wset/1024**2,
                      environment={'torch': torch.__version__, 'faiss': faiss.__version__, 'device': 'cpu', 'threads': 4},
                      reproduction='python scripts/research_tree_guard.py unsw-tabr-memory')
        write_json(destination / 'run.json', record)
        return record
    except Exception as exc:
        record.update(status='failed', finished_at=now(), error=str(exc))
        write_json(destination / 'run.json', record)
        raise


def publish_blends(source, reference):
    _, val, schema = load_development('validation')
    a = pd.read_parquet(source['prediction_path']); b = pd.read_parquet(reference['prediction_path'])
    np.testing.assert_array_equal(a.source_id, val.id); np.testing.assert_array_equal(b.source_id, val.id)
    np.testing.assert_array_equal(a.truth, b.truth)
    columns = ['p_'+c for c in CLASSES]; records = []
    for weight in BLENDS:
        identity = f"tabr_memory_focus-v1-validation-{source['memory_mode']}-blend{weight}-42"
        path = ARTIFACTS / 'runs' / identity / 'run.json'; path.parent.mkdir(parents=True, exist_ok=True)
        old = read_json(path)
        if old and old.get('status') == 'complete':
            assert old['plan_sha256'] == sha256(PLAN) and sha256(old['model_path']) == old['model_sha256'] and sha256(old['prediction_path']) == old['prediction_sha256']
            records.append(old); continue
        probability = (1-weight)*b[columns].to_numpy()+weight*a[columns].to_numpy()
        bundle = MemoryTabRBlend(reference['model_path'], reference['model_sha256'], source['model_path'], source['model_sha256'], weight, schema['features'])
        bundle.metadata = {'run_id': identity, 'study': STUDY, 'evaluation': 'validation', 'plan_sha256': sha256(PLAN)}
        model_path = ARTIFACTS / 'models' / (identity+'.joblib'); joblib.dump(bundle, model_path, compress=3)
        np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.head(64)), probability[:64], rtol=1e-6, atol=2e-7)
        p = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': a.truth, 'prediction': probability.argmax(axis=1), 'confidence': probability.max(axis=1)})
        for j, c in enumerate(CLASSES): p['p_'+c] = probability[:, j]
        prediction_path = ARTIFACTS / 'predictions' / (identity+'.parquet'); p.to_parquet(prediction_path, index=False)
        record = {'id': identity, 'model': 'tabr_memory_blend', 'study': STUDY, 'seed': 42, 'evaluation': 'validation', 'status': 'complete',
                  'memory_mode': source['memory_mode'], 'retrieval_weight': weight, 'metrics': evaluate(a.truth, probability, CLASSES),
                  'raw_feature_count': 42, 'feature_count': 42, 'train_rows': source['train_rows'], 'evaluation_rows': len(val),
                  'model_path': str(model_path), 'model_sha256': sha256(model_path), 'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path),
                  'plan_sha256': sha256(PLAN), 'official_test_opened_in_this_campaign': False, 'new_official_test_evaluations': 0,
                  'sota_status': 'not_verified', 'finished_at': now()}
        write_json(path, record); records.append(record)
        print(identity, record['metrics']['macro_f1'], weak_f1(record['metrics']), flush=True)
    return records


def run():
    FOLDER.mkdir(parents=True, exist_ok=True)
    manifest = RESEARCH / 'tabr_source_manifest.json'; source = read_json(manifest)
    assert source['model_class_unchanged'] and sha256(Path(__file__).with_name('vendor') / 'tabr.py') == source['vendored_module_sha256']
    reference = read_json(ARTIFACTS / 'runs' / REFERENCE / 'run.json')
    assert reference['evaluation'] == 'validation' and sha256(reference['model_path']) == reference['model_sha256'] and sha256(reference['prediction_path']) == reference['prediction_sha256']
    plan = {'study': STUDY, 'benchmark': 'UNSW-NB15officialten-class', 'evaluation': 'development_validation', 'seed': 42,
            'memory_modes': MODES, 'model': MODEL, 'training': TRAINING, 'context_size': 32, 'class_weight_power': .5,
            'memory_definitions': {'full': 'All140272developmenttrainingrowsinexistingfixedorder.',
                'feature_label_unique': 'Stablefirstrowper42rawinputfields+trainingattack_cat;retainlabelconflictsasdistinctmemoryentries.88309rows.'},
            'preprocessing': 'Existingtraining-onlymedian,normalQuantileTransformer,categoricalvocabulary andunknownindex0.',
            'self_exclusion': 'Removeallquerybatchpositionsfromcandidatepool;unchangedofficialforwardappendsbatchthenremoveseachexactself.',
            'inference': 'ExistingStableTabRBundlequeryblocks512,padlastqueryblock;trainingmemoryonly,noevaluationlabelsormemoryrows.',
            'maximum_new_model_fits': 2, 'maximum_development_recipes': 8, 'blend_weights': BLENDS, 'reference': REFERENCE,
            'reference_model_sha256': reference['model_sha256'], 'reference_prediction_sha256': reference['prediction_sha256'], 'weak_classes': WEAK,
            'selection': 'Twofixedmemorymodelsand6probabilityblends;highestMacro-F1thenweakmeanF1. Enterseparatelyregisteredrobustnessconfirmation onlyifMacro-F1>=reference+.001 andweakmeanF1>=reference+.01.',
            'prior_comparator': 'EarlierCPUtabr_plan.json retained16295balancedmemoryrows;preserveoldertrialswithoutoverwritingtheirbudget.',
            'scope': 'CPUmemory-scaleablation,notauthorstunedconfiguration;noofficialtestevaluationorautomaticfinalfreeze.',
            'source_sha256': sha256(Path(__file__)), 'upstream_source_manifest_sha256': sha256(manifest),
            'dependencies_sha256': {n: sha256(Path(__file__).parent / n) for n in ['retrieval.py', 'retrieval_stable.py', 'vendor/tabr.py', 'neural.py', 'data.py', 'modeling.py', 'metrics.py']},
            'split_sha256': sha256(DATA / 'processed/unsw-nb15/development_split.npz'), 'new_official_test_evaluations': 0,
            'resource_budget': 'CPU4threads,22GiBprocess-tree,max2700sperfit,2hourcampaign;no boostingtrialsorpaidresources.',
            'sota_claim_allowed': False, 'declared_at': now()}
    if PLAN.exists():
        old = read_json(PLAN); assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at')
    else: write_json(PLAN, plan)
    records = []
    for mode in MODES:
        model = train(mode); records.append(model); records.extend(publish_blends(model, reference))
    assert len(records) == 8
    best = max(records, key=lambda r: (r['metrics']['macro_f1'], weak_f1(r['metrics'])))
    result = {'status': 'complete', 'study': STUDY, 'development_recipes': 8, 'new_scientific_model_fits': 2,
              'run_ids': [r['id'] for r in records], 'best_id': best['id'], 'best_macro_f1': best['metrics']['macro_f1'],
              'reference_id': REFERENCE, 'reference_macro_f1': reference['metrics']['macro_f1'],
              'weak_mean_f1_gain': weak_f1(best['metrics'])-weak_f1(reference['metrics']),
              'eligible_for_robustness_confirmation': bool(best['metrics']['macro_f1'] >= reference['metrics']['macro_f1']+.001 and weak_f1(best['metrics']) >= weak_f1(reference['metrics'])+.01),
              'freeze_eligible': False, 'plan_sha256': sha256(PLAN), 'new_official_test_evaluations': 0, 'sota_claim_allowed': False}
    write_json(RESEARCH / 'tabr_memory_focus_development.json', result)
    progress('complete', **{k: v for k, v in result.items() if k != 'status'})
    return result


if __name__ == '__main__':
    from flowscope.tabr_memory_focus import run
    run()

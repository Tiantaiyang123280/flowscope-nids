"""Prospective native TabM numerical-embedding screen on two development splits.

Run through tabm_embedding_focus_runner so serialized classes have canonical names.
No official-test data or scoring is used by this campaign.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import copy
import os
import random
import shutil
import sys
import time

import joblib
import numpy as np
import pandas as pd
import psutil
import rtdl_num_embeddings as num
import torch
from sklearn.metrics import f1_score

from .data import CLASSES, CATEGORICAL, load_development
from .io import read_json, write_json, sha256
from .metrics import evaluate
from .neural import fit_preprocessor, transform, COMMIT
from .paths import ROOT, DATA, RESEARCH, ARTIFACTS, resolve_record_path, ensure_dirs
from .vendor.tabm import TabM

NAME = 'tabm_embedding_focus'
STUDY = 'unsw-tabm-embedding-focus-v1'
PLAN = RESEARCH / (NAME + '_plan.json')
FOLDER = ARTIFACTS / 'benchmarks' / STUDY
ROLES = ['validation', 'order_validation']
VARIANTS = ['none', 'quantile', 'tree']
MIXES = [.1, .25, .5, 1.]
WEAK = ['Analysis', 'Backdoor', 'DoS', 'Fuzzers']
PARAMS = dict(arch_type='tabm', n_blocks=3, d_block=256, dropout=.1, k=16,
              learning_rate=.002, weight_decay=.0003, weight_power=.25,
              epochs=40, patience=8, improvement=.0001, batch_size=256,
              inference_batch_size=512, max_fit_seconds=1200, torch_threads=4,
              embedding_dim=16, n_bins=48,
              tree_kwargs=dict(min_samples_leaf=64, random_state=42, class_weight='balanced'))


def now(): return datetime.now(timezone.utc).isoformat()


def progress(status, **values):
    record = dict(status=status, updated_at=now(), pid=os.getpid(),
                  process_created_at=psutil.Process().create_time(),
                  new_official_test_evaluations=0, **values)
    write_json(RESEARCH / (NAME + '_progress.json'), record)
    print(status, values, flush=True)


def prevent_test_files():
    def audit(event, arguments):
        if event == 'open' and isinstance(arguments[0], (str, bytes, os.PathLike)):
            name = str(arguments[0]).replace('\\', '/').rsplit('/', 1)[-1].lower()
            if name in ['official_test.parquet', 'unsw_nb15_testing-set.csv']:
                raise RuntimeError('Numerical embedding screen cannot open official test files.')
    sys.addaudithook(audit)


def reference(role):
    record = read_json(ARTIFACTS / 'runs' / f'nonlinear_stack_focus-v1-{role}-raw_scores-m1.0-42' / 'run.json')
    assert record['status'] == 'complete' and record['evaluation'] == role
    for category in ['model', 'prediction']:
        assert sha256(resolve_record_path(record[category + '_path'])) == record[category + '_sha256']
    return record


def weak_f1(metrics):
    return float(np.mean([p['f1'] for p in metrics['per_class'] if p['class'] in WEAK]))


def source_files():
    return [Path(__file__), ROOT / 'flowscope/tabm_embedding_focus_runner.py',
            ROOT / 'scripts/run_tabm_embedding_guard.py', ROOT / 'scripts/research_tree_guard.py',
            *[ROOT / 'flowscope' / name for name in ['neural.py', 'modeling.py', 'data.py', 'metrics.py', 'vendor/tabm.py']],
            ROOT / 'requirements.lock.txt']


def seal_plan():
    receipt = read_json(RESEARCH / (NAME + '_preflight_validation.json'))
    assert receipt['passed'] and receipt['real_benchmark_model_fits'] == 0
    files = {str(p.relative_to(ROOT)).replace('\\', '/'): sha256(p) for p in source_files()}
    assert files == receipt['source_sha256']
    refs = {role: reference(role) for role in ROLES}
    plan = dict(study=STUDY, outer_roles=ROLES, variants=VARIANTS, neural_weights=MIXES,
                parameters=PARAMS, seed=42, maximum_new_scientific_fits=6, development_recipes=24,
                source_sha256=files, preflight_sha256=sha256(RESEARCH / (NAME + '_preflight_validation.json')),
                numerical_embedding_runtime_sha256=sha256(Path(num.__file__)),
                numerical_embedding_version=num.__version__, native_tabm_commit=COMMIT,
                sources_manifest_sha256=sha256(RESEARCH / 'sources/tabm-numerical-20261103/manifest.json'),
                split_sha256={role: sha256(DATA / 'processed/unsw-nb15' / ('development_split.npz' if role == 'validation' else 'order_development_split.npz')) for role in ROLES},
                training_parquet_sha256=sha256(DATA / 'processed/unsw-nb15/official_train.parquet'),
                references={role: dict(id=r['id'], model_sha256=r['model_sha256'], prediction_sha256=r['prediction_sha256']) for role, r in refs.items()},
                preprocessing='Training-only median, normal QuantileTransformer and categorical vocabularies from pinned neural.py. Drop training-constant numerical columns equally for all variants; retain raw42-field bundle contract.',
                embedding='Native PiecewiseLinearEmbeddings version B, activation=False, d_embedding16. Quantile48 bins vs per-feature48-leaf classification trees fitted only on outer-training labels; no embeddings is the matched capacity control.',
                stopping='Development-screen early stopping by outer-development Macro-F1; all40 potential looks disclosed. Not an unbiased final evaluation. Best completed epoch retained on timeout.',
                selection='Same embedding variant and neural weight must beat matched no-embedding control on BOTH tracks by Macro-F1>=.001 and weak-class mean F1>=.01; additionally random>=.701122110236969 and order>=.5688788218057896. Eligible candidates require separately registered group and3-seed confirmation; no automatic test opening.',
                resource_budget='4CPUthreads,22GiB process tree,1200seconds perfit,3hourcampaign; no new booster trials or paidresources.',
                inference='C-contiguous float32 numerical tensors and fixed zero-padded512-row batches. Predict each sample independently; padding is discarded.',
                boosting_trials_added=0, new_official_test_evaluations=0, sota_claim_allowed=False,
                declared_at=now())
    if PLAN.exists():
        assert all(read_json(PLAN).get(k) == v for k, v in plan.items() if k != 'declared_at')
    else:
        snapshot = RESEARCH / 'code_snapshots/tabm-embedding-focus-v1-20261103'
        for relative in files:
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists(): assert sha256(target) == files[relative]
            else: shutil.copyfile(ROOT / relative, target)
        write_json(snapshot / 'manifest.json', dict(files=files, saved_at=now()))
        write_json(PLAN, plan)
    return read_json(PLAN)


def compute_bins(x, y, variant):
    if variant == 'none': return None
    arguments = {} if variant == 'quantile' else dict(y=y, regression=False, tree_kwargs=PARAMS['tree_kwargs'])
    return num.compute_bins(x, n_bins=PARAMS['n_bins'], **arguments)


def make_model(numeric_count, cardinalities, bins):
    embedding = None if bins is None else num.PiecewiseLinearEmbeddings(
        bins, d_embedding=PARAMS['embedding_dim'], activation=False, version='B')
    return TabM.make(n_num_features=numeric_count, cat_cardinalities=cardinalities,
                     d_out=len(CLASSES), num_embeddings=embedding,
                     **{k: PARAMS[k] for k in ['arch_type', 'n_blocks', 'd_block', 'dropout', 'k']},
                     activation='ReLU', start_scaling_init='random-signs').cpu()


def predict_arrays(model, numeric, categorical):
    model.eval()
    x = np.ascontiguousarray(numeric, dtype=np.float32)
    cat = np.ascontiguousarray(categorical, dtype=np.int64)
    if not len(x): return np.empty((0, len(CLASSES)), dtype=float)
    parts = []
    size = PARAMS['inference_batch_size']
    with torch.inference_mode():
        for start in range(0, len(x), size):
            count = min(size, len(x) - start)
            xn = np.zeros((size, x.shape[1]), dtype=np.float32)
            xc = np.zeros((size, cat.shape[1]), dtype=np.int64)
            xn[:count], xc[:count] = x[start:start+count], cat[start:start+count]
            parts.append(model(torch.from_numpy(xn), torch.from_numpy(xc)).softmax(-1).mean(1).numpy()[:count].copy())
    return np.concatenate(parts).astype(float)


@dataclass
class EmbeddedTabMBundle:
    estimator: object
    preprocessor: dict
    active_numeric: np.ndarray
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, frame):
        torch.set_num_threads(PARAMS['torch_threads'])
        x, c = transform(frame, self.raw_features, False, self.preprocessor)
        return predict_arrays(self.estimator, x[:, self.active_numeric], c)


@dataclass
class EmbeddedTabMBlend:
    base_path: str
    base_sha256: str
    neural_path: str
    neural_sha256: str
    neural_weight: float
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    metadata: dict = field(default_factory=dict)

    def __getstate__(self): return {k: v for k, v in self.__dict__.items() if not k.startswith('_cached')}

    def predict_proba(self, frame):
        if not hasattr(self, '_cached_models'):
            assert sha256(resolve_record_path(self.base_path)) == self.base_sha256
            assert sha256(resolve_record_path(self.neural_path)) == self.neural_sha256
            self._cached_models = [joblib.load(resolve_record_path(p)) for p in [self.base_path, self.neural_path]]
        a, b = [model.predict_proba(frame) for model in self._cached_models]
        return (1-self.neural_weight)*a+self.neural_weight*b


def fit(role, variant, train, val, schema):
    folder = FOLDER / role / variant
    folder.mkdir(parents=True, exist_ok=True)
    old = read_json(folder / 'fit.json')
    if old:
        assert old['status'] == 'complete' and old['plan_sha256'] == sha256(PLAN)
        assert sha256(old['model_path']) == old['model_sha256']
        return old
    marker = folder / 'fit_status.json'
    if marker.exists(): raise RuntimeError('An existing incomplete fit cannot restart silently.')
    write_json(marker, dict(status='running', pid=os.getpid(), started_at=now(), plan_sha256=sha256(PLAN)))
    started = time.perf_counter()
    try:
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        prep = fit_preprocessor(train, schema['features'], False)
        x, cat = transform(train, schema['features'], False, prep)
        vx, vcat = transform(val, schema['features'], False, prep)
        active = np.flatnonzero(~prep['constant'])
        x = torch.from_numpy(np.ascontiguousarray(x[:, active]))
        cat = torch.from_numpy(np.ascontiguousarray(cat))
        y = torch.tensor(train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(), dtype=torch.int64)
        truth = val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
        bins = compute_bins(x, y, variant)
        np.savez_compressed(folder / 'training_contract.npz', train_source_id=train.id.to_numpy(),
                            validation_source_id=val.id.to_numpy(), active_numeric=active,
                            **({} if bins is None else {f'bin_{i}': b.numpy() for i,b in enumerate(bins)}))
        model = make_model(len(active), [len(prep['vocabulary'][c])+1 for c in CATEGORICAL], bins)
        optimizer = torch.optim.AdamW(model.parameters(), lr=PARAMS['learning_rate'], weight_decay=PARAMS['weight_decay'])
        counts = np.bincount(y.numpy(), minlength=10)
        weight = (len(y)/(10*counts))**PARAMS['weight_power']
        weight /= weight[y.numpy()].mean()
        weight = torch.tensor(weight, dtype=torch.float32)
        best, best_epoch, best_state = -1., 0, None
        history = []; budget_exhausted = False
        for epoch in range(1, PARAMS['epochs']+1):
            model.train(); order = torch.randperm(len(y)); loss_sum = 0.; batches = 0
            for index in order.split(PARAMS['batch_size']):
                if time.perf_counter()-started >= PARAMS['max_fit_seconds']:
                    budget_exhausted = True; break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[index], cat[index])
                loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), y[index].repeat_interleave(PARAMS['k']), weight=weight)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
                loss_sum += float(loss.detach()); batches += 1
            if budget_exhausted: break
            probability = predict_arrays(model, vx[:, active], vcat)
            score = float(f1_score(truth, probability.argmax(1), labels=range(10), average='macro', zero_division=0))
            if score > best+PARAMS['improvement']:
                best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
            row = dict(epoch=epoch, development_macro_f1=score, mean_batch_loss=loss_sum/max(batches,1),
                       elapsed_seconds=time.perf_counter()-started)
            history.append(row)
            write_json(folder / 'history.json', history)
            progress('training_native_tabm', outer=role, variant=variant, best_epoch=best_epoch,
                     best_macro_f1=best, **row)
            if epoch-best_epoch >= PARAMS['patience']: break
        if best_state is None: raise RuntimeError('No complete epoch finished within the frozen fit budget.')
        model.load_state_dict(best_state); model.eval()
        bundle = EmbeddedTabMBundle(model, prep, active, schema['features'], metadata=dict(
            study=STUDY, outer=role, variant=variant, plan_sha256=sha256(PLAN), native_tabm_commit=COMMIT,
            torch_threads=4, selection='outer development screen', official_test_used=False))
        model_path = folder / 'model.joblib'; joblib.dump(bundle, model_path, compress=3)
        fitted = dict(status='complete', outer=role, variant=variant, train_rows=len(train), validation_rows=len(val),
                      selected_epoch=best_epoch, completed_epochs=len(history), epoch_metric_evaluations=len(history),
                      selected_macro_f1=best, history=history, budget_exhausted=budget_exhausted,
                      train_seconds=time.perf_counter()-started, numeric_features=len(active),
                      training_contract_sha256=sha256(folder / 'training_contract.npz'),
                      model_path=str(model_path), model_sha256=sha256(model_path),
                      plan_sha256=sha256(PLAN), finished_at=now())
        write_json(folder / 'fit.json', fitted)
        write_json(marker, dict(status='complete', finished_at=now(), plan_sha256=sha256(PLAN)))
        return fitted
    except Exception as error:
        write_json(marker, dict(status='failed', error=repr(error), finished_at=now(), plan_sha256=sha256(PLAN)))
        raise


def summarize(records):
    by_key = {(r['evaluation'], r['variant'], r['neural_weight']): r for r in records}
    eligible = []
    for variant in ['quantile', 'tree']:
        for weight in MIXES:
            checks = []
            for role in ROLES:
                candidate, control = [by_key[(role, v, weight)] for v in [variant, 'none']]
                checks += [candidate['metrics']['macro_f1'] >= control['metrics']['macro_f1']+.001,
                           weak_f1(candidate['metrics']) >= weak_f1(control['metrics'])+.01,
                           candidate['metrics']['macro_f1'] >= (.701122110236969 if role == 'validation' else .5688788218057896)]
            if all(checks): eligible.append(dict(variant=variant, neural_weight=weight))
    best = {role: max((r for r in records if r['evaluation'] == role), key=lambda r:r['metrics']['macro_f1']) for role in ROLES}
    return dict(status='complete', study=STUDY, development_recipes=len(records), new_scientific_model_fits=6,
                run_ids=[r['id'] for r in records],
                best_by_role={role: dict(id=r['id'], macro_f1=r['metrics']['macro_f1'], weak_mean_f1=weak_f1(r['metrics'])) for role,r in best.items()},
                eligible_candidates=eligible, eligible_for_robustness_confirmation=bool(eligible),
                freeze_eligible=False, new_official_test_evaluations=0, sota_claim_allowed=False, plan_sha256=sha256(PLAN))


def run():
    prevent_test_files(); ensure_dirs(); torch.set_num_threads(PARAMS['torch_threads'])
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    plan = seal_plan()
    records = []
    for role in ROLES:
        train, val, schema = load_development(role)
        ref = reference(role)
        assert plan['references'][role]['model_sha256'] == ref['model_sha256']
        saved = pd.read_parquet(resolve_record_path(ref['prediction_path']))
        np.testing.assert_array_equal(saved.source_id, val.id)
        truth = val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(saved.truth, truth)
        base = saved[['p_'+c for c in CLASSES]].to_numpy()
        for variant in VARIANTS:
            progress('preparing_native_tabm', outer=role, variant=variant, completed_recipes=len(records), maximum_recipes=24)
            fitted = fit(role, variant, train, val, schema)
            source = joblib.load(fitted['model_path']); neural = source.predict_proba(val)
            for weight in MIXES:
                identity = f'tabm_embedding_focus-v1-{role}-{variant}-w{weight}-42'
                path = ARTIFACTS / 'runs' / identity / 'run.json'
                old = read_json(path)
                if old:
                    assert old['status'] == 'complete' and old['plan_sha256'] == sha256(PLAN)
                    for category in ['model', 'prediction']: assert sha256(old[category+'_path']) == old[category+'_sha256']
                    records.append(old); continue
                probability = (1-weight)*base+weight*neural
                bundle = source if weight == 1 else EmbeddedTabMBlend(ref['model_path'], ref['model_sha256'],
                    fitted['model_path'], fitted['model_sha256'], weight, schema['features'])
                model_path = ARTIFACTS / 'models' / (identity+'.joblib')
                joblib.dump(bundle, model_path, compress=3)
                # Contract check before accepting the record; full replay is a separate auditor.
                np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:65].drop(columns=['attack_cat','label'], errors='ignore')),
                                           probability[:65], rtol=2e-6, atol=2e-7)
                predicted = pd.DataFrame(dict(source_id=val.id.to_numpy(), truth=truth,
                    prediction=probability.argmax(1), confidence=probability.max(1)))
                for i,c in enumerate(CLASSES): predicted['p_'+c] = probability[:,i]
                pred_path = ARTIFACTS / 'predictions' / (identity+'.parquet')
                predicted.to_parquet(pred_path, index=False)
                record = dict(id=identity, model='tabm_numerical_embedding', study=STUDY, status='complete', seed=42,
                    evaluation=role, variant=variant, neural_weight=weight, metrics=evaluate(truth, probability, CLASSES),
                    train_rows=len(train), evaluation_rows=len(val), raw_feature_count=len(schema['features']),
                    feature_count=len(schema['features']), params=PARAMS,
                    train_seconds=fitted['train_seconds'], fit_record_path=str(FOLDER/role/variant/'fit.json'),
                    model_path=str(model_path), model_sha256=sha256(model_path),
                    prediction_path=str(pred_path), prediction_sha256=sha256(pred_path), plan_sha256=sha256(PLAN),
                    official_test_opened_in_this_campaign=False, new_official_test_evaluations=0,
                    sota_status='not_verified', finished_at=now())
                write_json(path, record); records.append(record)
                progress('recipe_complete', outer=role, variant=variant, neural_weight=weight,
                         completed_recipes=len(records), maximum_recipes=24, macro_f1=record['metrics']['macro_f1'])
    result = summarize(records)
    write_json(RESEARCH / (NAME+'_development.json'), result)
    progress('complete', **{k:v for k,v in result.items() if k!='status'})
    return result

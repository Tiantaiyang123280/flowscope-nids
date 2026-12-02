"""Finite weighted TabM weak-class screen on official-training development rows."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from .data import CLASSES, load_development
from .modeling import load_bundle
from .neural import train_tabm, DEFAULTS, COMMIT
from .metrics import evaluate
from .paths import ARTIFACTS, RESEARCH, DATA, resolve_record_path
from .io import read_json, write_json, sha256

PLAN = RESEARCH / 'tabm_weight_focus_plan.json'
POWERS = [.25, .5]
BLENDS = [.05, .1, .2]
WEAK = ['Analysis', 'Backdoor', 'DoS', 'Fuzzers']
REFERENCE = 'nonlinear_seed_focus-v1-validation-stack-2026'
STUDY = 'unsw-tabm-weight-focus-v1'


@dataclass
class WeightedTabMBlend:
    base_path: str
    base_sha256: str
    neural_path: str
    neural_sha256: str
    neural_weight: float
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, frame):
        bp, npth = resolve_record_path(self.base_path), resolve_record_path(self.neural_path)
        if sha256(bp) != self.base_sha256 or sha256(npth) != self.neural_sha256:
            raise ValueError('TabM融合组件校验不一致')
        base = load_bundle(bp).predict_proba(frame)
        neural = load_bundle(npth).predict_proba(frame)
        return (1-self.neural_weight)*base+self.neural_weight*neural


def progress(status, **values):
    write_json(RESEARCH / 'tabm_weight_focus_progress.json', {'status': status, 'new_official_test_evaluations': 0, **values})
    print(status, values, flush=True)


def weak_f1(metrics):
    return float(np.mean([r['f1'] for r in metrics['per_class'] if r['class'] in WEAK]))


def run():
    reference_path = ARTIFACTS / 'runs' / REFERENCE / 'run.json'
    reference = read_json(reference_path)
    assert reference['evaluation'] == 'validation' and reference['status'] == 'complete'
    assert sha256(reference['model_path']) == reference['model_sha256'] and sha256(reference['prediction_path']) == reference['prediction_sha256']
    plan = {'study': STUDY, 'benchmark': 'UNSW-NB15 official175341/82332ten-class', 'evaluation': 'development_validation', 'seed': 42,
            'source_commit': COMMIT, 'parameters': DEFAULTS, 'weight_powers': POWERS, 'neural_blend_weights': BLENDS,
            'training_loss_weights': '(N/(10*class_count))**power,normalizedbymeantraining-sampleweight;countsfromdevelopmenttrainingonly.',
            'rows': 'Existingfixed80/20developmentrowsinsideofficialtraining;officialtestneveropened.',
            'maximum_new_model_fits': 2, 'maximum_development_recipes': 8, 'weak_classes': WEAK,
            'reference': REFERENCE, 'reference_record_sha256': sha256(reference_path), 'reference_prediction_sha256': reference['prediction_sha256'],
            'preprocessing': 'ExistingpinnedTabMtraining-onlymedian/QuantileTransformer andtrain-onlycategoricalvocabulary. Nochanges toolderTabMcheckpoints.',
            'selection': 'TwostandaloneweightedTabMmodels and6fixedprobabilityblends withonealreadyverifiedreference. HighestMacro-F1thenweak-classmeanF1. Eligibleforseparatelyregisteredrobustnessconfirmation onlyifMacro-F1>=reference+.001 andweakmeanF1>=reference+.01.',
            'test_rule': 'Noofficialtest evaluation,automaticpromotionorfinalfreeze. Existing46officialtestrecordsremainunchanged;no boostingsearchbudgetreset.',
            'split_sha256': sha256(DATA / 'processed/unsw-nb15/development_split.npz'), 'source_sha256': sha256(Path(__file__)),
            'dependencies_sha256': {n: sha256(Path(__file__).with_name(n)) for n in ['neural.py', 'data.py', 'modeling.py', 'metrics.py']},
            'resource_budget': 'CPU4threads,22GiBprocess-tree;max1800secondsperTabMfit;totalcampaign75minutes.',
            'new_official_test_evaluations': 0, 'sota_claim_allowed': False, 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN); assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at')
    else: write_json(PLAN, plan)
    train, val, schema = load_development('validation')
    b = pd.read_parquet(reference['prediction_path'])
    np.testing.assert_array_equal(b.source_id, val.id)
    target = val.attack_cat.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    np.testing.assert_array_equal(b.truth, target)
    columns = ['p_'+c for c in CLASSES]
    base = b[columns].to_numpy()
    records = []
    for power in POWERS:
        tag = str(power).replace('.', 'p')
        identity = f'tabm_weight_focus-v1-validation-source-w{tag}-42'
        path = ARTIFACTS / 'runs' / identity / 'run.json'
        source = read_json(path)
        if source and source.get('status') == 'complete':
            assert source['plan_sha256'] == sha256(PLAN) and sha256(source['model_path']) == source['model_sha256'] and sha256(source['prediction_path']) == source['prediction_sha256']
        else:
            progress('training_weighted_tabm', run_id=identity, weight_power=power, completed_recipes=len(records), maximum_fits=2)
            source = train_tabm(seed=42, engineered=False, params={}, run_id=identity, evaluation='validation', weight_power=power)
            source.update(study=STUDY, plan_sha256=sha256(PLAN), prediction_sha256=sha256(source['prediction_path']),
                          official_test_opened_in_this_campaign=False, development_role='weighted_tabm_source')
            write_json(path, source)
        records.append(source)
        p = pd.read_parquet(source['prediction_path']); np.testing.assert_array_equal(p.source_id, val.id); np.testing.assert_array_equal(p.truth, target)
        neural = p[columns].to_numpy()
        for weight in BLENDS:
            identity = f'tabm_weight_focus-v1-validation-w{tag}-blend{weight}-42'
            path = ARTIFACTS / 'runs' / identity / 'run.json'; path.parent.mkdir(parents=True, exist_ok=True)
            old = read_json(path)
            if old and old.get('status') == 'complete':
                assert old['plan_sha256'] == sha256(PLAN) and sha256(old['model_path']) == old['model_sha256'] and sha256(old['prediction_path']) == old['prediction_sha256']
                records.append(old); continue
            probabilities = (1-weight)*base+weight*neural
            bundle = WeightedTabMBlend(reference['model_path'], reference['model_sha256'], source['model_path'], source['model_sha256'], weight, schema['features'])
            bundle.metadata = {'run_id': identity, 'study': STUDY, 'plan_sha256': sha256(PLAN), 'weight_power': power, 'evaluation': 'validation'}
            model_path = ARTIFACTS / 'models' / (identity+'.joblib'); joblib.dump(bundle, model_path, compress=3)
            # Boundary contract: cold inference on a real subset agrees with the saved probability recipe.
            np.testing.assert_allclose(joblib.load(model_path).predict_proba(val.iloc[:64]), probabilities[:64], atol=2e-7, rtol=1e-6)
            prediction_path = ARTIFACTS / 'predictions' / (identity+'.parquet')
            frame = pd.DataFrame({'source_id': val.id.to_numpy(), 'truth': target, 'prediction': probabilities.argmax(axis=1), 'confidence': probabilities.max(axis=1)})
            for j, c in enumerate(CLASSES): frame['p_'+c] = probabilities[:, j]
            frame.to_parquet(prediction_path, index=False)
            record = {'id': identity, 'model': 'weighted_tabm_blend', 'study': STUDY, 'seed': 42, 'status': 'complete', 'evaluation': 'validation',
                      'weight_power': power, 'neural_weight': weight, 'metrics': evaluate(target, probabilities, CLASSES), 'train_rows': len(train),
                      'evaluation_rows': len(val), 'raw_feature_count': len(schema['features']), 'feature_count': len(schema['features']),
                      'model_path': str(model_path), 'model_sha256': sha256(model_path), 'prediction_path': str(prediction_path), 'prediction_sha256': sha256(prediction_path),
                      'plan_sha256': sha256(PLAN), 'official_test_opened_in_this_campaign': False, 'new_official_test_evaluations': 0,
                      'sota_status': 'not_verified', 'finished_at': datetime.now(timezone.utc).isoformat()}
            write_json(path, record); records.append(record)
            print(identity, record['metrics']['macro_f1'], weak_f1(record['metrics']), flush=True)
    assert len(records) == 8
    best = max(records, key=lambda r: (r['metrics']['macro_f1'], weak_f1(r['metrics'])))
    result = {'status': 'complete', 'study': STUDY, 'development_recipes': 8, 'new_scientific_model_fits': 2, 'run_ids': [r['id'] for r in records],
              'reference_id': REFERENCE, 'reference_macro_f1': reference['metrics']['macro_f1'], 'best_id': best['id'], 'best_macro_f1': best['metrics']['macro_f1'],
              'weak_mean_f1_gain': weak_f1(best['metrics'])-weak_f1(reference['metrics']),
              'eligible_for_robustness_confirmation': bool(best['metrics']['macro_f1'] >= reference['metrics']['macro_f1']+.001 and weak_f1(best['metrics']) >= weak_f1(reference['metrics'])+.01),
              'freeze_eligible': False, 'plan_sha256': sha256(PLAN), 'new_official_test_evaluations': 0, 'sota_claim_allowed': False}
    write_json(RESEARCH / 'tabm_weight_focus_development.json', result)
    progress('complete', **{k: v for k, v in result.items() if k != 'status'})
    return result


if __name__ == '__main__': run()

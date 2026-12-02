"""Train conditional specialists on the reconstructed CIC-IDS2017 training rows."""
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from . import cic_author_baseline as baseline
from .io import read_json, sha256, write_json
from .metrics import evaluate
from .paths import RESEARCH


DESIGN = RESEARCH/'cic_rare_specialists_20261127_design.json'
INPUT_FREEZE = RESEARCH/'cic_rare_specialists_20261127_inputs.json'
OUTPUT = baseline.OUTPUT.parent/'rare-specialist-validation'
RESULT = RESEARCH/'cic_rare_specialists_20261127_development.json'
PROGRESS = RESEARCH/'cic_rare_specialists_20261127_progress.json'
BASE = RESEARCH/'cic_author_vote_validation_20261126.json'
BASE_PROOF = RESEARCH/'cic_author_vote_independent_validation_20261126.json'

WEB = ('Web Attack Brute Force', 'Web Attack XSS', 'Web Attack Sql Injection')
BOT = ('BENIGN', 'Bot')
GROUPS = {'web':WEB, 'bot':BOT}
CASES = {'web_only':('web',), 'bot_only':('bot',), 'both':('web','bot')}
PARAMETERS = dict(n_estimators=192, min_samples_leaf=2, max_features=.75, class_weight='balanced', n_jobs=4, random_state=42)
GATES = dict(macro_gain_min=.002, weak_mean_gain_min=.004, normal_fpr_increase_max=.0002, max_individual_weak_f1_decrease=.03)


def declare():
    if DESIGN.exists():
        record = read_json(DESIGN)
        assert record['source_sha256'] == sha256(Path(__file__))
        return record
    assert not BASE.exists(), 'Declare before seeing the rebuilt baseline validation scores.'
    record = dict(study='cic2017-rare-specialists-v1', declared_at=baseline.now(), source_sha256=sha256(Path(__file__)),
                   baseline_source_sha256=sha256(Path(baseline.__file__)), groups=GROUPS, cases=CASES, estimator='ExtraTreesClassifier', parameters=PARAMETERS,
                   train_sampling='Web uses all three web classes. Bot uses all Bot plus up to 20x BENIGN. Half the negatives are sampled from training-only protocol/destination-port combinations present in Bot, rest uniformly from remaining BENIGN.',
                   combination='Preserve each group total probability. Mix 50% baseline conditionals and 50% specialist conditionals. Bot reweighting is limited to baseline predicted BENIGN or Bot and conditional Bot score >= .05, or an existing Bot prediction. Other classes keep their probabilities.',
                   gates=GATES, eligible_only_for_separate_confirmation=True, new_official_test_evaluations=0,
                   budget='Two fixed ExtraTrees fits, four CPU threads, 22 GiB process-tree ceiling, two hour maximum. Baseline and three fixed validation outcomes. No automatic test scoring.')
    write_json(DESIGN, record)
    return record


def bot_training_rows(x, y, normal, bot, context, rng):
    positive = np.flatnonzero(y == bot)
    negative = np.flatnonzero(y == normal)
    assert positive.size and negative.size
    target = min(len(negative), 20*len(positive))
    keys = x[:, context]
    key_dtype = np.dtype([('protocol','<f8'),('destination','<f8')])
    as_pairs = np.ascontiguousarray(keys, dtype=np.float64).view(key_dtype).ravel()
    matches = negative[np.isin(as_pairs[negative], np.unique(as_pairs[positive]))]
    hard_count = min(len(matches), target//2)
    hard = rng.choice(matches, size=hard_count, replace=False)
    rest = np.setdiff1d(negative, hard, assume_unique=True)
    chosen = rng.choice(rest, size=target-hard_count, replace=False)
    return np.sort(np.concatenate((positive,hard,chosen))), int(hard_count)


def adjusted(base, conditional, selected, group):
    """Apply a conditional replacement without changing probability mass for the group."""
    result = base.copy()
    current = result[np.ix_(selected,group)]
    mass = current.sum(1,keepdims=True)
    result[np.ix_(selected,group)] = (current + conditional * mass) / 2
    return result


def bot_gate(p, normal, bot):
    group_mass = p[:,normal] + p[:,bot]
    bot_fraction = np.divide(p[:,bot], group_mass, out=np.zeros(len(p)),where=group_mass>0)
    label = p.argmax(axis=1)
    return (label == bot) | ((label == normal) & (bot_fraction >= .05))


def transform(x, preprocess):
    return preprocess['scaler'].transform(preprocess['imputer'].transform(x)).astype(np.float32)


def update(status, **details):
    import psutil
    proc = psutil.Process()
    write_json(PROGRESS,dict(status=status,pid=proc.pid,process_created_at=proc.create_time(),updated_at=baseline.now(),new_official_test_evaluations=0,**details))


def freeze_inputs():
    design = declare()
    result = read_json(BASE)
    proof = read_json(BASE_PROOF)
    plan = read_json(baseline.PLAN)
    assert result['passed'] and proof['passed'] and proof['result_sha256'] == sha256(BASE)
    assert result['plan_sha256'] == sha256(baseline.PLAN) and plan['source_sha256'] == design['baseline_source_sha256']
    assert sha256(result['preprocessor_path']) == result['preprocessor_sha256'] and sha256(result['prediction_path']) == result['prediction_sha256']
    assert sha256(plan['input_path']) == plan['input_sha256'] and sha256(plan['indices_path']) == plan['indices_sha256']
    contract = dict(design_sha256=sha256(DESIGN), baseline_plan_sha256=sha256(baseline.PLAN),baseline_result_sha256=sha256(BASE),
                    baseline_proof_sha256=sha256(BASE_PROOF),input_sha256=plan['input_sha256'],split_sha256=plan['indices_sha256'],
                    selected_split=plan['split_scheme'],expected_validation_rows=result['validation_rows'])
    if INPUT_FREEZE.exists():
        assert read_json(INPUT_FREEZE)==contract
    else:
        write_json(INPUT_FREEZE,contract)
    return plan,result


def metrics_summary(metrics, weak):
    return dict(macro_f1=metrics['macro_f1'],normal_fpr=metrics['false_positive_rate'],
                weak_f1={row['class']:row['f1'] for row in metrics['per_class'] if row['class'] in weak})


def evaluate_gate(candidate, incumbent):
    improvements = {label:value-incumbent['weak_f1'][label] for label,value in candidate['weak_f1'].items()}
    macro = candidate['macro_f1']-incumbent['macro_f1']
    mean_weak = np.mean(list(improvements.values()))
    fpr = candidate['normal_fpr']-incumbent['normal_fpr']
    passed = macro >= GATES['macro_gain_min'] and mean_weak >= GATES['weak_mean_gain_min'] and fpr <= GATES['normal_fpr_increase_max'] and min(improvements.values()) >= -GATES['max_individual_weak_f1_decrease']
    return dict(macro_f1_delta=macro,weak_mean_f1_delta=float(mean_weak),normal_fpr_delta=fpr,weak_f1_delta=improvements,eligible_for_confirmation=bool(passed))


def run():
    if RESULT.exists():
        result=read_json(RESULT)
        assert result['passed'] and result['input_freeze_sha256']==sha256(INPUT_FREEZE)
        return
    update('verifying_baseline')
    plan, reference = freeze_inputs()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    classes=plan['classes']
    ids={name:np.array([classes.index(label) for label in group]) for name,group in GROUPS.items()}
    weak=set(WEB)|{'Bot'}
    with np.load(plan['indices_path']) as archive:
        cohort={role:archive[role] for role in ('train','val')}
    with np.load(reference['prediction_path']) as archive:
        assert np.array_equal(archive['source_id'],cohort['val'])
        expected=archive['truth']
        p=archive['probability'].astype(np.float64)
    preprocess=joblib.load(reference['preprocessor_path'])
    update('loading_train_validation')
    with threadpool_limits(limits=4):
        buffers,_=baseline.split_arrays(plan['input_path'],plan['features'],cohort,plan['total_rows'])
        x,y=buffers['train']; val_x,truth=buffers['val']
        assert np.array_equal(truth,expected)
        context=[plan['features'].index(column) for column in ('protocol','dst_port')]
        web=np.flatnonzero(np.isin(y,ids['web']))
        bot,hard=bot_training_rows(x,y,*ids['bot'],context,np.random.default_rng(42))
        select={'web':web,'bot':bot}
        score={}; fitted={}; gates={'web':np.flatnonzero(p[:,ids['web']].sum(1)>0),'bot':np.flatnonzero(bot_gate(p,*ids['bot']))}
        for name in GROUPS:
            update('training_specialist',member=name)
            train_ids=select[name]
            model=ExtraTreesClassifier(**PARAMETERS)
            prepared=transform(x[train_ids],preprocess)
            start=time.perf_counter()
            model.fit(prepared,y[train_ids])
            elapsed=time.perf_counter()-start
            assert np.array_equal(model.classes_,ids[name])
            rows=gates[name]
            score[name]=baseline.probabilities(model,transform(val_x[rows],preprocess)) if len(rows) else np.empty((0,len(ids[name])))
            model_path=OUTPUT/(name+'.joblib')
            baseline.save_member(model_path,model)
            scored_path=OUTPUT/(name+'-development.npz')
            np.savez_compressed(scored_path,validation_ids=cohort['val'][rows],conditional=score[name],training_ids=cohort['train'][train_ids])
            fitted[name]=dict(model_path=str(model_path),model_sha256=sha256(model_path),score_path=str(scored_path),score_sha256=sha256(scored_path),
                              fit_seconds=elapsed,train_rows=len(train_ids),class_counts=np.bincount(y[train_ids],minlength=len(classes))[ids[name]].tolist(),hard_negative_rows=hard if name=='bot' else None)
    incumbent=metrics_summary(evaluate(truth,p,classes),weak)
    assert abs(incumbent['macro_f1']-reference['voting_metrics']['macro_f1'])<1e-12
    outcomes={}
    for case,names in CASES.items():
        new=p.copy()
        for name in names:
            new=adjusted(new,score[name],gates[name],ids[name])
        np.testing.assert_allclose(new.sum(1),p.sum(1),rtol=0,atol=1e-12)
        metrics=evaluate(truth,new,classes)
        pred=OUTPUT/(case+'-development.npz')
        np.savez_compressed(pred,source_id=cohort['val'],truth=truth,probability=new)
        outcomes[case]=dict(variants=names,metrics=metrics,gate=evaluate_gate(metrics_summary(metrics,weak),incumbent),
                            prediction_path=str(pred),prediction_sha256=sha256(pred))
        print(case,metrics['macro_f1'],outcomes[case]['gate'],flush=True)
    eligible=[name for name,record in outcomes.items() if record['gate']['eligible_for_confirmation']]
    record=dict(passed=True,input_freeze_sha256=sha256(INPUT_FREEZE),baseline=incumbent,models=fitted,development_outcomes=outcomes,
                eligible=eligible,finished_at=baseline.now(),new_official_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESULT,record)
    update('complete',eligible=eligible,development_recipes=len(outcomes),specialist_fits=2)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['declare','run'])
    args=parser.parse_args()
    if args.action=='declare':declare()
    else:
        try:run()
        except Exception as error:
            update('failed',error=type(error).__name__+': '+str(error))
            raise

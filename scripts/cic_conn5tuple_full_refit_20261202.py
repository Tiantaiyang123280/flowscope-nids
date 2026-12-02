"""Full-coverage XGBoost with a validation-gated U2R specialist."""

import argparse
from datetime import datetime, timezone
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from cic_published_conn5tuple_20261202 import CLASSES, MANIFEST, OUT, RECEIPT, SEEDS, published_matrix, score_matrix
from train_cic_published_conn5tuple_20261202 import OUTPUT, RARE, FIT_SEEDS, PLAN as PILOT_PLAN, input_data, measure
from flowscope.io import read_json, sha256, write_json
from flowscope.paths import RESEARCH, resolve_record_path


PLAN = RESEARCH / 'cic_conn5tuple_full_refit_20261202_plan.json'
FREEZE = RESEARCH / 'freezes/cic_conn5tuple_full_refit_20261202.json'
RESULT = RESEARCH / 'cic_conn5tuple_full_refit_20261202_confirmation.json'
CUTS = [.35,.45,.55,.65,.75,.85,.90,.95,.975]
CORE = dict(n_estimators=100, max_depth=8, tree_method='hist', verbosity=0, n_jobs=5, random_state=42)


def declare():
    plan=dict(script_sha256=sha256(__file__), protocol_sha256=sha256(RECEIPT), source_data_sha256=sha256(MANIFEST),
              pilot_plan_sha256=sha256(PILOT_PLAN), split_seeds=SEEDS, tail_training_seeds=FIT_SEEDS, thresholds=CUTS,
              core=CORE, feature_permissions='Same 82 input fields. Conserve all outer training rows in the core model.',
              calibration='The pilot rare-class model uses each outer split inner training side only. A promotion threshold is selected there from its inner validation false positives and true positives without outer test metrics. The main model refits on the full outer training corpus.',
              choice='Choose most recovered positives with at most one extra false positive and precision at least two thirds. Prefer fewer errors and a higher cutoff for ties.')
    if PLAN.exists():
        assert read_json(PLAN)==plan
    else:
        write_json(PLAN,plan)


def checked_split(seed):
    entry=next(row for row in read_json(RECEIPT)['seeds'] if row['seed']==seed)
    path=resolve_record_path(entry['split_path'])
    assert sha256(path)==entry['split_sha256']
    with np.load(path) as contents:
        return contents['test']


def fit(seeds):
    declare()
    features, truth, _ = input_data()
    for seed in seeds:
        path=OUTPUT/f'full-fit-{seed}.json'
        if path.exists():
            assert read_json(path)['plan_sha256']==sha256(PLAN)
            continue
        started=perf_counter()
        test=checked_split(seed)
        kept=np.ones(len(truth),dtype=bool)
        kept[test]=False
        train=np.flatnonzero(kept)
        model=XGBClassifier(**CORE)
        with threadpool_limits(limits=5):
            model.fit(features[train],truth[train])
        destination=OUTPUT/f'full-xgboost-{seed}.json'
        model.save_model(destination)
        copy=XGBClassifier(n_jobs=5)
        copy.load_model(destination)
        check=features[train[:64]]
        np.testing.assert_array_equal(model.predict(check),copy.predict(check))
        write_json(path,dict(seed=seed,plan_sha256=sha256(PLAN),model=str(destination),model_sha256=sha256(destination),
                             fit_rows=len(train),seconds=perf_counter()-started))
        print('Full-coverage core fitted',seed,len(train),'training rows',round(perf_counter()-started,1),'s',flush=True)


def qualified_tail(pilot, test):
    path=resolve_record_path(pilot['validation_file'])
    assert sha256(path)==pilot['validation_sha256']
    with np.load(path) as result:
        assert not np.intersect1d(result['fit'],test).size and not np.intersect1d(result['validation'],test).size
        rare=result['truth']==RARE
        q=result['specialist']
    alternatives=[]
    for limit in CUTS:
        mask=q>=limit
        tp, fp=int(np.count_nonzero(mask&rare)),int(np.count_nonzero(mask&~rare))
        if fp<=1 and tp>=max(1,2*fp):
            alternatives.append((tp,-fp,limit))
    if not alternatives:
        return dict(cutoff=None, validation_added_tp=0, validation_added_fp=0)
    tp, neg_fp, limit=max(alternatives)
    return dict(cutoff=limit,validation_added_tp=tp,validation_added_fp=-neg_fp)


def freeze():
    declare()
    replay={}
    for seed in (42,45):
        author=OUT/f'author-replay-{seed}.npz'
        with np.load(author) as original:
            np.testing.assert_array_equal(original['test'],checked_split(seed))
        replay[str(seed)]=sha256(author)
    entries=[]
    for seed in SEEDS:
        core_path=OUTPUT/f'full-fit-{seed}.json'
        pilot_path=OUTPUT/f'fit-{seed}.json'
        core=read_json(core_path)
        pilot=read_json(pilot_path)
        assert core['plan_sha256']==sha256(PLAN) and pilot['plan_sha256']==sha256(PILOT_PLAN)
        assert sha256(resolve_record_path(core['model']))==core['model_sha256']
        assert [item['seed'] for item in pilot['model_refs']]==FIT_SEEDS
        for item in pilot['model_refs']:
            assert sha256(resolve_record_path(item['model']))==item['sha256']
        entries.append(dict(seed=seed,core=core,core_receipt_sha256=sha256(core_path),specialists=pilot['model_refs'],
                            pilot_sha256=sha256(pilot_path),
                            **qualified_tail(pilot,checked_split(seed))))
    spec=dict(plan_sha256=sha256(PLAN),partition_protocol_sha256=sha256(RECEIPT),author_replay_sha256=replay,
              entries=entries,comparison='Macro-F1 averaged over the ten author connection-grouped splits',
              primary='Full XGBoost with conservative inner validation promotion of U2R. Average specialist probabilities over training seeds.',
              prior_scores_created=0,new_test_evaluations_planned=10)
    if FREEZE.exists():
        assert read_json(FREEZE)['specification']==spec
    else:
        assert not RESULT.exists()
        write_json(FREEZE,dict(specification=spec,frozen_at=datetime.now(timezone.utc).isoformat()))
    print('All ten full-coverage candidates frozen',sha256(FREEZE),flush=True)


def promote(core, rare, cutoff):
    return core.copy() if cutoff is None else np.where(rare>=cutoff,RARE,core)


def evaluate():
    spec=read_json(FREEZE)['specification']
    assert spec['plan_sha256']==sha256(PLAN) and read_json(PLAN)['script_sha256']==sha256(__file__)
    assert spec['partition_protocol_sha256']==sha256(RECEIPT)
    if RESULT.exists():
        assert read_json(RESULT)['freeze_sha256']==sha256(FREEZE)
        return
    features,y,_=input_data()
    records=[]
    for entry in spec['entries']:
        seed=entry['seed']
        test=checked_split(seed)
        batch=features[test]
        truth=y[test]
        core_path=resolve_record_path(entry['core']['model'])
        assert sha256(core_path)==entry['core']['model_sha256']
        core=XGBClassifier(n_jobs=5)
        core.load_model(core_path)
        original=core.predict(batch)
        probabilities=[]
        for item in entry['specialists']:
            path=resolve_record_path(item['model'])
            assert sha256(path)==item['sha256']
            tail=joblib.load(path)['specialist']
            probabilities.append(tail.predict_proba(batch)[:,1])
        combined=np.mean(probabilities,axis=0)
        promoted=promote(original,combined,entry['cutoff'])
        individual=np.asarray([promote(original,proba,entry['cutoff']) for proba in probabilities],dtype=np.int8)
        archive=OUTPUT/f'full-test-{seed}.npz'
        np.savez_compressed(archive,source_row=test,truth=truth,prediction=promoted.astype(np.int8),
                            core_prediction=original,by_training_seed=individual,tail_probability=combined)
        scores=measure(truth,promoted)
        reference=score_matrix(published_matrix(seed))
        records.append(dict(seed=seed,metrics=scores,reference_macro_f1=reference,difference=scores['macro_f1']-reference,
                            core=measure(truth,original),by_training_seed=[measure(truth,p)['macro_f1'] for p in individual],
                            prediction=str(archive),sha256=sha256(archive),rows=len(test)))
        print('Locked test',seed,scores['macro_f1'],'reference',reference,'U2R',scores['u2r_f1'],flush=True)
    evaluation=np.array([r['metrics']['macro_f1'] for r in records])
    delta=np.array([r['difference'] for r in records])
    sample=np.random.default_rng(42).choice(delta,size=(20000,len(delta)),replace=True).mean(axis=1)
    write_json(RESULT,dict(passed=True,freeze_sha256=sha256(FREEZE),test_evaluations=len(records),
                           mean_macro_f1=float(evaluation.mean()),sample_sd=float(evaluation.std(ddof=1)),
                           reference_macro_f1=float(evaluation.mean()-delta.mean()),mean_delta=float(delta.mean()),
                           paired_seed_ci95=np.quantile(sample,[.025,.975]).tolist(),runs=records,
                           checked_at=datetime.now(timezone.utc).isoformat()))


def verify():
    spec=read_json(FREEZE)['specification']
    result=read_json(RESULT)
    assert result['freeze_sha256']==sha256(FREEZE) and len(result['runs'])==len(SEEDS)
    with np.load(OUT/'connection_groups.npz') as grouping:
        groups, labels=grouping['connection_group'],grouping['truth']
    local=np.arange(len(CLASSES))
    measured=[]
    for lock, row in zip(spec['entries'],result['runs'],strict=True):
        seed=row['seed']
        test=checked_split(seed)
        assert seed==lock['seed'] and len(test)==row['rows']
        pilot=read_json(OUTPUT/f'fit-{seed}.json')
        assert sha256(OUTPUT/f'fit-{seed}.json')==lock['pilot_sha256']
        with np.load(resolve_record_path(pilot['validation_file'])) as support:
            valid, train=support['validation'],support['fit']
        assert not np.intersect1d(groups[test],groups[np.r_[train,valid]]).size
        archive=resolve_record_path(row['prediction'])
        assert sha256(archive)==row['sha256']
        with np.load(archive) as saved:
            np.testing.assert_array_equal(test,saved['source_row'])
            truth=saved['truth']
            np.testing.assert_array_equal(labels[test],truth)
            after=saved['prediction']
            base=saved['core_prediction']
            before_reconstruction=promote(base,saved['tail_probability'],lock['cutoff'])
            np.testing.assert_array_equal(before_reconstruction,after)
            variants=[f1_score(truth,p,average='macro',labels=local) for p in saved['by_training_seed']]
        matrix=confusion_matrix(truth,after,labels=local)
        np.testing.assert_array_equal(matrix,row['metrics']['confusion'])
        author=published_matrix(seed)
        np.testing.assert_array_equal(matrix.sum(1),author.sum(1))
        author_y=np.repeat(local,author.sum(1))
        author_p=np.repeat(np.tile(local,len(local)),author.ravel())
        author_f1=f1_score(author_y,author_p,average='macro',labels=local)
        points=f1_score(truth,after,average='macro',labels=local)
        np.testing.assert_allclose([points,author_f1,*variants], [row['metrics']['macro_f1'],row['reference_macro_f1'],*row['by_training_seed']],rtol=0,atol=1e-13)
        measured.append((points,author_f1))
    model,author=np.array(measured).T
    diff=model-author
    np.testing.assert_allclose([model.mean(),author.mean(),diff.mean()],[result['mean_macro_f1'],result['reference_macro_f1'],result['mean_delta']],rtol=0,atol=1e-13)
    low_high=np.quantile(np.random.default_rng(42).choice(diff,size=(20000,len(diff)),replace=True).mean(axis=1),[.025,.975])
    np.testing.assert_allclose(low_high,result['paired_seed_ci95'],rtol=0,atol=1e-13)
    write_json(RESEARCH/'cic_conn5tuple_full_refit_20261202_validation.json',
               dict(passed=True,result_sha256=sha256(RESULT),freeze_sha256=sha256(FREEZE),
                    recomputed_metrics=len(measured),checked_training_seeds=FIT_SEEDS,
                    new_test_evaluations=0,checked_at=datetime.now(timezone.utc).isoformat()))
    print('Independently recomputed all ten results',model.mean(),author.mean(),low_high.tolist(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['fit','freeze','evaluate','verify'])
    parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=parser.parse_args()
    if args.action=='fit':
        fit(args.seeds)
    else:
        {'freeze':freeze,'evaluate':evaluate,'verify':verify}[args.action]()

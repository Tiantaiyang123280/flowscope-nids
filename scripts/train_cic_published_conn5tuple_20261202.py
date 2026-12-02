"""Train and lock a five-class model with a rare-class specialist on the public splits."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
from lightgbm import LGBMClassifier
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from cic_published_conn5tuple_20261202 import CLASSES, GROUPS, MANIFEST, OUT, RECEIPT, TABLE, SEEDS, published_matrix, score_matrix
from flowscope.io import read_json, sha256, write_json
from flowscope.paths import ARTIFACTS, RESEARCH, resolve_record_path


OUTPUT = ARTIFACTS / 'benchmarks/cic-cns2022-franco-valiente-conn5tuple-v1'
PLAN = RESEARCH / 'cic_conn5tuple_specialist_20261202_plan.json'
FREEZE = RESEARCH / 'freezes/cic_conn5tuple_specialist_20261202.json'
RESULT = RESEARCH / 'cic_conn5tuple_specialist_20261202_confirmation.json'
FIT_SEEDS = [42, 2025, 2026]
RARE = CLASSES.index('U2R')
CAP = [180000, 90000, 90000, 20000, 1000]
TAIL_CAP = [35000, 18000, 18000, 14000, 1000]
WEIGHTS = [.25,.5,.75,1.]
THRESHOLDS = [.05,.10,.20,.35,.50,.65,.80,.90]


def measure(truth, prediction):
    k = len(CLASSES)
    matrix = np.bincount(truth.astype(np.int64)*k+prediction,minlength=k*k).reshape(k,k)
    support = matrix.sum(1)+matrix.sum(0)
    per_class = np.divide(2*matrix.diagonal(),support,out=np.zeros(k),where=support>0)
    rare = matrix[RARE,RARE]
    return dict(macro_f1=float(per_class.mean()), u2r_f1=float(per_class[RARE]),
                u2r_recall=float(rare/matrix[RARE].sum()),u2r_false_positives=int(matrix[:,RARE].sum()-rare),
                confusion=matrix.tolist())


def declare():
    audit = read_json(RECEIPT)
    manifest = read_json(MANIFEST)
    assert audit['passed'] and audit['manifest_sha256'] == sha256(MANIFEST)
    assert audit['reproduced_public_class_counts'] and [row['seed'] for row in audit['seeds']]==SEEDS
    plan = dict(source_sha256=sha256(__file__),protocol_sha256=sha256(RECEIPT), manifest_sha256=sha256(MANIFEST),
                features=manifest['feature_fields'], split_seeds=SEEDS, training_seeds=FIT_SEEDS,
                core_training_caps=CAP, specialist_training_caps=TAIL_CAP, core_model='LightGBM multiclass 160 trees',
                specialist_model='ExtraTrees binary 128 trees', blend_weights=WEIGHTS, cutoffs=THRESHOLDS,
                calibration='Choose the highest five-class macro F1 over fixed U2R gating rules on one inner, connection-grouped holdout per outer split. Compare against core argmax. Inner validation accesses only the outer train side. Freeze all scores and models before opening any outer test predictions.',
                interval='Seed-paired score differences with descriptive 95% bootstrap over the ten published partitions; folds overlap.',
                reference='Compare with published ten-seed conn5tuple configuration in Table 4. Test rows reconstructed with locked author code. Per-row reference predictions were not released.')
    if PLAN.exists():
        assert read_json(PLAN)==plan
    else:
        write_json(PLAN,plan)
    return plan


def stratified_sample(truth, ids, caps, rng):
    pieces=[]
    for label, limit in enumerate(caps):
        pool=ids[truth[ids]==label]
        pieces.append(rng.choice(pool,size=min(limit,len(pool)),replace=False))
    return rng.permutation(np.concatenate(pieces))


def inner_split(outer_training, group, y, seed):
    _, inverse=np.unique(group[outer_training],return_inverse=True)
    inverse=inverse.ravel()
    group_count=int(inverse.max())+1
    rng=np.random.default_rng(seed+583)
    rare_groups=inverse[y[outer_training]==RARE]
    for _ in range(32):
        validation_groups=np.zeros(group_count,dtype=bool)
        validation_groups[rng.choice(group_count,size=round(group_count*.18),replace=False)]=True
        rare_count=validation_groups[rare_groups].sum()
        if rare_count>=8 and len(rare_groups)-rare_count>=28:
            selected=validation_groups[inverse]
            return outer_training[~selected],outer_training[selected]
    raise RuntimeError(f'Insufficient independent rare support for seed {seed}')


def input_data():
    manifest=read_json(MANIFEST)
    assert sha256(TABLE)==manifest['table_sha256'] and sha256(GROUPS)==manifest['groups_sha256']
    table=pq.read_table(TABLE,columns=manifest['feature_fields'])
    # Keep exact field permissions, with missing non-finite values mapped to zero.
    features=np.empty((len(table),len(table.column_names)),dtype=np.float32)
    for col, values in enumerate(table.columns):
        value=values.to_numpy()
        features[:,col]=np.where(np.isfinite(value),value,0.)
    with np.load(GROUPS) as rows:
        return features, rows['truth'],rows['connection_group']


def one_model(features, truth, train, fitted_seed):
    rng=np.random.default_rng(fitted_seed)
    population=stratified_sample(truth,train,CAP,rng)
    focused=stratified_sample(truth,train,TAIL_CAP,rng)
    core=LGBMClassifier(n_estimators=160, learning_rate=.15, num_leaves=47,max_depth=8,
                        max_bin=127,min_child_samples=12,verbosity=-1,n_jobs=5,random_state=fitted_seed,
                        class_weight={0:1.,1:1.,2:1.,3:1.4,4:8.})
    tail=ExtraTreesClassifier(n_estimators=128,max_features=.65,min_samples_leaf=1,n_jobs=5,
                              class_weight={0:1.,1:30.},random_state=fitted_seed)
    core.fit(features[population],truth[population])
    tail.fit(features[focused],truth[focused]==RARE)
    np.testing.assert_array_equal(core.classes_,np.arange(len(CLASSES)))
    np.testing.assert_array_equal(tail.classes_,[False,True])
    return core,tail


def postprocess(core, specialist, weight, cutoff):
    if weight is None:
        return core.argmax(1)
    rare=(1-weight)*core[:,RARE]+weight*specialist
    return np.where(rare>=cutoff,RARE,core[:,:RARE].argmax(1))


def prepare(seeds):
    plan=declare()
    audit=read_json(RECEIPT)
    home=OUTPUT
    home.mkdir(exist_ok=True,parents=True)
    features,truth,groups=input_data()
    for row in [record for record in audit['seeds'] if record['seed'] in seeds]:
        seed=row['seed']
        result=home/f'fit-{seed}.json'
        if result.exists():
            assert read_json(result)['plan_sha256']==sha256(PLAN)
            continue
        start=perf_counter()
        split=resolve_record_path(row['split_path'])
        assert sha256(split)==row['split_sha256']
        with np.load(split) as exact:
            selection=np.ones(len(truth),dtype=bool)
            selection[exact['test']]=False
        outer_train=np.flatnonzero(selection)
        fit,valid=inner_split(outer_train,groups,truth,seed)
        assert not np.intersect1d(groups[fit],groups[valid]).size
        assert selection[fit].all() and selection[valid].all()
        records, core_scores, tail_scores=[],[],[]
        for train_seed in FIT_SEEDS:
            with threadpool_limits(limits=5):
                core,tail=one_model(features,truth,fit,train_seed)
                main=core.predict_proba(features[valid])
                probabilities=tail.predict_proba(features[valid])[:,1]
            model=home/f'model-outer-{seed}-train-{train_seed}.joblib'
            joblib.dump(dict(core=core, specialist=tail, fields=plan['features'], classes=CLASSES),model,compress=2)
            restored=joblib.load(model)
            np.testing.assert_allclose(restored['core'].predict_proba(features[valid[:32]]),main[:32],rtol=0,atol=1e-14)
            core_scores.append(main)
            tail_scores.append(probabilities)
            records.append(dict(seed=train_seed,model=str(model),sha256=sha256(model)))
            print('Outer',seed,'finished train seed',train_seed,flush=True)
        core=np.mean(core_scores,axis=0)
        tail=np.mean(tail_scores,axis=0)
        cases=[dict(weight=weight,cutoff=cutoff,**measure(truth[valid],postprocess(core,tail,weight,cutoff)))
               for weight,cutoff in [(None,None),*((w,t) for w in WEIGHTS for t in THRESHOLDS)]]
        best=max(cases,key=lambda item:item['macro_f1'])
        out=home/f'validation-{seed}.npz'
        np.savez_compressed(out,fit=fit.astype(np.int32),validation=valid.astype(np.int32),truth=truth[valid],
                            core=core.astype(np.float64),specialist=tail.astype(np.float64))
        write_json(result,dict(passed=True,seed=seed,plan_sha256=sha256(PLAN),feature_fields=plan['features'],
                               outer_split_sha256=sha256(split),model_refs=records,validation_file=str(out),
                               validation_sha256=sha256(out),chosen=best,cases=cases,
                               fit_rows=len(fit),validation_rows=len(valid),seconds=perf_counter()-start))
        print('Outer',seed,'validation',best['macro_f1'],'U2R',best['u2r_f1'], 'core',cases[0]['macro_f1'],flush=True)


def freeze():
    plan=declare()
    replay=OUT/'author-replay-42.npz'
    with np.load(replay) as author, np.load(OUT/'split-42.npz') as rebuilt:
        np.testing.assert_array_equal(author['test'],rebuilt['test'])
    evidence=[]
    for seed in SEEDS:
        path=OUTPUT/f'fit-{seed}.json'
        row=read_json(path)
        assert row['passed'] and row['plan_sha256']==sha256(PLAN)
        assert [r['seed'] for r in row['model_refs']]==FIT_SEEDS
        assert sha256(resolve_record_path(row['validation_file']))==row['validation_sha256']
        evidence.append(dict(seed=seed,fit_path=str(path),sha256=sha256(path),choice=row['chosen'],models=row['model_refs']))
    spec=dict(plan_sha256=sha256(PLAN), receipt_sha256=sha256(RECEIPT),manifest_sha256=sha256(MANIFEST),
              entries=evidence,primary='mean Macro-F1 over the ten public outer partitions',
              independent_seed42_replay_sha256=sha256(replay),
              test_evaluations_planned=len(evidence), metric='Macro-F1 over five canonical classes',
              script_sha256=plan['source_sha256'])
    if FREEZE.exists():
        assert read_json(FREEZE)['specification']==spec
    else:
        assert not RESULT.exists()
        write_json(FREEZE,dict(specification=spec,frozen_at=datetime.now(timezone.utc).isoformat()))
    print('All ten outer candidates frozen',sha256(FREEZE),flush=True)


def evaluate():
    frozen=read_json(FREEZE)['specification']
    assert frozen['plan_sha256']==sha256(PLAN) and frozen['receipt_sha256']==sha256(RECEIPT)
    assert frozen['script_sha256']==sha256(__file__) and frozen['manifest_sha256']==sha256(MANIFEST)
    if RESULT.exists():
        assert read_json(RESULT)['freeze_sha256']==sha256(FREEZE)
        return
    features,truth,_=input_data()
    audit=read_json(RECEIPT)
    records=[]
    for spec, split in zip(frozen['entries'],audit['seeds'],strict=True):
        seed=spec['seed']
        assert seed==split['seed'] and sha256(spec['fit_path'])==spec['sha256']
        exact=resolve_record_path(split['split_path'])
        assert sha256(exact)==split['split_sha256']
        with np.load(exact) as role:
            test=role['test']
        assert len(test)==split['test_rows']
        batch=features[test]
        core,tail=[],[]
        for model in spec['models']:
            assert sha256(resolve_record_path(model['model']))==model['sha256']
            pair=joblib.load(resolve_record_path(model['model']))
            core.append(pair['core'].predict_proba(batch))
            tail.append(pair['specialist'].predict_proba(batch)[:,1])
        weight,cutoff=spec['choice']['weight'],spec['choice']['cutoff']
        decision=postprocess(np.mean(core,axis=0),np.mean(tail,axis=0),weight,cutoff)
        individual=[postprocess(c,t,weight,cutoff) for c,t in zip(core,tail,strict=True)]
        out=OUTPUT/f'primary-test-{seed}.npz'
        np.savez_compressed(out,source_row=test,truth=truth[test],prediction=decision.astype(np.int8),
                            by_training_seed=np.asarray(individual,dtype=np.int8))
        scores=measure(truth[test],decision)
        reference=score_matrix(published_matrix(seed))
        records.append(dict(seed=seed,metrics=scores,reference_macro_f1=reference,
                            difference=scores['macro_f1']-reference,
                            by_training_seed=[measure(truth[test],item)['macro_f1'] for item in individual],
                            prediction=str(out),sha256=sha256(out),rows=len(test)))
        print('Test',seed,scores['macro_f1'],scores['u2r_f1'],'public reference',reference,flush=True)
    values=np.array([item['metrics']['macro_f1'] for item in records])
    differences=np.array([item['difference'] for item in records])
    sample=np.random.default_rng(42).choice(differences,size=(20000,len(differences)),replace=True).mean(axis=1)
    write_json(RESULT,dict(passed=True,freeze_sha256=sha256(FREEZE), test_evaluations=len(records),
                           mean_macro_f1=float(values.mean()),sample_sd=float(values.std(ddof=1)),mean_delta=float(differences.mean()),
                           reference_macro_f1=float(values.mean()-differences.mean()),paired_seed_ci95=np.quantile(sample,[.025,.975]).tolist(),
                           runs=records, checked_at=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('action',choices=['train','freeze','evaluate'])
    arg.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    options=arg.parse_args()
    if options.action=='train':
        prepare(options.seeds)
    else:
        {'freeze':freeze,'evaluate':evaluate}[options.action]()

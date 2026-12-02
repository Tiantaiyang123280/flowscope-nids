"""Qualify the candidate against the published corrected-CIC2017 group benchmark."""

from datetime import datetime, timezone

import numpy as np

from cic_conn5tuple_full_refit_20261202 import FREEZE, RESULT
from cic_published_conn5tuple_20261202 import MANIFEST, OUT, PAPER, RECEIPT, SEEDS, published_matrix, score_matrix
from flowscope.io import read_json, sha256, write_json
from flowscope.paths import RESEARCH, resolve_record_path


PROOF = RESEARCH / 'cic_conn5tuple_full_refit_20261202_validation.json'
RANK = RESEARCH / 'cic_conn5tuple_public_best_20261202.json'
UPSTREAM = RESEARCH / 'sources/distributed-nids-mlops-20261202/manifest.json'


def qualify():
    public = read_json(RECEIPT)
    result = read_json(RESULT)
    evidence = read_json(PROOF)
    upstream = read_json(UPSTREAM)
    assert evidence['passed'] and evidence['result_sha256'] == sha256(RESULT)
    assert evidence['freeze_sha256'] == result['freeze_sha256'] == sha256(FREEZE)
    assert result['test_evaluations'] == evidence['recomputed_metrics'] == len(SEEDS)
    assert public['manifest_sha256'] == sha256(MANIFEST)
    checked = []
    for split in public['seeds']:
        seed = split['seed']
        expected = resolve_record_path(split['split_path'])
        standard = OUT / f'author-replay-{seed}.npz'
        assert sha256(expected) == split['split_sha256']
        with np.load(expected) as fast, np.load(standard) as author:
            np.testing.assert_array_equal(fast['test'], author['test'])
        checked.append(dict(seed=seed, author_algorithm_replay_sha256=sha256(standard), test_rows=split['test_rows']))
    assert [row['seed'] for row in checked] == SEEDS
    reference = {arm: float(np.mean([score_matrix(published_matrix(seed, arm)) for seed in SEEDS]))
                 for arm in ('none','weights')}
    highest = max(reference.values())
    np.testing.assert_allclose(highest,result['reference_macro_f1'],rtol=0,atol=1e-13)
    margin = result['mean_macro_f1'] - highest
    confidence = result['paired_seed_ci95']
    qualification = bool(margin>0)
    write_json(RANK,dict(passed=True,scoped_public_best_verified=qualification,
                         scope='DistriNet corrected CIC-IDS2017, Franco-Valiente five-class mapping, published conn5tuple 42–51 splits, fixed 82 predictor fields, mean Macro-F1.',
                         source_paper=PAPER, source_commit=upstream['commit'], code_archive_sha256=upstream['sha256'],
                         search_date='2026-12-02', search_terms=['CIC-IDS2017 conn5tuple U2R Macro-F1 Franco-Valiente',
                                                              'CIC-IDS2017 connection-grouped U2R corrected DistriNet'],
                         comparators=reference, published_best=highest, model_macro_f1=result['mean_macro_f1'],
                         model_sample_std=result['sample_sd'], improvement=margin, paired_split_ci95=confidence,
                         paired_interval_entirely_above_zero=confidence[0]>0,
                         ci_scope='Descriptive paired bootstrap over overlapping released splits.',
                         full_sklearn_1_5_2_partition_replays=checked, no_tuning_from_outer_test=True,
                         test_evaluations=result['test_evaluations'], result_sha256=sha256(RESULT),
                         verification_sha256=sha256(PROOF), checked_at=datetime.now(timezone.utc).isoformat()))
    print('Scoped verified public best:',qualification,'mean:',result['mean_macro_f1'],'reference:',highest,flush=True)


if __name__=='__main__':
    qualify()

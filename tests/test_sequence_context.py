import numpy as np
from flowscope.sequence_context import sequence_features,training_features


def probabilities(seed=42,rows=100):
    p=np.random.default_rng(seed).dirichlet(np.ones(10),size=(rows,3))
    return np.log(p).reshape(rows,30).astype(np.float32)


def test_future_rows_cannot_change_causal_prefix():
    original=probabilities();modified=original.copy();modified[50:]=probabilities(2026,50)
    np.testing.assert_array_equal(sequence_features(original,True)[:50],sequence_features(modified,True)[:50])
    np.testing.assert_allclose(sequence_features(original,True)[0,30:],np.log(.1),rtol=0,atol=1e-7)
    np.testing.assert_allclose(sequence_features(original,True)[1,30:],original[0],rtol=0,atol=1e-6)


def test_context_cannot_cross_oof_fold_boundary():
    original=probabilities();modified=original.copy();fold=np.arange(100)%3
    modified[fold!=0]=probabilities(2025,int((fold!=0).sum()))
    ids=np.arange(100)[::-1]
    a=training_features(original,ids,fold,True);b=training_features(modified,ids,fold,True)
    np.testing.assert_array_equal(a[fold==0],b[fold==0])
    # Restoring arbitrary input order by source ID reproduces the same fold sequences.
    order=np.random.default_rng(10).permutation(100)
    reordered=training_features(original[order],ids[order],fold[order],True)
    np.testing.assert_array_equal(reordered,a[order])

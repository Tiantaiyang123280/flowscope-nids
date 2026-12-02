import numpy as np
import pandas as pd
from flowscope.signature_posterior import SignatureIndex
from flowscope.data import CLASSES


def test_signature_lookup_uses_training_labels_and_verifies_values_and_missing():
    train = pd.DataFrame({'x': [1., 1., 2., 2., np.nan, np.nan],
        'proto': ['tcp'] * 6, 'attack_cat': ['Analysis', 'DoS', 'Normal', 'Normal', 'Backdoor', 'Backdoor'],
        'id': [100, 200, 300, 400, 500, 600]})
    # This campaign's contract has positive training support for all ten classes.
    others = [c for c in CLASSES if c not in set(train.attack_cat)]
    train = pd.concat([train, pd.DataFrame({'x': np.arange(10, 10 + len(others), dtype=float),
        'proto': ['udp'] * len(others), 'attack_cat': others, 'id': np.arange(len(others))})], ignore_index=True)
    index = SignatureIndex.fit(train, ['x', 'proto'])
    query = pd.DataFrame({'x': [1., 2., 3., np.nan], 'proto': ['tcp'] * 4, 'id': [999] * 4})
    p, hit = index.query(query, 2, .5)
    np.testing.assert_array_equal(hit, [True, False, False, True])
    np.testing.assert_allclose(p[hit].sum(axis=1), 1)
    # Mimic a query hash collision by modifying stored values after building its key.
    index.feature_rows.loc[index.feature_rows.x == 1, 'x'] = 1.5
    _, after = index.query(query, 2, .5)
    np.testing.assert_array_equal(after, [False, False, False, True])


def test_signature_minimum_support_and_batch_invariance():
    train = pd.DataFrame({'x': [1., 1., 2.], 'attack_cat': ['Analysis', 'DoS', 'Normal']})
    index = SignatureIndex.fit(train, ['x'])
    full, hit = index.query(train, 2, 0)
    single, one = index.query(train.iloc[[0]], 2, 0)
    np.testing.assert_array_equal(full[[0]], single)
    np.testing.assert_array_equal(hit[[0]], one)
    assert not index.query(train, 5, 0)[1].any()

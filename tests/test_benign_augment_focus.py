import numpy as np
from flowscope.benign_augment_focus import fixed_class_mass_weights


def test_normal_copy_keeps_each_original_class_loss_mass_and_attack_weights():
    y = np.repeat(np.arange(10), np.arange(1, 11))
    base = fixed_class_mass_weights(y, 0)
    weighted = fixed_class_mass_weights(y, 1)
    assert weighted[0] == weighted[-1] == base[0] / 2
    np.testing.assert_array_equal(weighted[1:len(y)], base[1:])
    np.testing.assert_allclose(weighted.sum(), base.sum())

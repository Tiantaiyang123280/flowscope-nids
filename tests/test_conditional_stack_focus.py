import numpy as np
from flowscope.conditional_stack_focus import conditional,GROUP


def test_only_confused_attack_allocation_changes():
    rng=np.random.default_rng(9);p=rng.dirichlet(np.ones(10),size=20);q=rng.dirichlet(np.ones(10),size=20)
    out=conditional(p,q,.5);others=[c for c in range(10) if c not in GROUP]
    np.testing.assert_array_equal(out[:,others],p[:,others])
    np.testing.assert_allclose(out[:,GROUP].sum(axis=1),p[:,GROUP].sum(axis=1),atol=1e-15)
    np.testing.assert_allclose(out.sum(axis=1),1,atol=1e-15)
    np.testing.assert_allclose(conditional(p,q*100,.5),out,atol=1e-15)
    np.testing.assert_array_equal(conditional(p,q,0),p)

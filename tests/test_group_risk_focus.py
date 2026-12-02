import numpy as np
from flowscope.group_risk_focus import robust_loss,training_blocks


def test_robust_gradient_and_diagonal_match_finite_differences():
    rng=np.random.default_rng(7);raw=rng.normal(size=(18,3));y=np.repeat(np.arange(3),6);weights=np.repeat([.7,1.2,1.8],6)
    groups=training_blocks(np.arange(18),y);step=1e-5
    for strength in [0.,1.]:
        _,gradient,curvature=robust_loss(raw,y,weights,groups,strength)
        for row,column in [(0,0),(4,2),(9,1),(17,0)]:
            plus=raw.copy();minus=raw.copy();plus[row,column]+=step;minus[row,column]-=step
            lp,gp,_=robust_loss(plus,y,weights,groups,strength);lm,gm,_=robust_loss(minus,y,weights,groups,strength)
            np.testing.assert_allclose((lp-lm)/(2*step)*len(y),gradient[row,column],rtol=2e-5,atol=1e-7)
            np.testing.assert_allclose((gp[row,column]-gm[row,column])/(2*step)*2,curvature[row,column],rtol=2e-5,atol=1e-7)
        np.testing.assert_allclose(gradient.sum(axis=1),0,atol=1e-12)
        assert np.isfinite(curvature).all() and (curvature>0).all()

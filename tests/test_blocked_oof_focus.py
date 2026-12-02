import numpy as np
import pandas as pd
from flowscope.blocked_oof_focus import purged_class_blocks,worst_block_affine_fit
from flowscope.data import CLASSES
from flowscope.ensembles import macro_fast


def test_purged_class_blocks_exclude_feature_duplicates_and_cover_each_held_row_once():
    records=[]
    for c,label in enumerate(CLASSES):
        for i in range(9):records.append({'x':100*c+(1 if i==4 else i),'attack_cat':label})
    frame=pd.DataFrame(records);folds,block,groups=purged_class_blocks(frame,['x'])
    np.testing.assert_array_equal(np.sort(np.concatenate([h for _,h in folds])),np.arange(len(frame)))
    assert any(len(f)+len(h)<len(frame) for f,h in folds)
    for fit,hold in folds:
        assert not np.intersect1d(groups[fit],groups[hold]).size
        assert frame.iloc[fit].attack_cat.nunique()==10
        assert frame.iloc[hold].attack_cat.nunique()==10


def test_worst_block_affine_updates_do_not_reduce_training_worst_block_score():
    rng=np.random.default_rng(42);y=np.tile(np.arange(10),30);blocks=np.repeat(np.arange(3),100)
    p=rng.dirichlet(np.ones(10),size=len(y));p[np.arange(len(y)),y]+=.2;p/=p.sum(axis=1,keepdims=True)
    a,b,details=worst_block_affine_fit(y,p,blocks,max_iterations=3)
    initial=min(macro_fast(y[blocks==i],p[blocks==i].argmax(axis=1)) for i in range(3))
    actual=(p*a+b).argmax(axis=1)
    assert min(macro_fast(y[blocks==i],actual[blocks==i]) for i in range(3))>=initial-1e-7
    np.testing.assert_array_equal(actual[:17],(p[:17]*a+b).argmax(axis=1))

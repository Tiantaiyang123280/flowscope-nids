import numpy as np
import pandas as pd
from flowscope.consensus_focus import training_reliability


def test_reliability_uses_training_group_label_counts_and_keeps_tied_modes():
    frame=pd.DataFrame({'x':[1,1,1,2,3,3], 'attack_cat':['DoS','DoS','Backdoor','Analysis','Analysis','Backdoor']})
    relative,mode=training_reliability(frame,['x'])
    np.testing.assert_array_equal(relative,[1,1,.5,1,1,1])
    np.testing.assert_array_equal(mode,[1,1,0,1,1,1])

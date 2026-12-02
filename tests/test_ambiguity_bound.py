from itertools import product
import numpy as np
from sklearn.metrics import f1_score
from flowscope.ambiguity import independent_f1_bounds


def test_relaxed_bound_covers_all_deterministic_group_classifiers():
    counts=np.array([[3,1,0],[0,2,1],[1,0,2]])
    truth=[];group_ids=[]
    for g,row in enumerate(counts):
        for c,n in enumerate(row):truth.extend([c]*n);group_ids.extend([g]*n)
    relaxed=np.mean(independent_f1_bounds(counts))
    achievable=max(f1_score(truth,np.array(labels)[group_ids],labels=[0,1,2],average='macro',zero_division=0) for labels in product(range(3),repeat=len(counts)))
    assert achievable<=relaxed+1e-12
    for c,bound in enumerate(independent_f1_bounds(counts)):
        brute=max(f1_score(np.array(truth)==c,np.array(labels)[group_ids],zero_division=0) for labels in product([0,1],repeat=len(counts)))
        assert abs(bound-brute)<1e-12

"""Efficient equivalent of the published scikit-learn 1.5.2 grouped split."""

from math import sqrt

import numpy as np


def assign_folds(class_counts, groups_by_variance, label_totals, n_splits):
    folds = np.zeros((n_splits, class_counts.shape[1]), dtype=np.float64)
    fold_of = np.empty(len(class_counts), dtype=np.int8)
    for group in groups_by_variance:
        counts = class_counts[group]
        best_fold = 0
        smallest = np.inf
        least_samples = np.inf
        for fold in range(n_splits):
            evaluation = 0.
            samples = 0.
            for label in range(class_counts.shape[1]):
                samples += folds[fold, label]
                mean = 0.
                for other in range(n_splits):
                    addition = counts[label] if other == fold else 0.
                    mean += (folds[other, label] + addition) / label_totals[label]
                mean /= n_splits
                variance = 0.
                for other in range(n_splits):
                    addition = counts[label] if other == fold else 0.
                    diff = (folds[other, label] + addition) / label_totals[label] - mean
                    variance += diff * diff
                evaluation += sqrt(variance/n_splits)
            evaluation /= class_counts.shape[1]
            tied = abs(evaluation-smallest) <= 1e-8+1e-5*abs(smallest)
            if evaluation < smallest or (tied and samples < least_samples):
                smallest = evaluation
                least_samples = samples
                best_fold = fold
        for label in range(class_counts.shape[1]):
            folds[best_fold, label] += counts[label]
        fold_of[group] = best_fold
    return fold_of


def first_fold(labels, groups, seed, names):
    from numba import njit

    encoding = np.argsort(np.argsort(names))
    classes = encoding[labels]
    size = len(names)
    group_values, inverse = np.unique(groups, return_inverse=True)
    inverse = inverse.ravel()
    counts = np.bincount(inverse*size+classes,minlength=len(group_values)*size).reshape(-1,size).astype(np.float64)
    totals = np.bincount(classes, minlength=size).astype(np.float64)
    if (totals == 0).any():
        raise ValueError('Published partition requires all five classes')
    # The author's pinned release shuffles group counts before sorting but keeps
    # the original group indexes for the assignment. Preserve this behavior.
    np.random.RandomState(seed).shuffle(counts)
    order = np.argsort(-np.std(counts,axis=1),kind='stable')
    compiled = njit(cache=True)(assign_folds)
    assigned = compiled(counts,order,totals,5)
    return np.flatnonzero(assigned[inverse]==0)

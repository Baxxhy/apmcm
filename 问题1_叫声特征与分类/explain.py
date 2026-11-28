"""Exact interventional SHAP and fold-trained marginal replacements for Elastic Net."""
from math import comb
import numpy as np

from call_features import CLASSES, FEATURES


def explain_fold(predict, training, test, truth):
    # v(S) averages against complete background rows drawn exclusively from this
    # outer training fold. Absent features retain their within-row association.
    n, p = test.shape
    background = len(training)
    values = np.empty((2**p, n, len(CLASSES)))
    for subset in range(2**p):
        hybrid = np.broadcast_to(training, (n,background,p)).copy()
        selected = np.array([bool(subset & (1 << j)) for j in range(p)])
        hybrid[:,:,selected] = test[:,None,selected]
        values[subset] = predict(hybrid.reshape(-1,p)).reshape(n,background,-1).mean(axis=1)
    phi = np.zeros((n,p,len(CLASSES)))
    for subset in range(2**p - 1):
        size = subset.bit_count()
        for j in range(p):
            if not subset & (1 << j):
                phi[:,j,:] += (values[subset | (1 << j)] - values[subset]) / (p*comb(p-1,size))
    error = np.max(np.abs(phi.sum(axis=1) + values[0] - values[-1]))
    if error > 1e-9:
        raise ValueError(f"SHAP additivity failed: {error}")
    baseline = -np.log(values[-1,np.arange(n),truth].clip(1e-15,1))
    impacts = np.empty((n,p))
    for j in range(p):
        # Exact averaging over fold training values gives expected loss under an
        # independent permutation donor, also defined on singleton test dates.
        replaced = np.broadcast_to(test[:,None,:],(n,background,p)).copy()
        replaced[:,:,j] = training[None,:,j]
        pr = predict(replaced.reshape(-1,p)).reshape(n,background,-1)
        individual_loss = np.array([-np.log(pr[i,:,c].clip(1e-15,1)).mean() for i,c in enumerate(truth)])
        impacts[:,j] = individual_loss - baseline
    return phi, impacts, values[0], error

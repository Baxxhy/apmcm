"""Paired predictive probabilities for a new group and new natural playback tracks."""
from itertools import product

import numpy as np
from scipy.special import expit

CONTEXTS = ("commuting", "searching", "after")
CALLS = ("flat", "mod", "tv")
STIMULI = ("control", *CALLS)
BITS = np.array(list(product(range(2), repeat=3)))


def probabilities(coef, distance, size, group_shift, track_shift, *, patterns=False):
    """Fixed H,V,A order. Return [draw, context, stimulus, distance, outcome].

    group_shift [draw] is common to all stimuli. track_shift [draw, 4] has
    zero for waves. Effects are on all three chain logits.
    """
    n = len(coef)
    context = np.zeros((n, len(CONTEXTS), 3))
    context[:, 0] = coef[:, 4]
    context[:, 1] = coef[:, 5]
    stimulus = np.zeros((n, 4, 3))
    stimulus[:, 1:] = coef[:, 1:4]
    base = (coef[:, 0] + np.log(size / 8) * coef[:, 7] + group_shift[:, None])
    intercepts = (base[:, None, None] + context[:, :, None] + stimulus[:, None]
                  + track_shift[:, None, :, None])
    logits = (intercepts[:, :, :, None, :] +
              np.log(distance / 80)[None, None, None, :, None] *
              coef[:, None, None, None, 6, :])
    h, v, a = np.moveaxis(logits, -1, 0)
    shift = lambda i, j: coef[:, i, j, None, None, None]
    h1 = expit(h)
    v0, v1 = expit(v), expit(v + shift(8, 1))
    a00, a01 = expit(a), expit(a + shift(9, 2))
    a10, a11 = expit(a + shift(8, 2)), expit(a + shift(8, 2) + shift(9, 2))
    hv00, hv01 = (1-h1)*(1-v0), (1-h1)*v0
    hv10, hv11 = h1*(1-v1), h1*v1
    p000 = hv00*(1-a00)
    if patterns:
        return np.stack((p000, hv00*a00, hv01*(1-a01), hv01*a01,
                         hv10*(1-a10), hv10*a10, hv11*(1-a11), hv11*a11), axis=-1)
    p_a = hv00*a00 + hv01*a01 + hv10*a10 + hv11*a11
    return np.stack((h1, hv01+hv11, p_a, 1-p000), axis=-1)


def population_probabilities(b, sg, st, distance, size, nodes=15):
    """Integrate response margins for each posterior draw before differencing.

    The natural marginal shift has variance sg²+st². Only marginal probability
    means are needed for this secondary target; the new-group predictive
    contrast in the primary analysis shares group_shift in probabilities().
    """
    nodes, weights = np.polynomial.hermite.hermgauss(nodes)
    out = None
    sigma_nat = np.sqrt(sg**2 + st**2)
    for z, weight in zip(nodes*np.sqrt(2), weights/np.sqrt(np.pi)):
        group = z*sg
        tracks = np.zeros((len(b), 4))
        tracks[:, 1:] = z*(sigma_nat - sg)[:, None]
        p = probabilities(b, distance, size, group, tracks, patterns=True)
        if out is None:
            out = np.zeros_like(p)
        out += weight*p
    return out

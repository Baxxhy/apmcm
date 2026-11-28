"""Draw-wise decisions. The last axis indexes the three call types."""
import numpy as np


def best_share(scores, eligible=None):
    if eligible is None:
        eligible = np.ones_like(scores, dtype=bool)
    best = np.max(np.where(eligible, scores, -np.inf), axis=-1, keepdims=True)
    tied = eligible & np.isclose(scores, best, rtol=0, atol=1.e-12)
    count = tied.sum(axis=-1, keepdims=True)
    return tied / np.maximum(count, 1), count[..., 0]


def pareto_mask(objectives):
    """Maximize all objectives. Equal vectors remain on the frontier together."""
    left = objectives[..., :, None, :]
    right = objectives[..., None, :, :]
    dominates = (left >= right).all(axis=-1) & (left > right).any(axis=-1)
    return ~dominates.any(axis=-2)


def connected_radius(eligible, distances):
    """Last eligible grid point before first failure. Zero codes an empty near-field set."""
    lengths = np.logical_and.accumulate(eligible, axis=-1).sum(axis=-1)
    return np.where(lengths > 0, distances[np.maximum(lengths-1, 0)], 0)

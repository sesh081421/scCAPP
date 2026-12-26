"""Empirical resolution of RNA profiles and dependence of predicted marker states."""

import numpy as np

from .data import raw_counts


def _states(labels, size):
    values = np.asarray(labels)
    if values.shape != (size,) or not np.isin(values, [1, 2, 3, 4]).all():
        raise ValueError("Expected one integer in 1 to 4 for each cell")
    return values.astype(np.int64) - 1


def factorize(probability):
    """Form a product distribution that preserves each predicted high probability.

    The last dimension follows the order low/low, high/low, low/high, high/high.
    Accept any number of leading dimensions, including a cell by pair array.
    """
    q = np.asarray(probability, dtype=np.float64)
    if (
        q.ndim == 0
        or q.shape[-1] != 4
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or not np.allclose(q.sum(axis=-1), 1.0, rtol=0, atol=1e-7)
    ):
        raise ValueError("Expected probability vectors of length four that sum to one")
    q = q / q.sum(axis=-1, keepdims=True)
    a = q[..., 1] + q[..., 3]
    b = q[..., 2] + q[..., 3]
    return np.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), axis=-1)


def dependence(probability, labels):
    """Evaluate the mean four-state Brier gain from preserving association in one pair."""
    q = np.asarray(probability, dtype=np.float64)
    if q.ndim != 2 or len(q) < 1:
        raise ValueError("Supply one four-state vector per cell for a single pair")
    prod = factorize(q)
    q = q / q.sum(axis=1, keepdims=True)
    obs = np.eye(4)[_states(labels, len(q))]
    delta = q[:, 3] - prod[:, 3]
    direction = np.array([1.0, -1.0, -1.0, 1.0])
    alignment = 2 * delta * ((obs - prod) @ direction)
    cost = 4 * delta**2
    joint = np.square(q - obs).sum(axis=1)
    separate = np.square(prod - obs).sum(axis=1)
    return {
        "joint_brier": float(joint.mean()),
        "product_brier": float(separate.mean()),
        "brier_gain": float((separate - joint).mean()),
        "alignment": float(alignment.mean()),
        "penalty": float(cost.mean()),
    }


def resolution(counts, labels):
    """Empirical limits for one donor and one pair in its relevant population.

    Each distinct RNA vector must receive one constant prediction. Frequencies use
    the observed evaluation labels. These limits describe this sample only.
    """
    matrix = raw_counts(counts)
    y = _states(labels, len(matrix))
    _, group, n = np.unique(matrix, axis=0, return_inverse=True, return_counts=True)
    freq = np.zeros((len(n), 4), dtype=np.int64)
    np.add.at(freq, (group.ravel(), y), 1)
    ties = n > 1
    conflicts = (freq > 0).sum(axis=1) > 1
    pairs = (n * (n - 1)).sum() // 2
    discordant = (n @ n - np.sum(freq**2)) // 2
    return {
        "cells": len(y),
        "profiles": len(n),
        "repeated_cells": int(n[ties].sum()),
        "conflicting_cells": int(n[conflicts].sum()),
        "tied_pairs": int(pairs),
        "discordant_pairs": int(discordant),
        "agreement_ceiling": float(freq.max(axis=1).sum() / len(y)),
        "brier_floor": float(
            np.average(1.0 - ((freq / n[:, None]) ** 2).sum(axis=1), weights=n)
        ),
    }

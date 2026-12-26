"""Donor-balanced composition and cell-wide RNA input."""

import numpy as np
import torch

PRIOR_MASS = 4.0


def reference_profile(counts, donors):
    """Average gene proportions over nonempty cells, then equally over donors."""
    donors = np.asarray(donors)
    if counts.ndim != 2 or donors.shape != (len(counts),):
        raise ValueError("Expected one donor label per row of the count matrix")
    levels = []
    for donor in np.unique(donors):
        x = counts[donors == donor]
        total = x.sum(1, keepdims=True, dtype=np.float64)
        valid = total[:, 0] > 0
        if valid.any():
            levels.append((x[valid] / total[valid]).mean(0))
    if not levels:
        raise ValueError("The training panel has no observed molecules")
    p = np.maximum(np.mean(levels, axis=0), 1e-10)
    return torch.tensor(p / p.sum(), dtype=torch.float32)


def expression(counts, profile):
    """Square-root composition after adding four counts across the entire panel."""
    total = counts.sum(dim=1, keepdim=True)
    return 100.0 * ((counts + PRIOR_MASS * profile) / (total + PRIOR_MASS)).sqrt()


@torch.no_grad()
def fit_expression(counts, donors):
    """Compute per-gene moments on the unmodified training split."""
    profile = reference_profile(counts, donors)
    x = torch.as_tensor(counts, dtype=torch.float32)
    values = torch.cat([expression(block, profile) for block in x.split(2048)])
    mean = values.mean(0)
    scale = values.std(0, unbiased=False).clamp_min(0.1)
    return profile.numpy(), mean.numpy(), scale.numpy()

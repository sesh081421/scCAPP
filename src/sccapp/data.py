"""Input checks, expression normalization and marker boundaries fitted to training cells."""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from sklearn.mixture import GaussianMixture

from .expression import fit_expression


def keys(values, field):
    arr = np.asarray(values, dtype=str)
    if (
        arr.ndim != 1
        or not len(arr)
        or np.any(np.char.strip(arr) == "")
        or len(np.unique(arr)) != len(arr)
    ):
        raise ValueError(f"{field} must be a vector of distinct nonempty names")
    return arr


def read_arrays(path):
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def read_training(path):
    """Load paired training and validation rows without materializing held-out arrays."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files if not k.startswith("test_")}


def read_query(path):
    """Read only the held-out RNA or a separate RNA-only file."""
    with np.load(path, allow_pickle=False) as data:
        prefix = "test_" if "test_counts" in data.files else ""
        if not prefix and "split" in data.files:
            raise ValueError("Training file has no test_counts. Supply an RNA query.")
        return {
            "counts": data[prefix + "counts"],
            "cell_id": data[prefix + "cell_id"],
            "genes": data["genes"],
        }


def read_measurements(path):
    """Read held-out targets for scoring after the prediction has been saved."""
    with np.load(path, allow_pickle=False) as data:
        if "test_clr" not in data.files:
            return {key: data[key] for key in data.files}
        truth = {
            "cell_id": data["test_cell_id"],
            "donor": data["test_donor"],
            "proteins": data["proteins"],
            "clr": data["test_clr"],
        }
        if "test_population" in data.files:
            truth.update(population=data["test_population"], pair_names=data["pair_names"])
        return truth


def raw_counts(data):
    counts = np.asarray(data, dtype=np.float32)
    if counts.ndim != 2 or min(counts.shape) < 1:
        raise ValueError("Expected a nonempty cell-by-gene matrix")
    if (
        not np.isfinite(counts).all()
        or counts.min() < 0
        or not np.equal(counts, counts.round()).all()
    ):
        raise ValueError("Expected finite nonnegative integer RNA counts")
    return np.ascontiguousarray(counts)


def clr(adt):
    """Transform the entire measured antibody panel before removing control outputs."""
    a = np.asarray(adt, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) < 1 or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Invalid antibody matrix")
    return np.log1p(a / np.exp(np.log1p(a).mean(1, keepdims=True))).astype(np.float32)


def fit_scaler(values):
    return (
        values.mean(0, dtype=np.float64).astype(np.float32),
        values.std(0, dtype=np.float64).clip(min=0.1).astype(np.float32),
    )


def boundary(values):
    """Crossing of two marginal Gaussian densities weighted by the prior mixture mass."""
    x = values.reshape(-1, 1)
    if len(x) < 2 or np.unique(x).size < 2:
        return np.nan
    one, two = [
        GaussianMixture(n_components=n, n_init=12, reg_covar=0.01, random_state=7).fit(x)
        for n in (1, 2)
    ]
    a, b = sorted(two.means_.ravel())

    def g(v):
        p = two.predict_proba(np.array([[v]], dtype=np.float64))[0]
        return p[1] - p[0]

    if not (two.bic(x) < one.bic(x) and a < b and g(a) * g(b) <= 0):
        return np.nan
    cut = brentq(g, a, b)
    return cut if 0.05 <= np.mean(x <= cut) <= 0.95 else np.nan


def training_thresholds(y, donors, index, pop):
    """Rows with an unsupported marker pair are excluded as a whole."""
    cuts = np.full(index.shape, np.nan)
    for j, ix in enumerate(index):
        inside = pop[:, j]
        if inside.sum() >= 200 and len(np.unique(donors[inside])) >= 2:
            pair = np.asarray([boundary(y[inside, col].astype(float)) for col in ix])
            if np.isfinite(pair).all():
                cuts[j] = pair
    return cuts


def state_prior(labels, donors):
    _, i, n = np.unique(donors, return_inverse=True, return_counts=True)
    w = 1.0 / np.sqrt(n[i])
    p = np.bincount(labels, weights=w / w.mean(), minlength=4) + 1.0
    return p / p.sum()


def prepare(arrays):
    """Fit training-only transforms and return everything needed by the optimizer."""
    raw = raw_counts(arrays["counts"])
    n, k = raw.shape
    y = np.asarray(arrays["clr"], dtype=np.float32)
    genes = keys(arrays["genes"], "genes")
    proteins = keys(arrays["proteins"], "proteins")
    ids = keys(arrays["cell_id"], "cell_id")
    labels = keys(arrays["pair_names"], "pair_names")
    donor = np.asarray(arrays["donor"], str)
    identity = np.asarray(arrays["cell_type"], str)
    partition = np.asarray(arrays["split"])
    pop = np.asarray(arrays["population"])
    ix = np.asarray(arrays["marker_index"])
    if any(v.shape != (n,) for v in (ids, donor, identity, partition)) or len(genes) != k:
        raise ValueError("Cell and gene dimensions disagree")
    if set(partition.tolist()) != {0, 1} or np.any(np.char.strip(donor) == ""):
        raise ValueError("Supply a donor and a split of 0 for train or 1 for validation")
    tr = partition == 0
    if not set(donor[tr]).isdisjoint(donor[~tr]):
        raise ValueError("Training and validation donors overlap")
    if y.shape != (n, len(proteins)) or not np.isfinite(y).all():
        raise ValueError("Invalid or misaligned protein targets")
    if pop.shape != (n, len(labels)) or not np.isin(pop, [0, 1]).all():
        raise ValueError("Invalid population mask")
    pop = pop.astype(bool)
    if ix.shape != (len(labels), 2) or not np.issubdtype(ix.dtype, np.integer):
        raise ValueError("marker_index must have two integer column indices per pair")
    if ix.min() < 0 or ix.max() >= y.shape[1] or np.any(ix[:, 0] == ix[:, 1]):
        raise ValueError("Every pair must reference two different antibody channels")
    if "train_thresholds" in arrays:
        cuts = np.asarray(arrays["train_thresholds"], float)
    else:
        cuts = training_thresholds(y[tr], donor[tr], ix, pop[tr])
    if cuts.shape != ix.shape or np.isinf(cuts).any() or np.any(np.isnan(cuts).sum(1) == 1):
        raise ValueError("Expected two finite thresholds or two NaNs per pair")
    valid = np.isfinite(cuts).all(1)
    if not valid.any() or not pop[tr][:, valid].any(0).all():
        raise ValueError("At least one supported marker pair with training cells is required")
    mask = pop & valid
    cuts = np.nan_to_num(cuts, nan=0.0)
    targets = (y[:, ix].astype(float) > cuts).astype(np.int64) @ [1, 2]
    prior = np.full((len(labels), 4), 0.25)
    for i in np.flatnonzero(valid):
        who = tr & mask[:, i]
        prior[i] = state_prior(targets[who, i], donor[who])
    profile, xmean, xscale = fit_expression(raw[tr], donor[tr])
    ymean, yscale = fit_scaler(y[tr])
    return {
        "candidate_counts": raw,
        "protein": y,
        "gene_names": genes,
        "protein_names": proteins,
        "cell_id": ids,
        "donor": donor,
        "cell_type": identity,
        "split": partition,
        "profile": profile,
        "input_mean": xmean,
        "input_scale": xscale,
        "target_mean": ymean,
        "target_scale": yscale,
        "mask": mask,
        "valid": valid,
        "ix": ix.ravel().astype(np.int64),
        "cut": cuts,
        "labels": targets,
        "pair_names": labels,
        "prior": prior,
    }


def align(counts, genes, required):
    raw = raw_counts(counts)
    got = keys(genes, "genes")
    need = keys(required, "model genes")
    if len(got) != raw.shape[1]:
        raise ValueError("Different numbers of columns and RNA names")
    position = {s: i for i, s in enumerate(got)}
    missing = [g for g in need if g not in position]
    if missing:
        raise ValueError("Missing model genes: " + ", ".join(missing[:10]))
    return np.ascontiguousarray(raw[:, [position[g] for g in need]])

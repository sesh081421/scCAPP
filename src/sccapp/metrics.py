"""Donor-level evaluation of antibody signals and paired marker states."""

from collections import defaultdict

import numpy as np

from .data import keys
from .predict import STATES

PROTEIN_METRICS = ("nmse", "pcc")
STATE_METRICS = ("macro_f1", "agreement", "balanced_accuracy", "clr_macro_f1")


def _order(available, requested, name, *, exact=False):
    names = keys(available, name)
    required = keys(requested, name)
    positions = {key: i for i, key in enumerate(names)}
    if exact and len(names) != len(required):
        raise ValueError(f"Different numbers of {name} entries in predictions and measurements")
    if not set(required).issubset(positions):
        raise ValueError(f"Measurements are missing required {name} entries")
    return np.array([positions[key] for key in required])


def protein_scores(measured, predicted, scale):
    """Use training SD for NMSE and center each antibody within the test donor for PCC."""
    a = measured.astype(np.float64)
    b = predicted.astype(np.float64)
    nmse = np.square((a - b) / scale).mean()
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    ss = np.sum(a * a, axis=0)
    denom = np.sqrt(ss * np.sum(b * b, axis=0))
    pcc = np.divide(
        np.sum(a * b, axis=0),
        denom,
        out=np.where(ss > 1e-12, 0.0, np.nan),
        where=denom > 1e-12,
    )
    return {
        "nmse": float(nmse),
        "pcc": float(np.nanmean(pcc)) if np.isfinite(pcc).any() else None,
    }


def state_scores(measured, predicted):
    """Macro-average over true states observed in this donor and population."""
    cm = np.bincount(4 * measured + predicted, minlength=16).reshape(4, 4)
    actual, called, hits = cm.sum(1), cm.sum(0), cm.diagonal()
    keep = actual > 0
    f1 = 2 * hits[keep] / (actual[keep] + called[keep])
    return {
        "macro_f1": float(f1.mean()),
        "agreement": float(hits.sum() / len(measured)),
        "balanced_accuracy": float(np.mean(hits[keep] / actual[keep])),
    }


def _labels(levels, markers, threshold):
    return (levels[:, markers].astype(np.float64) > threshold).astype(np.int64) @ [1, 2]


def evaluate(predictions, truth, target_scale, *, train_donors=()):
    """Score a completed prediction. Align observations by cell, antibody and pair name."""
    rows = _order(truth["cell_id"], predictions["cell_id"], "cell_id", exact=True)
    cols = _order(truth["proteins"], predictions["proteins"], "proteins")
    y = np.asarray(truth["clr"])
    if y.shape != (len(rows), len(truth["proteins"])) or not np.isfinite(y).all():
        raise ValueError("Invalid measured CLR matrix")
    y = y[np.ix_(rows, cols)]
    donors = np.asarray(truth["donor"], dtype=str)
    if donors.shape != rows.shape or np.any(np.char.strip(donors) == ""):
        raise ValueError("Supply a donor for every measured cell")
    if not set(donors).isdisjoint(train_donors):
        raise ValueError("Test donors overlap the training or validation split")
    donors = donors[rows]
    masks = None
    if "population" in truth or "pair_names" in truth:
        if not {"population", "pair_names"}.issubset(truth):
            raise ValueError("State evaluation requires population and pair_names together")
        pairs = _order(truth["pair_names"], predictions["pair_names"], "pair_names")
        masks = np.asarray(truth["population"])
        if (
            masks.shape != (len(rows), len(truth["pair_names"]))
            or not np.isin(masks, [0, 1]).all()
        ):
            raise ValueError("Invalid evaluation population mask")
        masks = masks[np.ix_(rows, pairs)].astype(bool)

    protein, states = [], []
    for donor in np.unique(donors):
        belongs = donors == donor
        scores = protein_scores(y[belongs], predictions["clr"][belongs], target_scale)
        protein.append({"donor": str(donor), "cells": int(belongs.sum()), **scores})
        if masks is None:
            continue
        for j, name in enumerate(predictions["pair_names"]):
            use = belongs & masks[:, j]
            if use.sum() < 20:
                continue
            ix = predictions["marker_index"][j]
            cuts = predictions["train_thresholds"][j]
            observed = _labels(y[use], ix, cuts)
            gated = _labels(predictions["clr"][use], ix, cuts)
            calls = np.searchsorted(STATES, predictions["decision"][use, j])
            states.append(
                {
                    "donor": str(donor),
                    "pair": str(name),
                    "cells": int(use.sum()),
                    **state_scores(observed, calls),
                    "clr_macro_f1": state_scores(observed, gated)["macro_f1"],
                }
            )
    return protein, states


def groups(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    return grouped


def means(rows, fields):
    out = {}
    for key in fields:
        values = [r[key] for r in rows if r[key] is not None]
        out[key] = float(np.mean(values)) if values else None
    return out


def run_metrics(protein, states):
    """Average donors within each pair before giving marker pairs equal weight."""
    pairs = [
        {"pair": name, **means(rows, STATE_METRICS)}
        for name, rows in groups(states, "pair").items()
    ]
    return {**means(protein, PROTEIN_METRICS), **means(pairs, STATE_METRICS)}, pairs

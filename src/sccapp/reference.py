"""Reconstruct a training NPZ from the reference cohort's paired counts and annotations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import align, clr, keys, read_training


def fingerprint(values):
    """Order-independent digest of the training identifiers, channels, labels and values."""
    mask = np.flatnonzero(np.asarray(values["split"]) == 0)
    ix = mask[np.argsort(np.asarray(values["cell_id"], str)[mask])]
    digest = hashlib.sha256()
    for key in ("genes", "proteins", "cell_id", "donor", "cell_type"):
        a = np.asarray(values[key], str)
        a = a if key in ("genes", "proteins") else a[ix]
        digest.update(json.dumps(a.tolist(), separators=(",", ":")).encode("utf8"))
    for key, kind in (("counts", "<f4"), ("clr", "<f4"), ("population", "u1")):
        block = np.array(values[key][ix], dtype=kind, order="C")
        digest.update(block.tobytes())
    return digest.hexdigest()


def extract(raw, reference, budget, with_reference_thresholds=False):
    """Use one of the study's nested gene panels and its original antibody order."""
    if budget not in reference["budgets"]:
        raise ValueError("Unknown RNA panel size")
    g = np.asarray(reference["ranked_genes"][:budget])
    p = np.asarray(reference["output_channels"])
    ix = {s: v for v, s in enumerate(p)}
    if ("adt" in raw) == ("clr" in raw):
        raise ValueError("Provide full-panel counts in adt or precomputed values in clr")
    y = clr(raw["adt"]) if "adt" in raw else np.asarray(raw["clr"], dtype=np.float32)
    present = keys(raw["proteins"], "proteins")
    if y.ndim != 2 or len(present) != y.shape[1] or len(y) != len(raw["cell_id"]):
        raise ValueError("Antibody matrix is not aligned to cells and channels")
    if "adt" in raw and len(present) != reference["measured_channels"]:
        raise ValueError("Provide all measured antibody channels for CLR normalization")
    index = {n: i for i, n in enumerate(present)}
    missing = [s for s in p if s not in index]
    if missing:
        raise ValueError("Missing antibody channels: " + ", ".join(missing[:10]))
    pairs = reference["pairs"]
    population = np.column_stack(
        [np.isin(raw["cell_type"], row["population_labels"]) for row in pairs]
    )
    data = {key: raw[key] for key in ("donor", "cell_type", "cell_id", "split")}
    data.update(
        counts=align(raw["counts"], raw["genes"], g),
        genes=g,
        clr=y[:, [index[s] for s in p]],
        proteins=p,
        pair_names=np.asarray([row["name"] for row in pairs]),
        population=population,
        marker_index=np.array([[ix[s] for s in row["channels"]] for row in pairs], int),
    )
    if with_reference_thresholds:
        accepted = {reference["training_fingerprint"][str(budget)]}
        if "archive_training_fingerprint" in reference:
            accepted.add(reference["archive_training_fingerprint"][str(budget)])
        if fingerprint(data) not in accepted:
            raise ValueError(
                "Training cells differ from the reference. Fit new boundaries instead."
            )
        data["train_thresholds"] = np.array(
            [row.get("train_thresholds", [np.nan, np.nan]) for row in pairs], float
        )
    return data


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("input", type=Path)
    a.add_argument("reference", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--budget", type=int, choices=[100, 200, 500], required=True)
    a.add_argument("--reference-thresholds", action="store_true")
    flags = a.parse_args()
    ref = json.loads(flags.reference.read_text(encoding="utf8"))
    source = read_training(flags.input)
    data = extract(source, ref, flags.budget, flags.reference_thresholds)
    flags.output.parent.mkdir(parents=True, exist_ok=True)
    with flags.output.open("wb") as file:
        np.savez_compressed(file, **data)


if __name__ == "__main__":
    main()

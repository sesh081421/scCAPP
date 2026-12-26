"""Run scCAPP on one or more datasets with matched panel sizes and seeds."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .config import PANEL_SIZES, ExperimentConfig
from .data import keys, prepare, read_measurements, read_query, read_training
from .metrics import PROTEIN_METRICS, STATE_METRICS, evaluate, groups, means, run_metrics
from .predict import predict, restore, save_checkpoint
from .train import fit


def _dataset_name(path):
    return path.name if path.is_dir() else path.stem


def find_datasets(data_root, names=(), *, inference=False):
    """Discover one NPZ per study or a directory of separate input files."""
    root = Path(data_root)
    if not root.is_dir():
        raise ValueError(f"Dataset root does not exist: {root}")
    filename = "rna.npz" if inference else "train.npz"
    available = {}
    for path in sorted(root.iterdir()):
        if not ((path.is_file() and path.suffix == ".npz") or (path / filename).is_file()):
            continue
        name = _dataset_name(path)
        if name in available:
            raise ValueError(f"More than one dataset named {name} under {root}")
        available[name] = path
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(f"Missing datasets under {root}: {', '.join(missing)}")
    if not available:
        raise ValueError(f"No datasets under {root}. See dataset/README.md.")
    return [available[n] for n in names] if names else list(available.values())


def _input_paths(source):
    if source.is_dir():
        files = [source / f"{part}.npz" for part in ("train", "rna", "truth")]
        return tuple(p if p.is_file() else None for p in files)
    if not source.is_file():
        raise FileNotFoundError(f"Missing dataset {source}")
    with np.load(source, allow_pickle=False) as data:
        fields = set(data.files)
    train = source if "split" in fields else None
    query = source if "test_counts" in fields or train is None else None
    truth = source if "test_clr" in fields else None
    return train, query, truth


def _device(device):
    if device == "cpu":
        return "cpu"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "cuda"
    if device == "cuda":
        raise RuntimeError("CUDA with bfloat16 support is required for --device cuda")
    return "cpu"


def _panel(raw, size):
    genes = keys(raw["genes"], "genes")
    if raw["counts"].ndim != 2 or raw["counts"].shape[1] != len(genes):
        raise ValueError("Different numbers of RNA names and count columns")
    if size > len(genes):
        raise ValueError(f"Requested {size} genes, but the training panel has {len(genes)}")
    return prepare(dict(raw, counts=raw["counts"][:, :size], genes=genes[:size]))


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _saved_run(directory, inputs, *, reuse):
    marker = directory / "summary.json"
    if not marker.is_file():
        return None
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record["inputs"] != inputs:
        raise ValueError(f"Inputs or settings changed for {directory}. Use a new output root.")
    if not reuse:
        return None
    for filename, digest in record["files"].items():
        file = directory / filename
        if not file.is_file() or _digest(file) != digest:
            return None
    return record


def _run_dir(name, size, seed):
    return Path(f"seed_{seed}") / f"panel_{size}" / "scCAPP" / name


def _checkpoint(root, name, size, seed):
    saved = Path(root) / _run_dir(name, size, seed) / "model.pt"
    if saved.is_file():
        return saved
    exported = Path(root) / name / f"{name}_k{size}_s{seed}.pt"
    if not exported.is_file():
        raise FileNotFoundError(f"Missing checkpoint {saved} or {exported}")
    return exported


def _one_run(directory, name, size, seed, data, query, truth_path, weights, config, device):
    selected = {}
    if weights is None:
        model, selected, history = fit(
            data, seed, device, config.n_epochs, config.graphs, config.verbose
        )
        weights = directory / "model.pt"
        save_checkpoint(weights, model, data, selected, seed)
        _write_csv(directory / "history.csv", history)
        del model

    model, info = restore(weights, device)
    if len(info["genes"]) != size or info["seed"] != seed:
        raise ValueError(f"Checkpoint does not match the requested panel and seed: {weights}")

    protein, states = [], []
    if query is not None:
        output = predict(model, info, query["counts"], query["genes"], query["cell_id"])
        np.savez_compressed(directory / "predictions.npz", **output)
        if truth_path is not None:
            protein, states = evaluate(
                output,
                read_measurements(truth_path),
                info["target_scale"],
                train_donors=data["donor"] if data is not None else (),
            )
            _write_csv(directory / "donor_metrics.csv", protein)
            _write_csv(directory / "pair_metrics.csv", states)
    scores, pairs = run_metrics(protein, states)
    row = {
        "dataset": name,
        "panel_size": size,
        "seed": seed,
        "epoch": info["epoch"],
        "validation_nmse": selected.get("nmse"),
        "validation_pcc": selected.get("pcc"),
        "test_donors": len(protein),
        "evaluated_pairs": len(pairs),
        **scores,
    }
    return {"scores": row, "pairs": pairs}


def _dataset(source, config, device):
    name = _dataset_name(source)
    training = config.weights_root is None
    train_path, rna_path, truth_path = _input_paths(source)
    if training and train_path is None:
        raise ValueError(f"Missing training data for {name}")
    if rna_path is None and (not training or truth_path is not None):
        raise ValueError(f"Missing RNA query for {name}")
    paths = (train_path, rna_path, truth_path)
    sources = {p.name: _digest(p) for p in dict.fromkeys(paths) if p is not None}
    raw = read_training(train_path) if training else None
    split = None
    if not training and train_path is not None and truth_path is not None:
        with np.load(train_path, allow_pickle=False) as meta:
            split = {k: meta[k] for k in ("cell_id", "donor")}
    default_sizes = PANEL_SIZES
    if training and len(raw["genes"]) != max(PANEL_SIZES):
        default_sizes = (len(raw["genes"]),)
    sizes = config.panel_sizes or default_sizes
    if training and max(sizes) > len(raw["genes"]):
        raise ValueError(f"Requested {max(sizes)} genes, but {name} has {len(raw['genes'])}")
    query = read_query(rna_path) if rna_path is not None else None
    if query is not None:
        ids = keys(query["cell_id"], "cell_id")
        reference = raw if training else split
        if reference is not None and np.intersect1d(ids, reference["cell_id"]).size:
            raise ValueError("Test cells overlap the training or validation split")
        if training:
            genes = set(keys(query["genes"], "genes"))
            missing = [g for g in raw["genes"][: max(sizes)] if g not in genes]
            if missing:
                raise ValueError("Missing model genes: " + ", ".join(missing[:10]))
    for size in sizes:
        data = split
        for seed in config.seeds:
            directory = Path(config.output_root) / _run_dir(name, size, seed)
            inputs = {
                "dataset": name,
                "panel_size": size,
                "seed": seed,
                "device": device,
                "torch": str(torch.__version__),
                "deterministic": torch.are_deterministic_algorithms_enabled(),
                **sources,
            }
            weights = None
            if training:
                inputs.update(
                    n_epochs=config.n_epochs, graphs=config.graphs and device == "cuda"
                )
            else:
                weights = _checkpoint(config.weights_root, name, size, seed)
                inputs["weights"] = _digest(weights)
            label = f"{name} | {size} genes | seed {seed}"
            existing = _saved_run(directory, inputs, reuse=config.skip_existing)
            if existing is not None:
                print(f"{label} | reused", flush=True)
                yield existing
                continue
            print(f"{label} | {device}", flush=True)
            if training and data is None:
                data = _panel(raw, size)
            directory.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=directory.parent) as tmp:
                work = Path(tmp)
                record = _one_run(
                    work, name, size, seed, data, query, truth_path, weights, config, device
                )
                record["inputs"] = inputs
                record["files"] = {p.name: _digest(p) for p in sorted(work.iterdir())}
                marker = work / "summary.json"
                marker.write_text(
                    json.dumps(record, allow_nan=False, indent=2) + "\n", encoding="utf-8"
                )
                directory.mkdir(exist_ok=True)
                for filename in record["files"]:
                    (work / filename).replace(directory / filename)
                marker.replace(directory / marker.name)
            yield record


def _summarize(records):
    """Pool tasks within each marker pair, then average pairs before computing seed SDs."""
    seed_rows = []
    fields = PROTEIN_METRICS
    if any(r["scores"].get("validation_nmse") is not None for r in records):
        fields += ("validation_nmse", "validation_pcc")
    for runs in groups([r["scores"] for r in records], "seed").values():
        seed = runs[0]["seed"]
        pair_rows = [p for r in records if r["scores"]["seed"] == seed for p in r["pairs"]]
        pair_means = [means(v, STATE_METRICS) for v in groups(pair_rows, "pair").values()]
        seed_rows.append({**means(runs, fields), **means(pair_means, STATE_METRICS)})
    summary = {"n_seeds": len(seed_rows)}
    for field in fields + STATE_METRICS:
        vals = [r[field] for r in seed_rows if r[field] is not None]
        summary[field] = float(np.mean(vals)) if vals else None
        summary[field + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return summary


def _summaries(root, records):
    _write_csv(root / "seed_scores_long.csv", [r["scores"] for r in records])
    for fields, filename in [
        (("dataset", "panel_size"), "dataset_panel_summary.csv"),
        (("panel_size",), "panel_summary.csv"),
        ((), "overall_summary.csv"),
    ]:
        grouped = {}
        for record in records:
            key = tuple(record["scores"][f] for f in fields)
            grouped.setdefault(key, []).append(record)
        rows = [{**dict(zip(fields, k)), **_summarize(v)} for k, v in grouped.items()]
        _write_csv(root / filename, rows)


def run_experiment(dataset_dirs, config: ExperimentConfig):
    """Run a fixed set of datasets. Return one score record per dataset, panel and seed."""
    sources = [Path(p).resolve() for p in dataset_dirs]
    if not sources or len({_dataset_name(p) for p in sources}) != len(sources):
        raise ValueError("Select one or more distinct datasets")
    device = _device(config.device)
    root = Path(config.output_root)
    records = [r for source in sources for r in _dataset(source, config, device)]
    _summaries(root, records)
    return [r["scores"] for r in records]

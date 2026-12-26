#!/usr/bin/env python3
"""Train scCAPP or apply existing checkpoints to one or more RNA panels."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sccapp.config import MAX_EPOCHS, ExperimentConfig
from sccapp.pipeline import find_datasets, run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset-file", type=Path, help="Run one study NPZ file.")
    source.add_argument("--dataset-dir", type=Path, help="Run a directory of separate inputs.")
    source.add_argument(
        "--data-root", type=Path, default=Path("dataset"), help="Root of dataset directories."
    )
    parser.add_argument("--datasets", nargs="+", help="Select dataset names under --data-root.")
    parser.add_argument("--output-root", type=Path, default=Path("results_sccapp"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--panel-sizes",
        nargs="+",
        type=int,
        help="Use the first K genes for each K. The benchmark defaults to 100, 200 and 500.",
    )
    parser.add_argument("--n-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--weights-root",
        type=Path,
        help="Predict from fitted checkpoints in a results or weights directory.",
    )
    parser.add_argument(
        "--skip-existing", action="store_true", help="Reuse complete runs with matching inputs."
    )
    parser.add_argument(
        "--deterministic", action="store_true", help="Request deterministic PyTorch operations."
    )
    parser.add_argument("--no-graphs", action="store_true", help="Disable CUDA graph capture.")
    parser.add_argument("--quiet", action="store_true", help="Omit per-epoch messages.")
    args = parser.parse_args()
    if (args.dataset_file or args.dataset_dir) and args.datasets:
        parser.error("Use --datasets only with --data-root.")
    return args


def main():
    args = parse_args()
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    try:
        config = ExperimentConfig(
            output_root=args.output_root,
            seeds=tuple(args.seeds),
            panel_sizes=tuple(args.panel_sizes or ()),
            n_epochs=args.n_epochs,
            device=args.device,
            graphs=not args.no_graphs,
            weights_root=args.weights_root,
            skip_existing=args.skip_existing,
            verbose=not args.quiet,
        )
        if args.dataset_file or args.dataset_dir:
            datasets = [args.dataset_file or args.dataset_dir]
        else:
            datasets = find_datasets(
                args.data_root, args.datasets or (), inference=args.weights_root is not None
            )
        rows = run_experiment(datasets, config)
    except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"scCAPP: {exc}") from exc
    print(f"Wrote {len(rows)} scCAPP runs to {args.output_root}")


if __name__ == "__main__":
    main()

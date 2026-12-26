"""Train a single scCAPP model on donor-disjoint training and validation data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import (
    BATCH_SIZE,
    DROPOUT,
    LEARNING_RATE,
    MAX_EPOCHS,
    MIN_EPOCHS,
    PATIENCE,
    STATE_WEIGHT,
    WEIGHT_DECAY,
    WITHIN_WEIGHT,
)
from .data import prepare, read_training
from .model import ScCAPP
from .predict import save_checkpoint


def groups(donors, lineage):
    omit = {"unknown", "nan", "none", "unannotated", ""}
    labels = [(a, b) if str(b).lower() not in omit else None for a, b in zip(donors, lineage)]
    index = {t: i for i, t in enumerate(sorted(set(labels) - {None}))}
    return np.array([index.get(a, -1) for a in labels], np.int64), len(index)


def center_loss(error, group, n_groups):
    """Average squared centered error across eligible groups in a minibatch."""
    idx = group + 1
    counts = error.new_zeros(n_groups + 1).index_add_(0, idx, error.new_ones(len(idx)))
    totals = error.new_zeros(n_groups + 1, error.shape[1]).index_add_(0, idx, error)
    centered = error - totals[idx] / counts[idx, None]
    valid = (counts >= 2).float()
    valid[:1].zero_()
    return (
        (centered.square().mean(1) / counts[idx]) * valid[idx]
    ).sum() / valid.sum().clamp_min(1.0)


def training_data(d, device):
    tr = d["split"] == 0
    group, n_groups = groups(d["donor"][tr], d["cell_type"][tr])
    donors, ix, count = np.unique(d["donor"][tr], return_counts=True, return_inverse=True)
    draw = (1.0 / count[ix]) / len(donors)
    mask = d["mask"][tr]
    freq = draw @ mask
    task = mask / (np.maximum(freq, 1.0e-9) * d["valid"].sum())
    norm = (d["protein"] - d["target_mean"]) / d["target_scale"]

    def move(z):
        return torch.as_tensor(z, device=device)

    v = d["donor"][~tr]
    return {
        "x": move(d["candidate_counts"][tr]),
        "y": move(norm[tr]),
        "group": move(group),
        "n": n_groups,
        "labels": move(d["labels"][tr]),
        "weights": move(task.astype(np.float32)),
        "draw": move(draw.astype(np.float32)),
        "vx": move(d["candidate_counts"][~tr]),
        "vy": move(d["protein"][~tr]).double(),
        "folds": [move(np.flatnonzero(v == a)) for a in np.unique(v)],
        "mean": move(d["target_mean"]),
        "scale": move(d["target_scale"]),
    }


def scores(true, prediction, scale, folds):
    out = []
    for ix in folds:
        a, b = prediction[ix].double(), true[ix].double()
        nmse = ((a - b) / scale).square().mean()
        a, b = a - a.mean(0), b - b.mean(0)
        norm = b.square().sum(0)
        denom = (a.square().sum(0) * norm).sqrt()
        pcc = torch.where(
            denom > 1.0e-12, (a * b).sum(0) / denom, torch.where(norm > 1.0e-12, 0.0, torch.nan)
        )
        out.append(torch.stack((nmse, pcc.nanmean())))
    return torch.stack(out).mean(0)


@torch.no_grad()
def validation(model, d, device):
    model.eval()
    predictions = []
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        for counts in d["vx"].split(BATCH_SIZE):
            pred, _ = model(counts)
            predictions.append(pred.float())
    y = torch.cat(predictions) * d["scale"] + d["mean"]
    return scores(d["vy"], y, d["scale"], d["folds"])


def fit(data, seed=0, device="cpu", epochs=MAX_EPOCHS, graphs=True, verbose=False):
    """Train with donor-balanced draws and select the best protein-validation checkpoint."""
    cuda = device == "cuda"
    if cuda and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA device with bfloat16 support or select cpu")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    context = torch.cuda.stream(torch.cuda.Stream()) if cuda else None
    if context is None:
        return _fit(data, seed, device, epochs, False, verbose)
    with context:
        result = _fit(data, seed, device, epochs, graphs, verbose)
    torch.cuda.synchronize()
    return result


def _fit(data, seed, device, epochs, graphs, verbose):
    cuda = device == "cuda"
    d = training_data(data, device)
    torch.manual_seed(seed)
    model = ScCAPP.from_data(data, DROPOUT).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        capturable=cuda,
        fused=cuda,
    )
    sampler = torch.Generator(device=device).manual_seed(seed + 103)
    aug = torch.Generator(device=device).manual_seed(seed + 2031)
    rates = torch.tensor([1.0, 0.7, 0.4], device=device)
    n = len(d["x"])
    fixed = torch.empty(BATCH_SIZE, dtype=torch.int64, device=device)

    def update(idx):
        optimizer.zero_grad(set_to_none=True)
        raw = d["x"][idx]
        ratio = rates[torch.randint(3, (len(idx), 1), device=device, generator=aug)]
        sampled = torch.binomial(raw, ratio.expand_as(raw), generator=aug)
        keep = (torch.rand(raw.shape, device=device, generator=aug) >= 0.2).float()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=cuda):
            levels, state = model(sampled, keep)
        error = levels.float() - d["y"][idx]
        base = error.square().mean()
        group = (
            center_loss(error, d["group"][idx], d["n"])
            if WITHIN_WEIGHT
            else error.new_zeros(())
        )
        q = state.gather(-1, d["labels"][idx].unsqueeze(-1)).squeeze(-1)
        marker = -(d["weights"][idx] * q.clamp_min(1.0e-8).log()).sum() / len(idx)
        loss = base + WITHIN_WEIGHT * group + STATE_WEIGHT * marker
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return torch.stack([base, group, marker]).detach()

    history = []
    best = float("inf")
    steps = 0
    graph = None
    for epoch in range(1, epochs + 1):
        model.train()
        selection = torch.multinomial(d["draw"], n, replacement=True, generator=sampler)
        losses = []
        for idx in selection.split(BATCH_SIZE):
            if len(idx) < 2:
                continue
            steps += 1
            if cuda and graphs and len(idx) == BATCH_SIZE and steps > 10:
                fixed.copy_(idx)
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    graph.register_generator_state(aug)
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        trace = update(fixed)
                graph.replay()
                losses.append(trace.clone())
            else:
                losses.append(update(idx))
        nmse, pcc = validation(model, d, device).tolist()
        parts = torch.stack(losses).mean(0).tolist()
        objective = nmse + 0.5 * (1 - pcc)
        if not np.isfinite([objective] + parts).all():
            raise ValueError(
                "Nonfinite loss or validation score. Check variable targets and donor sizes."
            )
        row = {
            "epoch": epoch,
            "nmse": nmse,
            "pcc": pcc,
            "J": objective,
            "train_mse": parts[0],
            "train_within": parts[1],
            "train_state": parts[2],
        }
        history.append(row)
        if objective < best - 0.00001:
            best = objective
            selected = row
            weights = {n: p.detach().clone() for n, p in model.state_dict().items()}
        if verbose:
            print(
                f"Epoch {epoch:02d}  NMSE {nmse:.4f}  PCC {pcc:.4f}  selected {selected['epoch']}",
                flush=True,
            )
        if epoch >= MIN_EPOCHS and epoch - selected["epoch"] >= PATIENCE:
            break
    model.load_state_dict(weights)
    return model.eval(), selected, history


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("data", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    a.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    a.add_argument("--no-graphs", action="store_true")
    args = a.parse_args()
    torch.set_num_threads(1)
    d = prepare(read_training(args.data))
    model, selected, history = fit(
        d, args.seed, args.device, args.epochs, not args.no_graphs, True
    )
    save_checkpoint(args.output, model, d, selected, args.seed)
    report = {"seed": args.seed, "epoch": selected["epoch"], "history": history}
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()

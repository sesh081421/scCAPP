"""Estimate surface protein abundance and paired marker states using RNA counts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .config import BATCH_SIZE, DECISION_POWER
from .data import align, keys, read_query
from .model import ScCAPP

FORMAT = "sccapp.3"
STATES = np.array(["S1", "S2", "S3", "S4"])


def save_checkpoint(path, model, d, selected, seed):
    """Store model parameters, feature order and training-only statistics."""
    payload = {
        "format": FORMAT,
        "seed": int(seed),
        "epoch": int(selected["epoch"]),
        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "genes": d["gene_names"].tolist(),
        "proteins": d["protein_names"].tolist(),
        "pair_names": d["pair_names"].tolist(),
        "power": float(DECISION_POWER),
    }
    for k in ("valid", "cut", "prior", "target_mean", "target_scale"):
        payload[k] = torch.as_tensor(d[k]).detach().cpu().clone()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def restore(path, device="cpu"):
    """Load a checkpoint and check the stored gene, output and probability dimensions."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format"] != FORMAT:
        raise ValueError("Unsupported checkpoint format")
    weights = data.pop("state")
    for k in ("genes", "proteins", "pair_names"):
        data[k] = keys(data[k], k)
    for k in ("valid", "cut", "prior", "target_mean", "target_scale"):
        data[k] = data[k].numpy()
    g, p, a = map(len, (data["genes"], data["proteins"], data["pair_names"]))
    if (
        weights.get("profile", torch.empty(0)).shape != (g,)
        or weights["mean"].shape != (g,)
        or weights["scale"].shape != (g,)
        or weights["markers"].shape != (2 * a,)
    ):
        raise ValueError("Invalid input or marker dimensions")
    if (
        data["valid"].shape != (a,)
        or data["valid"].dtype != np.bool_
        or not data["valid"].any()
    ):
        raise ValueError("No valid marker pairs")
    if (
        data["target_mean"].shape != (p,)
        or data["target_scale"].shape != (p,)
        or data["cut"].shape != (a, 2)
    ):
        raise ValueError("Invalid protein statistics")
    if (
        data["prior"].shape != (a, 4)
        or (data["prior"] <= 0).any()
        or not np.allclose(data["prior"].sum(1), 1.0)
    ):
        raise ValueError("Invalid training frequencies")
    if (
        any(not np.isfinite(data[k]).all() for k in ("cut", "target_mean", "target_scale"))
        or (data["target_scale"] <= 0).any()
    ):
        raise ValueError("Invalid protein scaling")
    if any(not torch.isfinite(v).all() for v in weights.values()) or torch.any(
        weights["scale"] <= 0
    ):
        raise ValueError("Invalid checkpoint values")
    ix = weights["markers"]
    if ix.min() < 0 or ix.max() >= p:
        raise ValueError("Invalid antibody channel")
    model = ScCAPP(weights["mean"], weights["scale"], p, ix, profile=weights["profile"])
    model.load_state_dict(weights, strict=True)
    data["marker_index"] = ix.numpy().reshape(a, 2)
    return model.to(device).eval(), data


def calls(q, prior, power):
    """One label per pair, optionally emphasizing states uncommon in training."""
    weights = np.clip((0.125 / prior) ** power, 1.0, 3.0)
    return STATES[(q * weights).argmax(axis=-1)]


@torch.inference_mode()
def predict(model, data, counts, genes, cell_id, batch_size=BATCH_SIZE):
    """Keep the original cell order. No measured proteins or cell labels are used."""
    x = align(counts, genes, data["genes"])
    ids = keys(cell_id, "cell_id")
    if len(ids) != len(x) or batch_size < 1:
        raise ValueError("Check cell identifiers and batch size")
    device = model.mean.device
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA device with bfloat16 support or select cpu")
    model.eval()
    levels, prob = [], []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for batch in torch.from_numpy(x).split(batch_size):
            z, q = model.probabilities(batch.to(device))
            levels.append(z.float().cpu().numpy())
            prob.append(q.cpu().numpy())
    y = np.concatenate(levels) * data["target_scale"] + data["target_mean"]
    ok = data["valid"]
    q = np.concatenate(prob)[:, ok, :]
    if (
        not np.isfinite(y).all()
        or (q < 0).any()
        or not np.allclose(q.sum(2), 1.0, rtol=0.0, atol=5e-7)
    ):
        raise ValueError("Invalid prediction")
    q /= q.sum(2, keepdims=True)
    result = {
        "cell_id": ids,
        "proteins": data["proteins"],
        "clr": y,
        "pair_names": data["pair_names"][ok],
        "marker_index": data["marker_index"][ok],
        "train_thresholds": data["cut"][ok],
        "states": STATES.copy(),
        "probability": q,
        "argmax": STATES[q.argmax(2)],
        "decision": calls(q, data["prior"][ok], data["power"]),
    }
    return result


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("checkpoint", type=Path)
    a.add_argument("rna", type=Path, help="Benchmark dataset or RNA-only NPZ file.")
    a.add_argument("output", type=Path)
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = a.parse_args()
    torch.set_num_threads(1)
    model, data = restore(args.checkpoint, args.device)
    out = predict(model, data, **read_query(args.rna), batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as dest:
        np.savez_compressed(dest, **out)
    print(
        f"{len(out['cell_id'])} cells, {len(out['proteins'])} proteins, {len(out['pair_names'])} marker pairs"
    )


if __name__ == "__main__":
    main()

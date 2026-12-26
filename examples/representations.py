"""Inspect learned antibody queries, cell-specific representations and the CLR readout."""

import argparse
from pathlib import Path

import numpy as np
import torch

from sccapp.data import align, keys, read_query
from sccapp.predict import predict, restore


@torch.inference_mode()
def inspect(checkpoint, cells, proteins, limit=2):
    """Return CPU activations for selected antibody channels in input cell order."""
    if limit < 1:
        raise ValueError("Choose a positive number of cells")
    net, info = restore(checkpoint, "cpu")
    names = list(info["proteins"])
    selected = keys(np.asarray(proteins), "proteins")
    offset = np.array([names.index(name) for name in selected])
    values = read_query(cells)
    ids = keys(values["cell_id"], "cell_id")
    counts = align(values["counts"][:limit], values["genes"], info["genes"])
    if len(ids) != len(values["counts"]):
        raise ValueError("Expected one identifier per cell")
    ids = ids[:limit]
    x = torch.tensor(counts, dtype=torch.float32)
    context = net.rna_context(x)
    tokens = net.tokens(x)
    query = net.protein_embedding.expand(len(x), -1, -1)
    hidden = net.local_norm(net.protein_attention(query, tokens))
    direct = net.global_head(context)
    local = net.protein_head(hidden).squeeze(-1)
    z = direct + local
    raw, _ = net(x)
    torch.testing.assert_close(z, raw, atol=0, rtol=0)
    clr = z.numpy() * info["target_scale"] + info["target_mean"]
    output = predict(net, info, counts, info["genes"], ids, batch_size=len(x))
    np.testing.assert_array_equal(output["clr"], clr)
    return {
        "cell_id": ids,
        "protein": selected,
        "index": offset,
        "query": query[0, offset].numpy(),
        "rna_context": context.numpy(),
        "protein_feature": hidden[:, offset].numpy(),
        "cell_wide_term": direct[:, offset].numpy(),
        "protein_term": local[:, offset].numpy(),
        "standardized": z[:, offset].numpy(),
        "mean": info["target_mean"][offset],
        "scale": info["target_scale"][offset],
        "clr": clr[:, offset],
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cells", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--proteins", nargs="+", required=True)
    parser.add_argument("--max-cells", dest="limit", type=int, default=2)
    args = parser.parse_args()
    record = inspect(args.checkpoint, args.cells, args.proteins, args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **record)
    for name in ["query", "rna_context", "protein_feature", "standardized", "clr"]:
        print(name, record[name].shape)


if __name__ == "__main__":
    run()

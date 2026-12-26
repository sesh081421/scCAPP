"""Make a small paired study with separate training, validation and test donors."""

import argparse
from pathlib import Path

import numpy as np


def generate(seed=7, n_genes=32, *, with_truth=False):
    """Simulate antibody targets and RNA counts from common cell factors."""
    rng = np.random.default_rng(seed)
    n = 1024
    genes = np.array([f"G{i:03d}" for i in range(n_genes)])
    proteins = np.array([f"P{i:02d}" for i in range(8)])
    pairs = np.array(["P00/P01", "P02/P03", "P04/P05"])
    donor = np.repeat(["D1", "D2", "D3", "D4"], n // 4)
    loadings = rng.normal(0, 0.4, size=(4, n_genes))

    def sample(size):
        x = rng.normal(size=(size, 4))
        counts = rng.poisson(np.exp(np.clip(x @ loadings, -2, 2))).astype(np.int32)
        a, b, c, d = x.T
        responses = np.column_stack((b, b + c, c, d - 0.5 * c, d, a + b, -b, -a))
        y = 0.25 + 1.5 * (responses > 0) + rng.gamma(2, 0.05, size=responses.shape)
        mask = np.column_stack((a > 0, a <= 0, a <= 0))
        return counts, y.astype(np.float32), mask

    counts, y, mask = sample(n)
    train = {
        "counts": counts,
        "genes": genes,
        "proteins": proteins,
        "clr": y,
        "cell_id": np.array([f"cell{i:04d}" for i in range(n)]),
        "donor": donor,
        "cell_type": np.where(mask[:, 0], "L1", "L2"),
        "split": (donor == "D4").astype(np.int8),
        "population": mask,
        "marker_index": np.array([[0, 1], [2, 3], [4, 5]]),
        "pair_names": pairs,
    }
    ids = np.array([f"query{i:03d}" for i in range(80)])
    x, y, mask = sample(len(ids))
    query = {"counts": x[:, ::-1], "genes": genes[::-1], "cell_id": ids}
    if not with_truth:
        return train, query

    truth = {
        "cell_id": ids,
        "proteins": proteins,
        "clr": y,
        "donor": np.repeat("D5", len(ids)),
        "population": mask,
        "pair_names": pairs,
    }
    return train, query, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination NPZ file.")
    parser.add_argument("--n-genes", type=int, default=100)
    args = parser.parse_args()
    if args.n_genes < 1:
        parser.error("Choose a positive number of genes.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    train, query, truth = generate(n_genes=args.n_genes, with_truth=True)
    order = {gene: i for i, gene in enumerate(query["genes"])}
    cols = [order[gene] for gene in train["genes"]]
    np.savez_compressed(
        args.output,
        **train,
        test_counts=query["counts"][:, cols],
        test_cell_id=query["cell_id"],
        test_donor=truth["donor"],
        test_clr=truth["clr"],
        test_population=truth["population"],
    )


if __name__ == "__main__":
    main()

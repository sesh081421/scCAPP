"""Predict antibody abundance and marker-state probabilities from a single RNA profile."""

import torch
from torch import nn

from .expression import expression


class ProteinAttention(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.key_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, 4, dropout=dropout, bias=False, batch_first=True
        )
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim)
        )

    def forward(self, query, tokens):
        key = self.key_norm(tokens)
        q = self.query_norm(query)
        read = self.attention(q, key, key, need_weights=False)[0]
        h = query + read
        return h + self.ff(self.norm(h))


def paired_probabilities(mixture, high):
    """Low-low, high-low, low-high, high-high for each declared pair."""
    a, b = high[:, 0::2], high[:, 1::2]
    joint = torch.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), dim=-1)
    return (joint * mixture[:, None, :, None]).sum(dim=2)


class ScCAPP(nn.Module):
    """Input rows are cells and columns follow the gene order in the fitted model."""

    def __init__(
        self,
        mean,
        scale,
        n_proteins,
        marker_indices,
        dropout=0.2,
        *,
        profile=None,
        paired_init=False,
    ):
        super().__init__()
        if len(marker_indices) == 0 or len(marker_indices) % 2:
            raise ValueError("Specify pairs of marker indices")
        self.n_pairs = len(marker_indices) // 2
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        if profile is None:
            profile = torch.full_like(self.mean, 1.0 / len(self.mean))
        profile = torch.as_tensor(profile, dtype=torch.float32)
        if (
            profile.shape != self.mean.shape
            or not torch.isfinite(profile).all()
            or torch.any(profile <= 0)
            or abs(float(profile.sum()) - 1.0) > 1e-5
        ):
            raise ValueError("Invalid RNA reference profile")
        self.register_buffer("profile", profile)
        self.register_buffer("markers", torch.as_tensor(marker_indices, dtype=torch.long))
        width = 256
        self.global_encoder = nn.Sequential(
            nn.Linear(len(mean), width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if paired_init:
            # Preserve the initialization sequence for the shared prediction layers.
            torch.empty(width * (len(mean) + width + 2), device="cpu").uniform_()
        self.global_head = nn.Linear(width, n_proteins)
        dim = 64
        self.gene_embedding = nn.Parameter(torch.randn(len(mean), dim) * 0.02)
        self.amount_vector = nn.Parameter(torch.randn(dim) * 0.02)
        self.protein_embedding = nn.Parameter(torch.randn(n_proteins, dim) * 0.02)
        self.protein_attention = ProteinAttention(dim, dropout)
        self.local_norm = nn.LayerNorm(dim)
        self.protein_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.global_logits = nn.Linear(width, len(marker_indices) * 2)
        self.local_logits = nn.Linear(dim, 2)
        self.mixtures = nn.Linear(width, 2)

    @classmethod
    def from_data(cls, data, dropout=0.2):
        """Initialize the estimator from the statistics of a prepared training split."""
        return cls(
            data["input_mean"],
            data["input_scale"],
            len(data["protein_names"]),
            data["ix"],
            dropout,
            profile=data["profile"],
            paired_init=True,
        )

    def rna_context(self, raw):
        x = (expression(raw, self.profile) - self.mean) / self.scale
        return self.global_encoder(x)

    def tokens(self, raw):
        return self.gene_embedding + torch.log1p(raw).unsqueeze(-1) * self.amount_vector

    def outputs(self, counts, measured=None):
        raw = counts.float() if measured is None else counts.float() * measured
        h = self.rna_context(raw)
        clr = self.global_head(h)
        z = self.tokens(raw)
        query = self.protein_embedding.expand(len(raw), -1, -1)
        local = self.local_norm(self.protein_attention(query, z))
        clr = clr + self.protein_head(local).squeeze(-1)
        selected = local.index_select(1, self.markers)
        logits = self.global_logits(h).reshape(len(raw), -1, 2)
        logits = self.local_logits(selected) + logits
        high = torch.sigmoid(logits.float())
        weights = torch.softmax(self.mixtures(h).float(), dim=-1)
        return clr, weights, high

    def forward(self, counts, measured=None):
        """Return standardized protein estimates and probabilities for training."""
        clr, weights, high = self.outputs(counts, measured)
        return clr, paired_probabilities(weights, high)

    def probabilities(self, counts):
        """Use double precision for the final probability calculation."""
        clr, weights, high = self.outputs(counts)
        return clr, paired_probabilities(weights.double(), high.double())

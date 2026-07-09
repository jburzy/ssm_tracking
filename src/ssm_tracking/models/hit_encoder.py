"""Hit feature encoder: continuous coords + categorical embeddings -> d_model."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ModelConfig

_N_CONTINUOUS = 5  # [r_norm, cos_phi, sin_phi, z_norm, eta_norm]


class HitEncoder(nn.Module):
    """Project per-hit features into d_model-dimensional embeddings.

    Input
    -----
    features : (N, 5) float32 — [r_norm, cos_phi, sin_phi, z_norm, eta_norm]
    region   : (N,)   int64   — subsystem/volume index
    layer    : (N,)   int64   — layer index

    Output
    ------
    (N, d_model) float32
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.region_embed = nn.Embedding(cfg.n_regions, cfg.region_embed_dim)
        self.layer_embed = nn.Embedding(cfg.n_layer_ids, cfg.layer_embed_dim)

        in_dim = _N_CONTINUOUS + cfg.region_embed_dim + cfg.layer_embed_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

    def forward(
        self,
        features: torch.Tensor,  # (N, 5)
        region: torch.Tensor,    # (N,)
        layer: torch.Tensor,     # (N,)
    ) -> torch.Tensor:           # (N, d_model)
        x = torch.cat(
            [features, self.region_embed(region), self.layer_embed(layer)],
            dim=-1,
        )
        return self.proj(x)

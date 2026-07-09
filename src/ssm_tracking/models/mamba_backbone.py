"""Bidirectional Mamba backbone over ordered hit sequences.

Mamba is a state-space model that processes a 1D sequence, so an implicit
ordering of the hits is required. The data loaders sort every event by a
configurable coordinate w.r.t. the detector centre (``data.hit_order``:
pseudorapidity eta = arcsinh(z/r) by default, or azimuthal angle phi)
before the hits reach the model: hits of a given track cluster together in
the sequence, matching the local-propagation inductive bias of recurrent
models. The backbone assumes its input is already sorted and applies no
permutation of its own.

Architecture per block:
  - Pre-LayerNorm
  - Bidirectional scan: the first half of d_model scans the sequence
    forward, the second half scans it backward, then the halves are
    concatenated (parameter count matches a unidirectional block of the
    same d_model).
  - Residual connection.

Requires:
    pip install causal-conv1d mamba-ssm --no-build-isolation
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba
    _MAMBA_AVAILABLE = True
except ImportError:
    _MAMBA_AVAILABLE = False

from ..config import ModelConfig


def _check_mamba():
    if not _MAMBA_AVAILABLE:
        raise ImportError(
            "mamba-ssm is not installed. Run:\n"
            "  pip install causal-conv1d mamba-ssm --no-build-isolation"
        )


class BidirMambaBlock(nn.Module):
    """One bidirectional Mamba layer over a (1, N, d_model) sequence."""

    def __init__(self, d_model: int, d_state: int, d_conv: int,
                 expand: int, dropout: float):
        super().__init__()
        _check_mamba()
        assert d_model % 2 == 0, "d_model must be even for bidirectional split"
        half = d_model // 2

        self.norm = nn.LayerNorm(d_model)
        self.mamba_fwd = Mamba(d_model=half, d_state=d_state,
                               d_conv=d_conv, expand=expand)
        self.mamba_bwd = Mamba(d_model=half, d_state=d_state,
                               d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_n = self.norm(x)
        fwd_in, bwd_in = x_n.chunk(2, dim=-1)              # each (1, N, d/2)
        out_fwd = self.mamba_fwd(fwd_in)                   # sequence forward
        out_bwd = self.mamba_bwd(bwd_in.flip(1)).flip(1)   # sequence backward
        return x + self.dropout(torch.cat([out_fwd, out_bwd], dim=-1))


class MambaBackbone(nn.Module):
    """Stack of bidirectional Mamba blocks.

    Input  : (N_hits, d_model) — order-sorted hit embeddings from HitEncoder
    Output : (N_hits, d_model) — context-enriched hit embeddings
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        _check_mamba()
        self.blocks = nn.ModuleList([
            BidirMambaBlock(
                d_model=cfg.d_model,
                d_state=cfg.mamba_d_state,
                d_conv=cfg.mamba_d_conv,
                expand=cfg.mamba_expand,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ])
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(0)          # (1, N, d_model)
        for block in self.blocks:
            x = block(x)
        return self.norm(x.squeeze(0))

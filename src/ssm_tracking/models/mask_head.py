"""MaskFormer-style track query head with mask attention and per-layer predictions.

Architecture
------------
1. N_q learnable track queries are initialised as embeddings.
2. A stack of bidirectional cross-attention layers refines both queries and
   hit embeddings simultaneously:
     a. Queries cross-attend to hit memory  (query <- memory)
     b. Query self-attention                (query <- query)
     c. Hit memory cross-attends to queries (memory <- query)
3. After EVERY decoder layer, predictions are computed from the current
   query/memory state and returned as a list, enabling auxiliary losses at
   each layer (direct gradient at every depth).
4. From layer 1 onward, cross-attention is restricted by a binary mask
   derived from the previous layer's predicted masks (mask attention);
   queries with an empty predicted mask fall back to attending everywhere.

nn.MultiheadAttention uses True = cannot attend, so the internal
"attend" mask (True = can attend) is inverted at the call site.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from ..config import ModelConfig


def _ffn(d_model: int, d_ff: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, d_ff),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff, d_model),
        nn.Dropout(dropout),
    )


class BidirectionalCrossAttentionLayer(nn.Module):
    """Bidirectional cross-attention block with optional mask attention.

    Accepts an optional boolean attention mask (N_q, N_hits) where
    True = query is allowed to attend to that hit. None = attend all.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()

        # Forward: queries attend to memory
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_m = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_q2 = nn.LayerNorm(d_model)
        self.ffn_q = _ffn(d_model, d_ff, dropout)

        # Query self-attention
        self.norm_q3 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_q4 = nn.LayerNorm(d_model)
        self.ffn_q2 = _ffn(d_model, d_ff, dropout)

        # Backward: hit memory attends to updated queries
        self.norm_m2 = nn.LayerNorm(d_model)
        self.norm_q5 = nn.LayerNorm(d_model)
        self.cross_attn_back = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_m3 = nn.LayerNorm(d_model)
        self.ffn_m = _ffn(d_model, d_ff, dropout)

    def forward(
        self,
        queries: torch.Tensor,                  # (N_q, d_model)
        memory: torch.Tensor,                   # (N_hits, d_model)
        attn_mask: torch.Tensor | None = None,  # (N_q, N_hits) bool, True=can attend
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if attn_mask is not None:
            fwd_mask = ~attn_mask                   # (N_q, N_hits)
            bwd_mask = (~attn_mask).T.contiguous()  # (N_hits, N_q)
        else:
            fwd_mask = bwd_mask = None

        # (1) Queries cross-attend to memory
        q = self.norm_q(queries).unsqueeze(0)
        m = self.norm_m(memory).unsqueeze(0)
        out, _ = self.cross_attn(q, m, m, attn_mask=fwd_mask, need_weights=False)
        queries = queries + out.squeeze(0)
        queries = queries + self.ffn_q(self.norm_q2(queries))

        # (2) Query self-attention
        q = self.norm_q3(queries).unsqueeze(0)
        out, _ = self.self_attn(q, q, q, need_weights=False)
        queries = queries + out.squeeze(0)
        queries = queries + self.ffn_q2(self.norm_q4(queries))

        # (3) Memory attends to updated queries
        m = self.norm_m2(memory).unsqueeze(0)
        q = self.norm_q5(queries).unsqueeze(0)
        out_back, _ = self.cross_attn_back(
            m, q, q, attn_mask=bwd_mask, need_weights=False
        )
        memory = memory + out_back.squeeze(0)
        memory = memory + self.ffn_m(self.norm_m3(memory))

        return queries, memory


class TrackQueryHead(nn.Module):
    """MaskFormer decoder with mask attention and per-layer auxiliary predictions.

    Returns a list of (class_logits, track_params, mask_logits) tuples — one
    entry per decoder layer, the final entry being the main prediction.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model

        self.query_embed = nn.Embedding(cfg.n_track_queries, d)
        self.layers = nn.ModuleList([
            BidirectionalCrossAttentionLayer(d, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_decoder_layers)
        ])
        self.query_norm = nn.LayerNorm(d)
        self.memory_norm = nn.LayerNorm(d)

        self.class_head = nn.Linear(d, 1)
        self.param_head = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, cfg.n_track_params)
        )
        self.mask_embed_head = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, cfg.d_mask)
        )
        self.hit_mask_proj = nn.Linear(d, cfg.d_mask, bias=False)
        self.logit_scale = cfg.logit_scale

    def _predict(
        self, queries: torch.Tensor, memory: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_n = self.query_norm(queries)
        m_n = self.memory_norm(memory)
        class_logits = self.class_head(q_n)                  # (N_q, 1)
        track_params = self.param_head(q_n)                  # (N_q, n_params)
        mask_embeds = self.mask_embed_head(q_n)              # (N_q, d_mask)
        hit_feats = self.hit_mask_proj(m_n)                  # (N_hits, d_mask)
        mask_logits = self.logit_scale * (mask_embeds @ hit_feats.T)
        return class_logits, track_params, mask_logits

    def forward(
        self, hit_embeddings: torch.Tensor  # (N_hits, d_model)
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        queries = self.query_embed.weight
        memory = hit_embeddings

        all_preds: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        attn_mask: torch.Tensor | None = None  # first layer attends everywhere

        for layer in self.layers:
            queries, memory = layer(queries, memory, attn_mask=attn_mask)
            preds = self._predict(queries, memory)
            all_preds.append(preds)

            # Mask attention for the next layer; detached — no gradient
            # flows through the mask selection.
            with torch.no_grad():
                attend = preds[2].detach().sigmoid() >= 0.5   # (N_q, N_hits)
                empty = ~attend.any(dim=-1, keepdim=True)     # (N_q, 1)
                attn_mask = attend | empty

        return all_preds

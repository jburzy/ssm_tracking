"""Standard tracking metrics computed from model predictions.

    efficiency     = fraction of true target tracks matched by >= 1 predicted
                     track with mask IoU >= threshold
    fake_rate      = fraction of predicted tracks not matched to any true track
    duplicate_rate = extra predictions per matched true track
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class TrackingMetrics(NamedTuple):
    efficiency: float
    fake_rate: float
    duplicate_rate: float


def compute_metrics(
    mask_logits: torch.Tensor,    # (N_q, N_hits)  raw logits
    class_logits: torch.Tensor,   # (N_q, 1)       raw logits
    hit_track_ids: torch.Tensor,  # (N_hits,)      -1 = noise
    class_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> TrackingMetrics:
    """Compute efficiency, fake rate, and duplicate rate for one event."""
    device = mask_logits.device
    T = int(hit_track_ids.max().item()) + 1 if hit_track_ids.max() >= 0 else 0

    pred_indices = (
        torch.sigmoid(class_logits.squeeze(-1)) >= class_threshold
    ).nonzero(as_tuple=True)[0]
    P = len(pred_indices)

    if T == 0:
        return TrackingMetrics(1.0, float(P > 0), 0.0)
    if P == 0:
        return TrackingMetrics(0.0, 0.0, 0.0)

    true_masks = (
        hit_track_ids.unsqueeze(0) == torch.arange(T, device=device).unsqueeze(1)
    )  # (T, N_hits)
    pred_bin = torch.sigmoid(mask_logits[pred_indices]) >= 0.5  # (P, N_hits)

    # IoU matrix (P, T), chunked over T to bound memory
    true_sum = true_masks.sum(dim=-1).float()
    pred_sum = pred_bin.sum(dim=-1).float()
    chunk = 128
    iou_parts = []
    for start in range(0, T, chunk):
        tm = true_masks[start:start + chunk].float()
        inter = pred_bin.float() @ tm.T
        union = pred_sum.unsqueeze(1) + true_sum[start:start + chunk].unsqueeze(0) - inter
        iou_parts.append(inter / (union + 1e-6))
    iou = torch.cat(iou_parts, dim=-1)

    matched = iou >= iou_threshold  # (P, T)

    efficiency = matched.any(dim=0).float().mean().item()
    fake_rate = (~matched.any(dim=1)).float().mean().item()

    preds_per_true = matched.int().sum(dim=0)
    n_duplicates = (preds_per_true - 1).clamp(min=0).sum().item()
    n_matched_preds = matched.any(dim=1).sum().item()
    duplicate_rate = n_duplicates / max(n_matched_preds, 1)

    return TrackingMetrics(efficiency, fake_rate, duplicate_rate)

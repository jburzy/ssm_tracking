"""Hungarian-matching loss for MaskFormer-style track reconstruction.

Matching
--------
For each event we solve a minimum-cost bipartite matching between N_q
predicted track queries and T true tracks (T << N_q in general). The cost
matrix (N_q x T) is

    cost[i, j] = - class_prob[i]                 (reward confident queries)
                 - mask_iou[i, j]                 (reward high mask overlap)
                 + 0.5 * L1(pred_params[i], true_params[j])

Auxiliary losses
----------------
The decoder returns per-layer predictions; Hungarian matching runs
independently at each layer and the losses are averaged, giving every
decoder layer a direct training signal.

Mask loss
---------
Dice (weight ~2) + Focal-BCE (weight ~100). The tracking task has extreme
positive-class sparsity (tens of positive hits out of tens of thousands per
query); Dice alone has vanishing gradients for saturated false positives,
while focal-BCE keeps them large and down-weights easy negatives.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .config import ModelConfig, TrainingConfig


def _mask_iou(pred_probs: torch.Tensor, true_masks: torch.Tensor,
              chunk: int = 128) -> torch.Tensor:
    """Soft IoU between predicted probabilities (N_q, N_hits) and binary
    true masks (T, N_hits); returns (N_q, T). Chunked over T."""
    T = true_masks.shape[0]
    pred_sum = pred_probs.sum(dim=-1)          # (N_q,)
    true_sum = true_masks.sum(dim=-1).float()  # (T,)

    parts = []
    for start in range(0, T, chunk):
        tm = true_masks[start:start + chunk].float()
        inter = pred_probs @ tm.T
        ts = true_sum[start:start + chunk]
        union = pred_sum.unsqueeze(1) + ts.unsqueeze(0) - inter
        parts.append(inter / (union + 1e-6))
    return torch.cat(parts, dim=-1)


def _dice_loss(logits: torch.Tensor, true_masks: torch.Tensor,
               smooth: float = 1.0, chunk: int = 32) -> torch.Tensor:
    M = logits.shape[0]
    if M == 0:
        return logits.sum() * 0.0
    total = torch.zeros((), device=logits.device, dtype=torch.float32)
    for start in range(0, M, chunk):
        lg = logits[start:start + chunk].float()
        tm = true_masks[start:start + chunk].float()
        pred = torch.sigmoid(lg)
        inter = (pred * tm).sum(dim=-1)
        union = pred.sum(dim=-1) + tm.sum(dim=-1)
        dice = (2 * inter + smooth) / (union + smooth)
        total = total + (1 - dice).sum()
    return total / M


def _focal_bce_loss(logits: torch.Tensor, true_masks: torch.Tensor,
                    gamma: float = 2.0, alpha: float | None = None,
                    chunk: int = 32) -> torch.Tensor:
    """Focal BCE with optional alpha class balancing.

    alpha weights true hits by alpha and background hits by (1 - alpha);
    with ~20 positives in ~60k hits, alpha ~0.9 raises the price of the
    "predict nothing" solution. None = unweighted (legacy behaviour).
    """
    M = logits.shape[0]
    if M == 0:
        return logits.sum() * 0.0
    total = torch.zeros((), device=logits.device, dtype=torch.float32)
    for start in range(0, M, chunk):
        lg = logits[start:start + chunk].float()
        tm = true_masks[start:start + chunk].float()
        pred = torch.sigmoid(lg)
        ce = F.binary_cross_entropy_with_logits(lg, tm, reduction="none")
        p_t = pred * tm + (1 - pred) * (1 - tm)
        focal = ce * (1 - p_t) ** gamma
        if alpha is not None:
            focal = focal * (alpha * tm + (1 - alpha) * (1 - tm))
        total = total + focal.mean(dim=-1).sum()
    return total / M


class TrackingLoss(nn.Module):
    def __init__(self, train_cfg: TrainingConfig, model_cfg: ModelConfig):
        super().__init__()
        self.lambda_class = train_cfg.lambda_class
        self.lambda_mask_dice = train_cfg.lambda_mask_dice
        self.lambda_mask_focal = train_cfg.lambda_mask_focal
        self.focal_alpha = train_cfg.focal_alpha
        self.lambda_param = train_cfg.lambda_param
        self.no_track_weight = train_cfg.no_track_weight
        self.register_buffer(
            "param_norm", torch.tensor(train_cfg.param_norm, dtype=torch.float32)
        )

    @torch.no_grad()
    def _cost_matrix(
        self,
        class_logits: torch.Tensor,  # (N_q, 1)
        track_params: torch.Tensor,  # (N_q, P)
        mask_logits: torch.Tensor,   # (N_q, N_hits)
        true_params: torch.Tensor,   # (T, P)
        true_masks: torch.Tensor,    # (T, N_hits) bool
    ) -> torch.Tensor:
        N_q, T = class_logits.shape[0], true_params.shape[0]
        cost_class = -torch.sigmoid(class_logits.squeeze(-1)).unsqueeze(1).expand(N_q, T)
        cost_mask = -_mask_iou(mask_logits.sigmoid(), true_masks)
        norm = self.param_norm.unsqueeze(0)
        cost_param = torch.cdist(track_params / norm, true_params / norm, p=1)
        return (cost_class + cost_mask + 0.5 * cost_param).cpu().float()

    def _single_layer_loss(
        self,
        class_logits: torch.Tensor,
        track_params: torch.Tensor,
        mask_logits: torch.Tensor,
        true_masks: torch.Tensor,
        true_params: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        N_q = class_logits.shape[0]
        T = true_params.shape[0]

        if T == 0:
            loss_class = F.binary_cross_entropy_with_logits(
                class_logits.squeeze(-1),
                torch.zeros(N_q, device=device),
                reduction="mean",
            )
            return self.lambda_class * loss_class, {"loss_class": loss_class.item()}

        cost = self._cost_matrix(
            class_logits, track_params, mask_logits, true_params, true_masks
        )
        row_idx, col_idx = linear_sum_assignment(cost.numpy())
        row_idx = torch.as_tensor(row_idx, dtype=torch.long, device=device)
        col_idx = torch.as_tensor(col_idx, dtype=torch.long, device=device)

        # Classification: matched queries are positives
        class_targets = torch.zeros(N_q, device=device)
        class_targets[row_idx] = 1.0
        weights = torch.full((N_q,), self.no_track_weight, device=device)
        weights[row_idx] = 1.0
        loss_class = F.binary_cross_entropy_with_logits(
            class_logits.squeeze(-1), class_targets, weight=weights, reduction="mean"
        )

        loss_mask = (
            self.lambda_mask_dice * _dice_loss(mask_logits[row_idx], true_masks[col_idx])
            + self.lambda_mask_focal * _focal_bce_loss(
                mask_logits[row_idx], true_masks[col_idx], alpha=self.focal_alpha
            )
        )

        norm = self.param_norm.to(device)
        loss_param = F.l1_loss(track_params[row_idx] / norm, true_params[col_idx] / norm)

        total = (
            self.lambda_class * loss_class
            + loss_mask
            + self.lambda_param * loss_param
        )
        return total, {
            "loss_class": loss_class.item(),
            "loss_mask": loss_mask.item(),
            "loss_param": loss_param.item(),
            "n_matched": float(len(row_idx)),
        }

    def forward(
        self,
        all_predictions: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        hit_track_ids: torch.Tensor,  # (N_hits,) int64, -1 = noise
        true_params: torch.Tensor,    # (T, P)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Return (total_loss, loss_dict) averaged over all decoder layers."""
        T = true_params.shape[0]
        device = true_params.device

        true_masks = (
            hit_track_ids.unsqueeze(0)
            == torch.arange(T, device=device).unsqueeze(1)
        )  # (T, N_hits)

        n_layers = len(all_predictions)
        total_loss = torch.zeros((), device=device)
        agg = {"loss_class": 0.0, "loss_mask": 0.0, "loss_param": 0.0, "n_matched": 0.0}

        for class_logits, track_params, mask_logits in all_predictions:
            layer_loss, layer_dict = self._single_layer_loss(
                class_logits, track_params, mask_logits, true_masks, true_params, device
            )
            total_loss = total_loss + layer_loss / n_layers
            for k in agg:
                agg[k] += layer_dict.get(k, 0.0) / n_layers

        agg["loss"] = total_loss.item()
        return total_loss, agg

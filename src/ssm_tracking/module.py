"""LightningModule tying together encoder, Mamba backbone, head, and loss."""

from __future__ import annotations

import torch
from lightning import LightningModule

from .config import ExperimentConfig
from .loss import TrackingLoss
from .metrics import compute_metrics
from .models import HitEncoder, MambaBackbone, TrackQueryHead


class SSMTrackingModule(LightningModule):
    def __init__(self, cfg: ExperimentConfig):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters()

        self.encoder = HitEncoder(cfg.model)
        self.backbone = MambaBackbone(cfg.model)
        self.head = TrackQueryHead(cfg.model)
        self.loss_fn = TrackingLoss(cfg.training, cfg.model)

    def forward(self, batch: dict):
        hit_emb = self.encoder(
            batch["hit_features"], batch["hit_region"], batch["hit_layer"]
        )
        # Hits arrive pre-sorted (by eta or phi, per data.hit_order) — the SSM ordering.
        hit_emb = self.backbone(hit_emb)
        return self.head(hit_emb)

    def training_step(self, batch: dict, batch_idx: int):
        all_preds = self(batch)
        loss, loss_dict = self.loss_fn(
            all_preds, batch["hit_track_ids"], batch["track_params"]
        )
        self.log_dict(
            {f"train/{k}": v for k, v in loss_dict.items()},
            prog_bar=True, on_step=True, on_epoch=True, batch_size=1,
        )
        return loss

    def validation_step(self, batch: dict, batch_idx: int):
        all_preds = self(batch)
        loss, loss_dict = self.loss_fn(
            all_preds, batch["hit_track_ids"], batch["track_params"]
        )
        class_logits, _, mask_logits = all_preds[-1]
        metrics = compute_metrics(mask_logits, class_logits, batch["hit_track_ids"])
        self.log_dict(
            {
                **{f"val/{k}": v for k, v in loss_dict.items()},
                "val/efficiency": metrics.efficiency,
                "val/fake_rate": metrics.fake_rate,
                "val/duplicate_rate": metrics.duplicate_rate,
            },
            prog_bar=True, on_epoch=True, batch_size=1,
        )
        # Underscore key for ModelCheckpoint — slash in filename creates dirs
        self.log("val_loss", loss, on_epoch=True, batch_size=1)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.cfg.training.lr,
            weight_decay=self.cfg.training.weight_decay,
        )

        warmup = self.cfg.training.warmup_steps

        def lr_lambda(step: int) -> float:
            return min(1.0, float(step + 1) / warmup) if warmup > 0 else 1.0

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

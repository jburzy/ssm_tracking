"""Training entry point.

Usage
-----
    ssm-tracking-train --config configs/trackml_pixel.yaml \
        --set data.max_events=200 training.max_epochs=20

or equivalently ``python -m ssm_tracking.train ...``. Any config field can
be overridden with dotted ``--set key=value`` pairs.
"""

from __future__ import annotations

# comet_ml must be imported before torch for full auto-logging
try:
    import comet_ml  # noqa: F401
except ImportError:
    pass

import argparse
from pathlib import Path
from typing import Any, Dict

import lightning as L
import torch
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)

from .config import ExperimentConfig, load_config
from .data import TrackingDataModule
from .module import SSMTrackingModule

torch.set_float32_matmul_precision("high")


def _parse_override(kv: str) -> tuple[str, Any]:
    key, _, raw = kv.partition("=")
    if not _:
        raise argparse.ArgumentTypeError(f"override '{kv}' is not key=value")
    try:
        import yaml
        value = yaml.safe_load(raw)
    except Exception:
        value = raw
    # YAML 1.1 reads "1e-4" (no dot) as a string — coerce numeric-looking strings
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                pass
    return key, value


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the SSM tracking model")
    p.add_argument("--config", type=str, default=None,
                   help="Path to a YAML config (see configs/)")
    p.add_argument("--set", dest="overrides", nargs="*", default=[],
                   metavar="KEY=VALUE",
                   help="Dotted config overrides, e.g. data.max_events=100")
    p.add_argument("--devices", type=int, default=1)
    return p.parse_args()


def build_logger(cfg: ExperimentConfig):
    """Return a Comet logger when requested and available, else TensorBoard.

    Comet needs an API key (COMET_API_KEY env var or ~/.comet.config).
    """
    if cfg.logger == "comet":
        try:
            from lightning.pytorch.loggers import CometLogger
            return CometLogger(
                project=cfg.comet_project,
                name=cfg.experiment_name,
            )
        except Exception as e:  # missing comet_ml, no API key, ...
            print(f"[warn] CometLogger unavailable ({e}); using TensorBoard")

    from lightning.pytorch.loggers import TensorBoardLogger
    return TensorBoardLogger(save_dir=cfg.log_dir, name=cfg.experiment_name)


def build_trainer(cfg: ExperimentConfig, devices: int = 1) -> L.Trainer:
    ckpt_dir = Path(cfg.checkpoint_dir) / cfg.experiment_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    return L.Trainer(
        logger=build_logger(cfg),
        val_check_interval=cfg.training.val_check_interval,
        max_epochs=cfg.training.max_epochs,
        precision="bf16-mixed" if cfg.training.mixed_precision else "32",
        gradient_clip_val=cfg.training.grad_clip,
        log_every_n_steps=cfg.training.log_every_n_steps,
        default_root_dir=str(Path(cfg.log_dir) / cfg.experiment_name),
        devices=devices,
        callbacks=[
            ModelCheckpoint(
                dirpath=str(ckpt_dir),
                filename="{epoch:02d}-{val_loss:.3f}",
                monitor="val_loss",
                mode="min",
                save_top_k=3,
            ),
            LearningRateMonitor(logging_interval="step"),
            EarlyStopping(
                monitor="val_loss",
                patience=cfg.training.early_stopping_patience,
                mode="min",
            ),
        ],
    )


def main():
    args = _parse_args()
    overrides: Dict[str, Any] = dict(_parse_override(kv) for kv in args.overrides)
    cfg = load_config(args.config, overrides)

    model = SSMTrackingModule(cfg)
    datamodule = TrackingDataModule(cfg.data, cfg.training)
    trainer = build_trainer(cfg, devices=args.devices)
    trainer.fit(model, datamodule)


if __name__ == "__main__":
    main()

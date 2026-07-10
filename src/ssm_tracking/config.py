"""Configuration dataclasses, YAML-loadable with CLI overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class DataConfig:
    # Which loader to use: "trackml" or "colliderml"
    dataset: str = "trackml"
    # Root directory of the raw dataset on disk
    data_dir: str = "/ourdisk/hpc/ouhep/jburzyns/dont_archive/TrackML"

    # ----- event / hit selection (common) -----
    max_events: Optional[int] = None       # None = all discovered events
    max_hits: Optional[int] = None         # subsample cap per event; None = no cap
    min_pt: float = 1.0                    # GeV: particles below are labelled noise
    min_track_hits: int = 3                # min hits (in selected subsystem) per target track
    charged_only: bool = True
    val_fraction: float = 0.1
    seed: int = 42

    # Hit ordering for the SSM sequence: "eta" (pseudorapidity, ascending)
    # or "phi" (azimuthal angle in (-pi, pi], ascending).
    hit_order: str = "eta"

    # ----- feature normalisation scales (mm) -----
    # Defaults cover the pixel systems; widen when adding strips.
    r_scale: float = 200.0
    z_scale: float = 1600.0
    eta_scale: float = 4.0

    # ----- TrackML-specific -----
    # Detector volumes to keep. Pixel system = volumes 7 (endcap -z),
    # 8 (barrel), 9 (endcap +z). Extend with 12,13,14,16,17,18 for strips.
    trackml_volumes: List[int] = field(default_factory=lambda: [7, 8, 9])
    # Optional explicit archive/directory names relative to data_dir. None =
    # auto-discover train_[1-5].zip (falling back to train_sample.zip).
    trackml_sources: Optional[List[str]] = None

    # ----- ColliderML-specific -----
    colliderml_dataset_id: str = "CERN__ColliderML-Release-1"
    colliderml_channel: str = "ttbar"
    colliderml_pileup: str = "pu200"
    colliderml_split: str = "train"
    # Detector codes to keep. Pixel system = 0 (endcap -z), 1 (barrel),
    # 2 (endcap +z); 3-5 = short strips, 6-8 = long strips.
    colliderml_detectors: List[int] = field(default_factory=lambda: [0, 1, 2])
    colliderml_primary_only: bool = True
    shard_cache_size: int = 4


@dataclass
class ModelConfig:
    d_model: int = 128
    n_layers: int = 8              # number of bidirectional Mamba blocks
    dropout: float = 0.1

    # Categorical vocab sizes; must cover the region/layer indices the chosen
    # dataset emits (TrackML pixel: 3 regions x 7 layers; ColliderML: 9 x 15).
    n_regions: int = 16
    n_layer_ids: int = 16
    region_embed_dim: int = 16
    layer_embed_dim: int = 16

    # Mamba block hyperparameters
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 2

    # MaskFormer-style decoder head
    n_decoder_layers: int = 4
    n_heads: int = 8
    d_ff: int = 512
    n_track_queries: int = 512
    d_mask: int = 64
    n_track_params: int = 5        # [d0, z0, theta, phi, q/p]
    logit_scale: float = 1.0


@dataclass
class TrainingConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-4
    max_epochs: int = 50
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    mixed_precision: bool = True
    num_workers: int = 4
    log_every_n_steps: int = 10
    early_stopping_patience: int = 10

    # Hungarian-matching loss weights
    lambda_class: float = 2.0
    lambda_mask_dice: float = 2.0
    lambda_mask_focal: float = 100.0
    lambda_param: float = 1.0
    no_track_weight: float = 0.1
    # Alpha class balancing in the focal mask loss: true hits weighted by
    # alpha, background by (1 - alpha). None = off (legacy behaviour).
    focal_alpha: Optional[float] = None
    # Run validation (and checkpointing) this often: fraction of an epoch
    # (float < 1.0) or every epoch (1.0). Long epochs want e.g. 0.25.
    val_check_interval: float = 1.0
    # Optimizer: "lion" (default; sign-momentum — use ~2-5x smaller lr and
    # smaller weight decay than AdamW) or "adamw"
    optimizer: str = "lion"
    # LR schedule: "warmup" (linear warmup, then constant) or "onecycle"
    # (rise from lr/div_factor to lr, anneal back; peak lr = lr)
    lr_schedule: str = "warmup"
    onecycle_div_factor: float = 5.0
    # Normalisation scales for [d0(mm), z0(mm), theta, phi, q/p(GeV^-1)]
    param_norm: List[float] = field(
        default_factory=lambda: [50.0, 200.0, 3.14159, 3.14159, 2.0]
    )


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment_name: str = "ssm-tracking"
    log_dir: str = "runs"
    checkpoint_dir: str = "checkpoints"
    # Experiment logger: "comet" (falls back to TensorBoard if comet_ml is
    # missing or unconfigured) or "tensorboard".
    logger: str = "comet"
    comet_project: str = "ssm-tracking"


def _build_dataclass(cls, values: Dict[str, Any]):
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise KeyError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path | None = None,
                overrides: Dict[str, Any] | None = None) -> ExperimentConfig:
    """Build an ExperimentConfig from a YAML file plus flat dotted overrides.

    YAML layout mirrors the dataclasses::

        data:      {dataset: trackml, ...}
        model:     {d_model: 128, ...}
        training:  {lr: 1e-4, ...}
        experiment_name: my-run

    Overrides use dotted keys, e.g. {"data.max_events": 100}.
    """
    raw: Dict[str, Any] = {}
    if path is not None:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}

    for key, value in (overrides or {}).items():
        parts = key.split(".")
        node = raw
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value

    return ExperimentConfig(
        data=_build_dataclass(DataConfig, raw.pop("data", {})),
        model=_build_dataclass(ModelConfig, raw.pop("model", {})),
        training=_build_dataclass(TrainingConfig, raw.pop("training", {})),
        **raw,
    )

"""LightningDataModule with a dataset factory over the supported loaders."""

from __future__ import annotations

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, random_split

from ..config import DataConfig, TrainingConfig
from .collate import collate_single_event


def build_dataset(cfg: DataConfig) -> Dataset:
    """Instantiate the dataset named by cfg.dataset."""
    if cfg.dataset == "trackml":
        from .trackml import TrackMLDataset
        return TrackMLDataset(cfg)
    if cfg.dataset == "colliderml":
        from .colliderml import ColliderMLDataset
        return ColliderMLDataset(cfg)
    raise ValueError(
        f"Unknown dataset '{cfg.dataset}' (expected 'trackml' or 'colliderml')"
    )


class TrackingDataModule(LightningDataModule):
    def __init__(self, data_cfg: DataConfig, train_cfg: TrainingConfig):
        super().__init__()
        self.data_cfg = data_cfg
        self.train_cfg = train_cfg

    def setup(self, stage: str | None = None):
        full = build_dataset(self.data_cfg)
        n_val = max(1, int(len(full) * self.data_cfg.val_fraction))
        n_train = len(full) - n_val
        self.train_ds, self.val_ds = random_split(
            full, [n_train, n_val],
            generator=torch.Generator().manual_seed(self.data_cfg.seed),
        )

    def _loader(self, ds: Dataset, shuffle: bool) -> DataLoader:
        nw = self.train_cfg.num_workers
        return DataLoader(
            ds,
            batch_size=1,
            shuffle=shuffle,
            num_workers=nw,
            collate_fn=collate_single_event,
            pin_memory=(nw > 0),
            persistent_workers=(nw > 0),
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_ds, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_ds, shuffle=False)

"""ColliderML dataset loader (parquet shards, HuggingFace layout).

Loading strategy (adapted from the trackformer reference implementation):
- Shard paths are discovered at init via glob.
- A process-level LRU cache keeps recently-read parquet shards in memory;
  each DataLoader worker process has an independent cache that naturally
  specialises on the shard slice the worker is assigned.
- At __getitem__ the cached shard DataFrame is filtered to the target
  event_id, list columns are exploded to row-per-hit / row-per-particle,
  hits are filtered to the requested detector codes, features and labels
  are built, and hits are sorted by eta.

Hit-particle association: tracker_hits.particle_id == particles.particle_id
within the same event_id. ColliderML provides true perigee parameters
(perigee_d0, perigee_z0) directly.
"""

from __future__ import annotations

import glob
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from ..config import DataConfig
from . import event as ev

# ColliderML layer_id runs 2..16 -> shifted to 0..14
_LAYER_OFFSET = 2
_N_LAYER_IDS = 15
_N_DETECTOR_CODES = 9


# ---------------------------------------------------------------------------
# Process-level shard cache
# ---------------------------------------------------------------------------

class _ShardCache:
    """LRU cache for polars DataFrames read from parquet shards."""

    def __init__(self, max_size: int = 4):
        self._cache: OrderedDict[str, pl.DataFrame] = OrderedDict()
        self._max_size = max_size

    def get(self, path: str) -> pl.DataFrame:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        df = pl.read_parquet(path)
        self._cache[path] = df
        if len(self._cache) > self._max_size:
            self._cache.popitem(last=False)
        return df


_PROCESS_CACHE: Optional[_ShardCache] = None


def _shard_cache(max_size: int) -> _ShardCache:
    global _PROCESS_CACHE
    if _PROCESS_CACHE is None:
        _PROCESS_CACHE = _ShardCache(max_size)
    return _PROCESS_CACHE


def _discover_shards(cfg: DataConfig, obj: str) -> List[Path]:
    config_name = f"{cfg.colliderml_channel}_{cfg.colliderml_pileup}_{obj}"
    pattern = (
        f"{cfg.data_dir}/{cfg.colliderml_dataset_id}/{config_name}"
        f"/data/{config_name}/{cfg.colliderml_split}-*.parquet"
    )
    return sorted(Path(p) for p in glob.glob(pattern))


def _explode(df: pl.DataFrame) -> pl.DataFrame:
    """Explode all list columns (everything except event_id) in lock-step."""
    list_cols = [c for c, dt in df.schema.items()
                 if c != "event_id" and isinstance(dt, pl.List)]
    # empty_as_null=False: a zero-hit event explodes to zero rows, not one null row
    return df.explode(list_cols, empty_as_null=False)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ColliderMLDataset(Dataset):
    """Yields one ColliderML event at a time in the common sample format."""

    def __init__(self, cfg: DataConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.detectors = list(cfg.colliderml_detectors)
        self.detector_to_region = {d: i for i, d in enumerate(self.detectors)}

        hits_shards = _discover_shards(cfg, "tracker_hits")
        parts_shards = _discover_shards(cfg, "particles")
        if not hits_shards:
            raise FileNotFoundError(
                f"No tracker_hits shards found under {cfg.data_dir}"
            )
        if len(hits_shards) != len(parts_shards):
            raise ValueError(
                f"Shard count mismatch: {len(hits_shards)} hits vs "
                f"{len(parts_shards)} particles shards"
            )

        self.event_index: List[Tuple[Path, Path, int]] = []
        for hp, pp in zip(hits_shards, parts_shards):
            ids = pq.read_table(str(hp), columns=["event_id"])["event_id"].to_pylist()
            for eid in ids:
                self.event_index.append((hp, pp, int(eid)))
            if cfg.max_events is not None and len(self.event_index) >= cfg.max_events:
                break
        if cfg.max_events is not None:
            self.event_index = self.event_index[: cfg.max_events]

    @property
    def n_regions(self) -> int:
        return len(self.detectors)

    @property
    def n_layer_ids(self) -> int:
        return _N_LAYER_IDS

    def __len__(self) -> int:
        return len(self.event_index)

    def _select_target_pids(self, parts: pl.DataFrame) -> Set[int]:
        mask = np.ones(len(parts), dtype=bool)
        if self.cfg.charged_only:
            mask &= np.abs(parts["charge"].to_numpy()) > 0
        if self.cfg.colliderml_primary_only:
            mask &= parts["primary"].to_numpy().astype(bool)
        if self.cfg.min_pt > 0:
            px = parts["px"].to_numpy().astype(np.float64)
            py = parts["py"].to_numpy().astype(np.float64)
            mask &= np.sqrt(px * px + py * py) > self.cfg.min_pt
        return set(parts["particle_id"].to_numpy()[mask].tolist())

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        hits_path, parts_path, event_id = self.event_index[idx]
        cache = _shard_cache(self.cfg.shard_cache_size)

        hits = _explode(
            cache.get(str(hits_path)).filter(pl.col("event_id") == event_id)
        )
        parts = _explode(
            cache.get(str(parts_path)).filter(pl.col("event_id") == event_id)
        )

        # Keep only the selected detector codes (pixel by default)
        hits = hits.filter(pl.col("detector").is_in(self.detectors))

        features, eta, phi = ev.hit_features(
            hits["x"].to_numpy(), hits["y"].to_numpy(), hits["z"].to_numpy(),
            self.cfg.r_scale, self.cfg.z_scale, self.cfg.eta_scale,
        )
        det = hits["detector"].to_numpy().astype(np.int64)
        region = np.array(
            [self.detector_to_region[int(d)] for d in det], dtype=np.int64
        )
        layer = np.clip(
            hits["layer_id"].to_numpy().astype(np.int64) - _LAYER_OFFSET,
            0, _N_LAYER_IDS - 1,
        )
        hit_pids = hits["particle_id"].to_numpy()

        target_pids = self._select_target_pids(parts)
        hit_track_ids, recon_pids = ev.build_track_labels(
            hit_pids, target_pids, self.cfg.min_track_hits
        )

        if self.cfg.max_hits is not None and len(features) > self.cfg.max_hits:
            keep = ev.subsample_hits(self.rng, self.cfg.max_hits, hit_track_ids)
            features, eta, phi = features[keep], eta[keep], phi[keep]
            region, layer = region[keep], layer[keep]
            hit_track_ids = hit_track_ids[keep]
            hit_track_ids, recon_pids = ev.remap_after_subsample(
                hit_track_ids, recon_pids, self.cfg.min_track_hits
            )

        track_params = ev.track_params_from_kinematics(
            recon_pids,
            parts["particle_id"].to_numpy(),
            parts["px"].to_numpy().astype(np.float64),
            parts["py"].to_numpy().astype(np.float64),
            parts["pz"].to_numpy().astype(np.float64),
            parts["charge"].to_numpy().astype(np.float64),
            parts["perigee_d0"].to_numpy().astype(np.float64),
            parts["perigee_z0"].to_numpy().astype(np.float64),
        )

        return ev.assemble_event(
            event_id, features, eta, phi, region, layer, hit_track_ids,
            track_params, hit_order=self.cfg.hit_order,
        )

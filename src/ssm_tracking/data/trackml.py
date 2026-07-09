"""TrackML dataset loader.

Reads events directly from the Kaggle zip archives (train_1..5.zip /
train_sample.zip) or from directories of extracted CSVs — no unpacking of
the ~80 GB training set required. Each event consists of

    <prefix>-hits.csv       hit_id, x, y, z, volume_id, layer_id, module_id
    <prefix>-truth.csv      hit_id, particle_id, t{x,y,z}, tp{x,y,z}, weight
    <prefix>-particles.csv  particle_id, v{x,y,z}, p{x,y,z}, q, nhits

Pixel system = volume_id in {7, 8, 9} (8 = barrel, 7/9 = endcaps); layer_id
takes even values 2..14, mapped to contiguous 0..6.

Track parameters: TrackML provides the production vertex and momentum
rather than perigee parameters, so we use the straight-line approximations
    d0 = (vx*py - vy*px) / pT   (signed transverse impact parameter)
    z0 = vz
which are accurate for the high-pT tracks targeted here.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import IO, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import DataConfig
from . import event as ev

# TrackML layer_ids are even values starting at 2
_LAYER_DIVISOR = 2

# ---------------------------------------------------------------------------
# Event sources: zip archives or extracted directories
# ---------------------------------------------------------------------------


class _ZipSource:
    """Lazily-opened zip archive holding many events.

    The ZipFile handle is opened per-process (DataLoader workers fork after
    dataset construction) and re-opened if the pid changes.
    """

    def __init__(self, path: Path):
        self.path = path
        self._zf: Optional[zipfile.ZipFile] = None
        self._pid: Optional[int] = None

    def _handle(self) -> zipfile.ZipFile:
        if self._zf is None or self._pid != os.getpid():
            self._zf = zipfile.ZipFile(self.path)
            self._pid = os.getpid()
        return self._zf

    def list_event_prefixes(self) -> List[str]:
        suffix = "-hits.csv"
        return sorted(
            name[: -len(suffix)]
            for name in self._handle().namelist()
            if name.endswith(suffix)
        )

    def open(self, member: str) -> IO[bytes]:
        return self._handle().open(member)


class _DirSource:
    """Directory containing extracted event CSVs."""

    def __init__(self, path: Path):
        self.path = path

    def list_event_prefixes(self) -> List[str]:
        return sorted(
            str(p.relative_to(self.path))[: -len("-hits.csv")]
            for p in self.path.rglob("event*-hits.csv")
        )

    def open(self, member: str) -> IO[bytes]:
        return open(self.path / member, "rb")


def _discover_sources(cfg: DataConfig) -> List[_ZipSource | _DirSource]:
    root = Path(cfg.data_dir)

    if cfg.trackml_sources:
        paths = [root / s for s in cfg.trackml_sources]
    else:
        # Prefer the full training archives; fall back to train_sample.zip
        # (its 100 events are a subset of train_1, so never mix the two).
        paths = sorted(root.rglob("train_[0-9].zip"))
        if not paths:
            paths = sorted(root.rglob("train_sample.zip"))
        if not paths and list(root.rglob("event*-hits.csv")):
            paths = [root]

    if not paths:
        raise FileNotFoundError(
            f"No TrackML sources (train_*.zip or event CSVs) found under {root}"
        )

    sources: List[_ZipSource | _DirSource] = []
    for p in paths:
        if p.is_dir():
            sources.append(_DirSource(p))
        elif p.suffix == ".zip":
            sources.append(_ZipSource(p))
        else:
            raise ValueError(f"Unsupported TrackML source: {p}")
    return sources


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class TrackMLDataset(Dataset):
    """Yields one TrackML event at a time in the common sample format."""

    def __init__(self, cfg: DataConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.volumes = list(cfg.trackml_volumes)
        self.volume_to_region = {v: i for i, v in enumerate(self.volumes)}

        sources = _discover_sources(cfg)
        self.event_index: List[Tuple[int, str]] = []  # (source idx, prefix)
        for si, src in enumerate(sources):
            for prefix in src.list_event_prefixes():
                self.event_index.append((si, prefix))
            if cfg.max_events is not None and len(self.event_index) >= cfg.max_events:
                break
        if cfg.max_events is not None:
            self.event_index = self.event_index[: cfg.max_events]
        self.sources = sources

    # region/layer vocabulary sizes for model configuration
    @property
    def n_regions(self) -> int:
        return len(self.volumes)

    @property
    def n_layer_ids(self) -> int:
        return 7  # layer_id 2..14 (even) -> 0..6

    def __len__(self) -> int:
        return len(self.event_index)

    def _read_csv(self, source, member: str, columns: List[str]) -> pd.DataFrame:
        with source.open(member) as f:
            return pd.read_csv(f, usecols=columns)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        source_idx, prefix = self.event_index[idx]
        src = self.sources[source_idx]
        event_id = int(Path(prefix).name.replace("event", ""))

        hits = self._read_csv(
            src, f"{prefix}-hits.csv",
            ["hit_id", "x", "y", "z", "volume_id", "layer_id"],
        )
        truth = self._read_csv(
            src, f"{prefix}-truth.csv", ["hit_id", "particle_id"]
        )
        parts = self._read_csv(
            src, f"{prefix}-particles.csv",
            ["particle_id", "vx", "vy", "vz", "px", "py", "pz", "q"],
        )

        # Keep only the selected subsystem (pixel by default)
        hits = hits[hits["volume_id"].isin(self.volumes)]
        hits = hits.merge(truth, on="hit_id", how="left")
        hit_pids = hits["particle_id"].fillna(0).to_numpy(dtype=np.int64)

        features, eta, phi = ev.hit_features(
            hits["x"].to_numpy(), hits["y"].to_numpy(), hits["z"].to_numpy(),
            self.cfg.r_scale, self.cfg.z_scale, self.cfg.eta_scale,
        )
        region = (
            hits["volume_id"].map(self.volume_to_region).to_numpy(dtype=np.int64)
        )
        layer = np.clip(
            hits["layer_id"].to_numpy(dtype=np.int64) // _LAYER_DIVISOR - 1,
            0, self.n_layer_ids - 1,
        )

        # ----- target particle selection -----
        px = parts["px"].to_numpy(dtype=np.float64)
        py = parts["py"].to_numpy(dtype=np.float64)
        pt = np.sqrt(px * px + py * py)
        mask = pt > self.cfg.min_pt
        if self.cfg.charged_only:
            mask &= parts["q"].to_numpy(dtype=np.float64) != 0
        pids = parts["particle_id"].to_numpy(dtype=np.int64)
        # particle_id 0 is noise by convention
        target_pids = set(pids[mask & (pids != 0)].tolist())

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

        # ----- track parameters -----
        vx = parts["vx"].to_numpy(dtype=np.float64)
        vy = parts["vy"].to_numpy(dtype=np.float64)
        vz = parts["vz"].to_numpy(dtype=np.float64)
        pz = parts["pz"].to_numpy(dtype=np.float64)
        q = parts["q"].to_numpy(dtype=np.float64)
        pt_safe = np.clip(pt, 1e-8, None)
        d0 = (vx * py - vy * px) / pt_safe   # signed straight-line approximation
        z0 = vz

        track_params = ev.track_params_from_kinematics(
            recon_pids, pids, px, py, pz, q, d0, z0
        )

        return ev.assemble_event(
            event_id, features, eta, phi, region, layer, hit_track_ids,
            track_params, hit_order=self.cfg.hit_order,
        )

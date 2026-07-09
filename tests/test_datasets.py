"""Integration tests against the real datasets (skipped if unavailable)."""

from pathlib import Path

import numpy as np
import pytest

from ssm_tracking.config import DataConfig

TRACKML_DIR = "/ourdisk/hpc/ouhep/jburzyns/dont_archive/TrackML"
COLLIDERML_DIR = "/ourdisk/hpc/ouhep/jburzyns/dont_archive/ColliderML"


def _check_contract(sample):
    n = sample["n_hits"].item()
    assert sample["hit_features"].shape == (n, 5)
    assert sample["hit_region"].shape == (n,)
    assert sample["hit_layer"].shape == (n,)
    assert sample["hit_track_ids"].shape == (n,)
    t = sample["n_tracks"].item()
    assert sample["track_params"].shape == (t, 5)
    # eta ordering — the SSM sequence requirement
    eta = sample["hit_eta"].numpy()
    assert np.all(np.diff(eta) >= 0)
    # labels reference valid tracks only
    ids = sample["hit_track_ids"].numpy()
    assert ids.min() >= -1
    if t > 0:
        assert ids.max() < t


@pytest.mark.skipif(not Path(TRACKML_DIR).exists(), reason="TrackML data not found")
def test_trackml_pixel_event():
    from ssm_tracking.data.trackml import TrackMLDataset

    cfg = DataConfig(dataset="trackml", data_dir=TRACKML_DIR, max_events=2)
    ds = TrackMLDataset(cfg)
    assert len(ds) == 2
    sample = ds[0]
    _check_contract(sample)
    # pixel volumes only -> 3 regions, layers 0..6
    assert sample["hit_region"].max() < 3
    assert sample["hit_layer"].max() < 7
    assert sample["n_tracks"].item() > 0


@pytest.mark.skipif(not Path(TRACKML_DIR).exists(), reason="TrackML data not found")
def test_trackml_phi_ordering():
    from ssm_tracking.data.trackml import TrackMLDataset

    cfg = DataConfig(dataset="trackml", data_dir=TRACKML_DIR, max_events=1,
                     hit_order="phi")
    sample = TrackMLDataset(cfg)[0]
    phi = sample["hit_phi"].numpy()
    assert np.all(np.diff(phi) >= 0), "hits must be phi-ascending"


@pytest.mark.skipif(not Path(COLLIDERML_DIR).exists(), reason="ColliderML data not found")
def test_colliderml_pixel_event():
    from ssm_tracking.data.colliderml import ColliderMLDataset

    cfg = DataConfig(dataset="colliderml", data_dir=COLLIDERML_DIR, max_events=2)
    ds = ColliderMLDataset(cfg)
    assert len(ds) == 2
    sample = ds[0]
    _check_contract(sample)
    assert sample["hit_region"].max() < len(cfg.colliderml_detectors)
    assert sample["n_tracks"].item() > 0

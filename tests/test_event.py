"""Unit tests for the shared event-assembly helpers (no data required)."""

import numpy as np
import torch

from ssm_tracking.data import event as ev


def test_hit_features_shapes_and_eta():
    x = np.array([100.0, 0.0, -50.0])
    y = np.array([0.0, 100.0, 50.0])
    z = np.array([0.0, 500.0, -500.0])
    feats, eta, phi = ev.hit_features(x, y, z, r_scale=200.0, z_scale=1600.0, eta_scale=4.0)
    assert feats.shape == (3, 5)
    assert feats.dtype == np.float32
    # eta = arcsinh(z/r)
    np.testing.assert_allclose(eta[0], 0.0, atol=1e-6)
    assert eta[1] > 0 and eta[2] < 0
    # phi = arctan2(y, x)
    np.testing.assert_allclose(phi, [0.0, np.pi / 2, 3 * np.pi / 4], atol=1e-6)
    # cos^2 + sin^2 = 1
    np.testing.assert_allclose(feats[:, 1] ** 2 + feats[:, 2] ** 2, 1.0, atol=1e-5)


def test_build_track_labels():
    #                 pid: 5 appears 3x (target), 7 appears 2x, 0 = noise
    hit_pids = np.array([5, 5, 5, 7, 7, 0, 9])
    target_pids = {5, 7, 9}
    ids, recon = ev.build_track_labels(hit_pids, target_pids, min_track_hits=2)
    assert set(recon.tolist()) == {5, 7}
    # all hits of pid 5 share one label, pid 9 (1 hit) and pid 0 are noise
    assert ids[0] == ids[1] == ids[2] >= 0
    assert ids[3] == ids[4] >= 0
    assert ids[5] == -1 and ids[6] == -1


def test_remap_after_subsample_drops_short_tracks():
    ids = np.array([0, 0, 1, -1])  # track 1 lost hits, only 1 left
    recon = np.array([100, 200])
    new_ids, new_recon = ev.remap_after_subsample(ids, recon, min_track_hits=2)
    assert new_recon.tolist() == [100]
    assert new_ids.tolist() == [0, 0, -1, -1]


def test_subsample_prefers_track_hits():
    rng = np.random.default_rng(0)
    ids = np.array([0, -1, -1, 1, -1, 2])
    keep = ev.subsample_hits(rng, max_hits=3, hit_track_ids=ids)
    assert len(keep) == 3
    assert set(ids[keep]) == {0, 1, 2}  # all track hits kept, noise dropped


def _random_event(n=10, seed=1):
    rng = np.random.default_rng(seed)
    eta = rng.normal(size=n).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, size=n).astype(np.float32)
    feats = np.zeros((n, 5), dtype=np.float32)
    feats[:, 4] = eta / 4.0
    region = np.zeros(n, dtype=np.int64)
    layer = np.zeros(n, dtype=np.int64)
    ids = np.arange(n, dtype=np.int64)
    params = np.zeros((0, 5), dtype=np.float32)
    return feats, eta, phi, region, layer, ids, params


def test_assemble_event_sorts_by_eta():
    n = 10
    feats, eta, phi, region, layer, ids, params = _random_event(n)
    sample = ev.assemble_event(7, feats, eta, phi, region, layer, ids, params)
    sorted_eta = sample["hit_eta"].numpy()
    assert np.all(np.diff(sorted_eta) >= 0), "hits must be eta-ascending"
    # features stayed aligned with eta through the sort
    np.testing.assert_allclose(sample["hit_features"][:, 4].numpy(), sorted_eta / 4.0)
    assert sample["event_id"].item() == 7
    assert sample["n_hits"].item() == n


def test_assemble_event_sorts_by_phi():
    n = 10
    feats, eta, phi, region, layer, ids, params = _random_event(n, seed=2)
    sample = ev.assemble_event(
        7, feats, eta, phi, region, layer, ids, params, hit_order="phi"
    )
    sorted_phi = sample["hit_phi"].numpy()
    assert np.all(np.diff(sorted_phi) >= 0), "hits must be phi-ascending"
    # eta stayed aligned with the features column through the phi sort
    np.testing.assert_allclose(
        sample["hit_features"][:, 4].numpy(), sample["hit_eta"].numpy() / 4.0
    )


def test_assemble_event_rejects_unknown_order():
    feats, eta, phi, region, layer, ids, params = _random_event()
    import pytest
    with pytest.raises(ValueError):
        ev.assemble_event(
            0, feats, eta, phi, region, layer, ids, params, hit_order="z"
        )


def test_track_params_from_kinematics():
    recon = np.array([11])
    pid = np.array([11, 22])
    px = np.array([1.0, 0.0]); py = np.array([0.0, 1.0]); pz = np.array([1.0, 0.0])
    q = np.array([1.0, -1.0])
    d0 = np.array([0.5, 0.0]); z0 = np.array([10.0, 0.0])
    params = ev.track_params_from_kinematics(recon, pid, px, py, pz, q, d0, z0)
    assert params.shape == (1, 5)
    d0v, z0v, theta, phi, qop = params[0]
    assert abs(d0v - 0.5) < 1e-6 and abs(z0v - 10.0) < 1e-6
    assert abs(theta - np.pi / 4) < 1e-5   # pt = pz = 1
    assert abs(phi) < 1e-6
    assert abs(qop - 1 / np.sqrt(2)) < 1e-4

"""Common per-event sample construction shared by all dataset loaders.

Sample contract
---------------
Every dataset's ``__getitem__`` returns a dict of tensors:

    hit_features  : (N, 5) float32 — [r/r_scale, cos_phi, sin_phi,
                                      z/z_scale, eta/eta_scale]
    hit_region    : (N,)   int64   — subsystem/volume index (contiguous, 0-based)
    hit_layer     : (N,)   int64   — layer index (contiguous, 0-based)
    hit_eta       : (N,)   float32 — unscaled eta (diagnostics / ordering check)
    hit_phi       : (N,)   float32 — unscaled phi in (-pi, pi]
    hit_track_ids : (N,)   int64   — target track index in [0, T) or -1 (noise)
    track_params  : (T, 5) float32 — [d0, z0, theta, phi, q/p] per target track
    n_hits        : ()     int64
    n_tracks      : ()     int64
    event_id      : ()     int64

Mamba requires an implicit sequence ordering; hits are sorted ascending by
a configurable coordinate w.r.t. the detector centre (``hit_order``):

    "eta" — pseudorapidity arcsinh(z/r); hits of a given track cluster
            together in the sequence (default)
    "phi" — azimuthal angle arctan2(y, x); note phi is periodic, so tracks
            near the +-pi seam are split across the two sequence ends
"""

from __future__ import annotations

from typing import Dict, Set, Tuple

import numpy as np
import torch


def hit_eta(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Spatial pseudorapidity eta = arcsinh(z/r) w.r.t. the detector centre."""
    r = np.sqrt(x * x + y * y)
    return np.arcsinh(z / np.clip(r, 1e-4, None)).astype(np.float32)


def hit_features(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    r_scale: float, z_scale: float, eta_scale: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ((N, 5) float32 features, (N,) float32 eta, (N,) float32 phi)."""
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    z = z.astype(np.float32)
    r = np.sqrt(x * x + y * y)
    r_safe = np.where(r > 0.0, r, 1.0)
    eta = np.arcsinh(z / np.clip(r, 1e-4, None)).astype(np.float32)
    phi = np.arctan2(y, x).astype(np.float32)
    feats = np.stack(
        [r / r_scale, x / r_safe, y / r_safe, z / z_scale, eta / eta_scale],
        axis=1,
    ).astype(np.float32)
    return feats, eta, phi


def build_track_labels(
    hit_pids: np.ndarray,
    target_pids: Set[int],
    min_track_hits: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map each hit to a target track index, or -1 for noise.

    Only particles in ``target_pids`` with >= min_track_hits hits (in the
    selected subsystem) become target tracks.

    Returns
    -------
    hit_track_ids : (N,) int64 — track index [0, T) or -1
    recon_pids    : (T,)       — particle_id of each target track
    """
    unique_pids, inverse, counts = np.unique(
        hit_pids, return_inverse=True, return_counts=True
    )
    recon_mask = np.array(
        [pid in target_pids and cnt >= min_track_hits
         for pid, cnt in zip(unique_pids, counts)],
        dtype=bool,
    )
    recon_pids = unique_pids[recon_mask]

    pid_to_track = np.full(len(unique_pids), -1, dtype=np.int64)
    pid_to_track[np.where(recon_mask)[0]] = np.arange(len(recon_pids), dtype=np.int64)

    return pid_to_track[inverse], recon_pids


def remap_after_subsample(
    hit_track_ids: np.ndarray, recon_pids: np.ndarray, min_track_hits: int
) -> Tuple[np.ndarray, np.ndarray]:
    """After hit subsampling, drop tracks that lost too many hits and remap IDs."""
    n_tracks = len(recon_pids)
    if n_tracks == 0:
        return hit_track_ids, recon_pids

    counts = np.bincount(hit_track_ids[hit_track_ids >= 0], minlength=n_tracks)
    still_ok = counts >= min_track_hits

    new_idx = np.full(n_tracks, -1, dtype=np.int64)
    new_idx[still_ok] = np.arange(int(still_ok.sum()), dtype=np.int64)

    valid = hit_track_ids >= 0
    new_hit_track = hit_track_ids.copy()
    new_hit_track[valid] = new_idx[hit_track_ids[valid]]
    return new_hit_track, recon_pids[still_ok]


def subsample_hits(
    rng: np.random.Generator,
    max_hits: int,
    hit_track_ids: np.ndarray,
) -> np.ndarray:
    """Return sorted indices of hits to keep, preferring track hits over noise."""
    recon_idx = np.where(hit_track_ids >= 0)[0]
    noise_idx = np.where(hit_track_ids < 0)[0]

    n_keep_recon = min(len(recon_idx), max_hits)
    n_keep_noise = max_hits - n_keep_recon

    if n_keep_recon < len(recon_idx):
        recon_idx = rng.choice(recon_idx, n_keep_recon, replace=False)
    if n_keep_noise < len(noise_idx):
        noise_idx = rng.choice(noise_idx, n_keep_noise, replace=False)

    return np.sort(np.concatenate([recon_idx, noise_idx]))


def track_params_from_kinematics(
    recon_pids: np.ndarray,
    pid: np.ndarray,
    px: np.ndarray, py: np.ndarray, pz: np.ndarray,
    q: np.ndarray,
    d0: np.ndarray, z0: np.ndarray,
) -> np.ndarray:
    """Return (T, 5) float32 [d0, z0, theta, phi, q/p] for the target tracks.

    ``pid`` .. ``z0`` are per-particle arrays over the full particle table;
    rows are looked up by particle_id.
    """
    params = np.zeros((len(recon_pids), 5), dtype=np.float32)
    if len(recon_pids) == 0:
        return params

    pid_to_row = {int(p): i for i, p in enumerate(pid)}
    for t, tpid in enumerate(recon_pids):
        row = pid_to_row.get(int(tpid), -1)
        if row < 0:
            continue
        pt = np.sqrt(px[row] ** 2 + py[row] ** 2)
        p = np.sqrt(pt ** 2 + pz[row] ** 2)
        theta = float(np.arctan2(pt, pz[row]))
        phi = float(np.arctan2(py[row], px[row]))
        qop = float(q[row]) / (p + 1e-8)
        d0v = float(d0[row]) if np.isfinite(d0[row]) else 0.0
        z0v = float(z0[row]) if np.isfinite(z0[row]) else 0.0
        params[t] = [d0v, z0v, theta, phi, qop]
    return params


def assemble_event(
    event_id: int,
    features: np.ndarray,      # (N, 5)
    eta: np.ndarray,           # (N,)
    phi: np.ndarray,           # (N,)
    region: np.ndarray,        # (N,) int64
    layer: np.ndarray,         # (N,) int64
    hit_track_ids: np.ndarray, # (N,) int64
    track_params: np.ndarray,  # (T, 5)
    hit_order: str = "eta",
) -> Dict[str, torch.Tensor]:
    """Sort hits ascending by the chosen coordinate and package the sample dict."""
    if hit_order == "eta":
        sort_key = eta
    elif hit_order == "phi":
        sort_key = phi
    else:
        raise ValueError(f"Unknown hit_order '{hit_order}' (expected 'eta' or 'phi')")
    order = np.argsort(sort_key, kind="stable")
    return {
        "hit_features": torch.from_numpy(np.ascontiguousarray(features[order])),
        "hit_region": torch.from_numpy(np.ascontiguousarray(region[order])),
        "hit_layer": torch.from_numpy(np.ascontiguousarray(layer[order])),
        "hit_eta": torch.from_numpy(np.ascontiguousarray(eta[order])),
        "hit_phi": torch.from_numpy(np.ascontiguousarray(phi[order])),
        "hit_track_ids": torch.from_numpy(np.ascontiguousarray(hit_track_ids[order])),
        "track_params": torch.from_numpy(track_params),
        "n_hits": torch.tensor(len(eta), dtype=torch.long),
        "n_tracks": torch.tensor(len(track_params), dtype=torch.long),
        "event_id": torch.tensor(int(event_id), dtype=torch.long),
    }

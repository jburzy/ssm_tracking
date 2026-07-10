"""Evaluation entry point: run a trained checkpoint and write matching results.

Usage
-----
    ssm-tracking-eval --checkpoint checkpoints/run/epoch=..ckpt \
        --output eval_out [--split val] [--max-events 200] \
        [--class-threshold 0.5] [--mask-threshold 0.5]

Runs the model over the held-out validation split (the TrackML test set has
no truth, so "testing" means the events never trained on), applies the
exclusive hit assignment, and evaluates the double-majority (DM) and
perfect-matching (PM) criteria from :mod:`ssm_tracking.matching`.

Outputs, in --output:
    particles.parquet  one row per truth track:
        event_id, pt, eta, phi, q, n_hits, matched_dm, matched_perfect
    tracks.parquet     one row per reconstructed track:
        event_id, pred_pt, pred_eta, n_hits, matched_dm, matched_perfect,
        is_fake, is_duplicate
    summary.json       aggregate efficiencies / rates
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import DataConfig, ExperimentConfig, ModelConfig, TrainingConfig
from .data import TrackingDataModule
from .matching import assign_hits, match_event
from .module import SSMTrackingModule

# Our checkpoints embed the config dataclasses in hparams; torch>=2.6
# weights_only loading requires allowlisting them.
torch.serialization.add_safe_globals(
    [ExperimentConfig, DataConfig, ModelConfig, TrainingConfig]
)


def _kinematics(params: np.ndarray) -> dict:
    """Derive pt, eta, phi, q from [d0, z0, theta, phi, q/p] rows."""
    theta = params[:, 2]
    phi = params[:, 3]
    qop = params[:, 4]
    p = 1.0 / np.clip(np.abs(qop), 1e-8, None)   # |q| = 1 for our targets
    pt = p * np.sin(theta)
    eta = -np.log(np.clip(np.tan(theta / 2.0), 1e-12, None))
    return {"pt": pt, "eta": eta, "phi": phi, "q": np.sign(qop)}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate an SSM tracking checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", default="eval_out")
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--max-events", type=int, default=None,
                   help="Cap on dataset events (before the train/val split). "
                        "WARNING: changes the split vs. training — prefer "
                        "--limit, which keeps the split intact.")
    p.add_argument("--limit", type=int, default=None,
                   help="Evaluate at most this many events of the chosen split")
    p.add_argument("--class-threshold", type=float, default=0.5)
    p.add_argument("--mask-threshold", type=float, default=0.5)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = _parse_args()
    device = torch.device(args.device)

    model = SSMTrackingModule.load_from_checkpoint(
        args.checkpoint, map_location=device
    )
    model.eval().to(device)
    cfg = model.cfg

    if args.max_events is not None:
        cfg.data.max_events = args.max_events
    cfg.training.num_workers = args.num_workers

    dm = TrackingDataModule(cfg.data, cfg.training)
    dm.setup()
    loader = dm.val_dataloader() if args.split == "val" else dm.train_dataloader()

    particle_rows, track_rows, query_rows = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if args.limit is not None and i >= args.limit:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            class_logits, pred_params, mask_logits = model(batch)[-1]

            hit_pred, query_idx = assign_hits(
                mask_logits, class_logits,
                args.class_threshold, args.mask_threshold,
            )
            hit_true = batch["hit_track_ids"].cpu().numpy()
            n_true = int(batch["n_tracks"].item())
            event_id = int(batch["event_id"].item())

            m = match_event(hit_pred, hit_true, n_true, n_reco=len(query_idx))

            true_params = batch["track_params"].cpu().numpy()
            true_kin = _kinematics(true_params)
            particle_rows.append(pd.DataFrame({
                "event_id": event_id,
                "pt": true_kin["pt"], "eta": true_kin["eta"],
                "phi": true_kin["phi"], "q": true_kin["q"],
                "d0": true_params[:, 0], "z0": true_params[:, 1],
                "n_hits": m.truth_n_hits,
                "matched_dm": m.truth_matched_dm,
                "matched_perfect": m.truth_matched_perfect,
            }))

            # every query's class score (rejected ones included) — for
            # threshold diagnostics
            all_scores = torch.sigmoid(class_logits.squeeze(-1)).cpu().numpy()
            accepted_mask = np.zeros(len(all_scores), dtype=bool)
            accepted_mask[query_idx] = True
            query_rows.append(pd.DataFrame({
                "event_id": event_id,
                "class_score": all_scores,
                "accepted": accepted_mask,
            }))

            raw_pred = pred_params[query_idx].cpu().numpy()   # (P, 5)
            pred_kin = _kinematics(raw_pred)

            # parameter residuals (pred - true) for DM-matched tracks
            resid = np.full((len(query_idx), 5), np.nan, dtype=np.float64)
            resid_pt_rel = np.full(len(query_idx), np.nan, dtype=np.float64)
            has_match = m.reco_matched_truth >= 0
            mt = m.reco_matched_truth[has_match]
            resid[has_match] = raw_pred[has_match] - true_params[mt]
            resid_pt_rel[has_match] = (
                pred_kin["pt"][has_match] - true_kin["pt"][mt]
            ) / np.clip(true_kin["pt"][mt], 1e-8, None)

            track_rows.append(pd.DataFrame({
                "event_id": event_id,
                "pred_pt": pred_kin["pt"], "pred_eta": pred_kin["eta"],
                "pred_phi": pred_kin["phi"],
                "pred_d0": raw_pred[:, 0], "pred_z0": raw_pred[:, 1],
                "n_hits": m.reco_n_hits,
                "class_score": all_scores[query_idx],
                "purity": m.reco_purity,
                "completeness": m.reco_completeness,
                "matched_dm": m.reco_matched_dm,
                "matched_perfect": m.reco_matched_perfect,
                "is_fake": m.reco_is_fake,
                "is_duplicate": m.reco_is_duplicate,
                "resid_d0": resid[:, 0], "resid_z0": resid[:, 1],
                "resid_theta": resid[:, 2], "resid_phi": resid[:, 3],
                "resid_qop": resid[:, 4], "resid_pt_rel": resid_pt_rel,
            }))

            if (i + 1) % 25 == 0:
                print(f"[eval] {i + 1} events done")

    particles = pd.concat(particle_rows, ignore_index=True)
    tracks = pd.concat(track_rows, ignore_index=True)
    queries = pd.concat(query_rows, ignore_index=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    particles.to_parquet(out / "particles.parquet")
    tracks.to_parquet(out / "tracks.parquet")
    queries.to_parquet(out / "queries.parquet")

    summary = {
        "n_events": int(particles["event_id"].nunique()),
        "n_truth_tracks": int(len(particles)),
        "n_reco_tracks": int(len(tracks)),
        "efficiency_dm": float(particles["matched_dm"].mean()),
        "efficiency_perfect": float(particles["matched_perfect"].mean()),
        "fake_rate": float(tracks["is_fake"].mean()) if len(tracks) else 0.0,
        "duplicate_rate": float(tracks["is_duplicate"].mean()) if len(tracks) else 0.0,
        "class_threshold": args.class_threshold,
        "mask_threshold": args.mask_threshold,
        "checkpoint": str(args.checkpoint),
        "split": args.split,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"[eval] wrote {out}/particles.parquet, tracks.parquet, summary.json")


if __name__ == "__main__":
    main()

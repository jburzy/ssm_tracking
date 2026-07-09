"""Publication-style metric plots (mplhep, "TrackML" experiment label).

Usage
-----
    # plot a real evaluation:
    ssm-tracking-plot --input eval_out --output plots

    # exercise the plotting code on generated toy data:
    ssm-tracking-plot --toy --output plots_toy

Reads particles.parquet / tracks.parquet as written by ssm-tracking-eval and
produces efficiency (double-majority and perfect matching) vs pT / eta /
n_hits, plus fake and duplicate rates vs the reconstructed kinematics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import pandas as pd
from scipy.stats import beta

EXPERIMENT = "TrackML"

CRITERIA = [
    ("matched_dm", "Double majority", "o", "#1f77b4"),
    ("matched_perfect", "Perfect match", "s", "#d62728"),
]


def _style():
    hep.style.use(hep.style.ATLAS)


def _label(ax, text: str = "Simulation Internal", rlabel: str | None = None):
    hep.label.exp_text(EXPERIMENT, text, loc=0, ax=ax)
    if rlabel:
        ax.text(0.98, 1.005, rlabel, transform=ax.transAxes,
                ha="right", va="bottom", fontsize=18)


def clopper_pearson(k: np.ndarray, n: np.ndarray, cl: float = 0.68269):
    """Binomial efficiency with Clopper-Pearson interval.

    Returns (eff, err_low, err_high); bins with n=0 give nan.
    """
    k = k.astype(float)
    n = n.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        eff = np.where(n > 0, k / n, np.nan)
    alpha = 1.0 - cl
    lo = beta.ppf(alpha / 2, k, n - k + 1)
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k)
    lo = np.where(k == 0, 0.0, lo)
    hi = np.where(k == n, 1.0, hi)
    return eff, eff - lo, hi - eff


def _binned_rate(x: np.ndarray, passed: np.ndarray, bins: np.ndarray):
    idx = np.digitize(x, bins) - 1
    valid = (idx >= 0) & (idx < len(bins) - 1)
    n = np.bincount(idx[valid], minlength=len(bins) - 1)
    k = np.bincount(idx[valid], weights=passed[valid].astype(float),
                    minlength=len(bins) - 1)
    return clopper_pearson(k, n)


def _rate_axes(ax, bins, xlabel, ylabel, ymax=1.05):
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, ymax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


def plot_efficiency(particles: pd.DataFrame, xvar: str, bins: np.ndarray,
                    xlabel: str, out: Path, rlabel: str | None = None,
                    logx: bool = False):
    centers = 0.5 * (bins[:-1] + bins[1:])
    half = 0.5 * np.diff(bins)

    fig, ax = plt.subplots(figsize=(9, 7))
    for col, label, marker, color in CRITERIA:
        eff, elo, ehi = _binned_rate(
            particles[xvar].to_numpy(), particles[col].to_numpy(), bins
        )
        ax.errorbar(centers, eff, yerr=[elo, ehi], xerr=half,
                    fmt=marker, color=color, label=label,
                    markersize=6, capsize=0, linewidth=1.5)

    _rate_axes(ax, bins, xlabel, "Track efficiency")
    if logx:
        ax.set_xscale("log")
        ax.set_xlim(max(bins[0], 1e-1), bins[-1])
    ax.legend(loc="lower right")
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_reco_rates(tracks: pd.DataFrame, xvar: str, bins: np.ndarray,
                    xlabel: str, out: Path, rlabel: str | None = None,
                    ymax: float = 0.5):
    centers = 0.5 * (bins[:-1] + bins[1:])
    half = 0.5 * np.diff(bins)

    fig, ax = plt.subplots(figsize=(9, 7))
    for col, label, marker, color in [
        ("is_fake", "Fake rate", "o", "#1f77b4"),
        ("is_duplicate", "Duplicate rate", "s", "#d62728"),
    ]:
        rate, rlo, rhi = _binned_rate(
            tracks[xvar].to_numpy(), tracks[col].to_numpy(), bins
        )
        ax.errorbar(centers, rate, yerr=[rlo, rhi], xerr=half,
                    fmt=marker, color=color, label=label,
                    markersize=6, capsize=0, linewidth=1.5)

    _rate_axes(ax, bins, xlabel, "Rate", ymax=ymax)
    ax.legend(loc="upper right")
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def make_all_plots(indir: Path, outdir: Path, rlabel: str | None):
    particles = pd.read_parquet(indir / "particles.parquet")
    tracks = pd.read_parquet(indir / "tracks.parquet")
    outdir.mkdir(parents=True, exist_ok=True)

    pt_bins = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 50.0])
    eta_bins = np.linspace(-4.0, 4.0, 17)
    nhit_bins = np.arange(2.5, 16.5, 1.0)

    plot_efficiency(particles, "pt", pt_bins,
                    r"Truth $p_\mathrm{T}$ [GeV]",
                    outdir / "eff_vs_pt", rlabel, logx=True)
    plot_efficiency(particles, "eta", eta_bins,
                    r"Truth $\eta$", outdir / "eff_vs_eta", rlabel)
    plot_efficiency(particles, "n_hits", nhit_bins,
                    "Truth hits on track", outdir / "eff_vs_nhits", rlabel)

    if len(tracks):
        plot_reco_rates(tracks, "pred_pt", pt_bins,
                        r"Reconstructed $p_\mathrm{T}$ [GeV]",
                        outdir / "rates_vs_pt", rlabel)
        plot_reco_rates(tracks, "pred_eta", eta_bins,
                        r"Reconstructed $\eta$",
                        outdir / "rates_vs_eta", rlabel)

    print(f"[plot] wrote plots to {outdir}")


# ---------------------------------------------------------------------------
# Toy data — exercise the plotting code without a trained model
# ---------------------------------------------------------------------------

def make_toy(outdir: Path, n_particles: int = 50_000, seed: int = 0):
    """Write toy particles/tracks parquet files with plausible shapes."""
    rng = np.random.default_rng(seed)

    pt = 1.0 + rng.exponential(3.0, n_particles)
    eta = rng.uniform(-4.0, 4.0, n_particles)
    phi = rng.uniform(-np.pi, np.pi, n_particles)
    n_hits = rng.integers(3, 12, n_particles)

    # efficiency: pT turn-on, degrading at high |eta|
    eff_dm = 0.95 / (1 + np.exp(-(pt - 1.2) / 0.3)) * (1 - 0.08 * (np.abs(eta) / 4) ** 2)
    matched_dm = rng.random(n_particles) < eff_dm
    matched_pm = matched_dm & (rng.random(n_particles) < 0.65)

    particles = pd.DataFrame({
        "event_id": rng.integers(0, 100, n_particles),
        "pt": pt, "eta": eta, "phi": phi,
        "q": rng.choice([-1.0, 1.0], n_particles),
        "n_hits": n_hits,
        "matched_dm": matched_dm, "matched_perfect": matched_pm,
    })

    # reco side: matched tracks smeared + fakes concentrated at low pT
    n_fake = int(0.15 * matched_dm.sum())
    pred_pt = np.concatenate([
        pt[matched_dm] * rng.normal(1.0, 0.05, matched_dm.sum()),
        1.0 + rng.exponential(1.0, n_fake),
    ])
    pred_eta = np.concatenate([
        eta[matched_dm] + rng.normal(0, 0.01, matched_dm.sum()),
        rng.uniform(-4, 4, n_fake),
    ])
    is_fake = np.concatenate([
        np.zeros(matched_dm.sum(), bool), np.ones(n_fake, bool)
    ])
    is_dup = np.concatenate([
        rng.random(matched_dm.sum()) < 0.02, np.zeros(n_fake, bool)
    ])

    tracks = pd.DataFrame({
        "event_id": rng.integers(0, 100, len(pred_pt)),
        "pred_pt": pred_pt, "pred_eta": pred_eta,
        "n_hits": rng.integers(3, 12, len(pred_pt)),
        "matched_dm": ~is_fake, "matched_perfect": ~is_fake & ~is_dup,
        "is_fake": is_fake, "is_duplicate": is_dup,
    })

    outdir.mkdir(parents=True, exist_ok=True)
    particles.to_parquet(outdir / "particles.parquet")
    tracks.to_parquet(outdir / "tracks.parquet")
    print(f"[plot] wrote toy inputs to {outdir}")


def main():
    p = argparse.ArgumentParser(description="Plot tracking evaluation metrics")
    p.add_argument("--input", default="eval_out",
                   help="Directory with particles.parquet / tracks.parquet")
    p.add_argument("--output", default="plots")
    p.add_argument("--rlabel", default=None,
                   help="Right header label, e.g. 'pixel only'")
    p.add_argument("--toy", action="store_true",
                   help="Generate toy inputs into --input first")
    args = p.parse_args()

    _style()
    indir = Path(args.input)
    if args.toy:
        make_toy(indir)
    make_all_plots(indir, Path(args.output), args.rlabel)


if __name__ == "__main__":
    main()

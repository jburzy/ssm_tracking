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


def _label(ax, text: str = "Work in Progress", rlabel: str | None = None):
    # loc=1: experiment label inside the axes, top-left
    hep.label.exp_text(EXPERIMENT, text, loc=1, ax=ax)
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


def plot_efficiency(particles: pd.DataFrame, xvar: str, bins: np.ndarray,
                    xlabel: str, out: Path, rlabel: str | None = None,
                    logx: bool = False, logy: bool = False):
    centers = 0.5 * (bins[:-1] + bins[1:])
    half = 0.5 * np.diff(bins)

    fig, ax = plt.subplots(figsize=(9, 7))
    min_eff = 1.0
    for col, label, marker, color in CRITERIA:
        eff, elo, ehi = _binned_rate(
            particles[xvar].to_numpy(), particles[col].to_numpy(), bins
        )
        finite = np.isfinite(eff) & (eff > 0)
        if finite.any():
            min_eff = min(min_eff, eff[finite].min())
        ax.errorbar(centers, eff, yerr=[elo, ehi], xerr=half,
                    fmt=marker, color=color, label=label,
                    markersize=6, capsize=0, linewidth=1.5)

    _rate_axes(ax, bins, xlabel, "Track efficiency", ymax=1.25)
    ax.axhline(1.0, linestyle="--", color="grey", linewidth=1)
    if logy:
        ax.set_yscale("log")
        floor = max(min_eff / 10, 1e-7)
        # place y=1 at ~80% of the axis height so label/legend clear it
        top = 10 ** (0.25 * -np.log10(floor))
        ax.set_ylim(floor, top)
    if logx:
        ax.set_xscale("log")
        ax.set_xlim(max(bins[0], 1e-1), bins[-1])
    ax.legend(loc="upper right")
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_reco_rates(tracks: pd.DataFrame, xvar: str, bins: np.ndarray,
                    xlabel: str, out: Path, rlabel: str | None = None,
                    ymax: float = 0.5, logy: bool = False):
    centers = 0.5 * (bins[:-1] + bins[1:])
    half = 0.5 * np.diff(bins)

    fig, ax = plt.subplots(figsize=(9, 7))
    min_rate = 1.0
    for col, label, marker, color in [
        ("is_fake", "Fake rate", "o", "#1f77b4"),
        ("is_duplicate", "Duplicate rate", "s", "#d62728"),
    ]:
        rate, rlo, rhi = _binned_rate(
            tracks[xvar].to_numpy(), tracks[col].to_numpy(), bins
        )
        finite = np.isfinite(rate) & (rate > 0)
        if finite.any():
            min_rate = min(min_rate, rate[finite].min())
        ax.errorbar(centers, rate, yerr=[rlo, rhi], xerr=half,
                    fmt=marker, color=color, label=label,
                    markersize=6, capsize=0, linewidth=1.5)

    _rate_axes(ax, bins, xlabel, "Rate", ymax=ymax)
    if logy:
        ax.set_yscale("log")
        floor = max(min_rate / 10, 1e-7)
        top = 10 ** (0.25 * -np.log10(floor))
        ax.set_ylim(floor, top)
    ax.legend(loc="upper right")
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def _step_hist(ax, values, bins, label, color, density=False):
    counts, edges = np.histogram(values, bins=bins, density=density)
    hep.histplot(counts, edges, ax=ax, label=label, color=color, linewidth=2)


def plot_class_scores(tracks: pd.DataFrame, queries: pd.DataFrame | None,
                      out: Path, rlabel: str | None = None):
    """Class-score distributions by track category (threshold diagnostics)."""
    bins = np.linspace(0.0, 1.0, 41)
    fig, ax = plt.subplots(figsize=(9, 7))

    if queries is not None and len(queries):
        rejected = queries.loc[~queries["accepted"], "class_score"]
        _step_hist(ax, rejected, bins, "Rejected queries", "#7f7f7f")
    matched = tracks.loc[tracks["matched_dm"], "class_score"]
    dups = tracks.loc[tracks["is_duplicate"], "class_score"]
    fakes = tracks.loc[tracks["is_fake"], "class_score"]
    _step_hist(ax, matched, bins, "DM matched", "#1f77b4")
    _step_hist(ax, dups, bins, "Duplicates", "#ff7f0e")
    _step_hist(ax, fakes, bins, "Fakes", "#d62728")

    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 30)          # headroom for label + legend
    ax.set_xlabel("Track class score")
    ax.set_ylabel("Tracks")
    ax.legend(loc="upper right", fontsize=16)
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_purity_completeness(tracks: pd.DataFrame, out: Path,
                             rlabel: str | None = None):
    """Hit-content quality of reconstructed tracks.

    purity       = best-particle overlap / reco track hits (low -> contaminated)
    completeness = best-particle overlap / that particle's hits (low -> fragmented)
    """
    bins = np.linspace(0.0, 1.0001, 41)
    fig, ax = plt.subplots(figsize=(9, 7))
    _step_hist(ax, tracks["purity"], bins, "Purity", "#1f77b4")
    _step_hist(ax, tracks["completeness"], bins, "Completeness", "#d62728")
    ax.set_yscale("log")
    ax.set_xlim(0, 1.0001)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 30)          # headroom for label + legend
    ax.set_xlabel("Fraction")
    ax.set_ylabel("Tracks")
    ax.legend(loc="upper right", fontsize=16)
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_nhits(particles: pd.DataFrame, tracks: pd.DataFrame, out: Path,
               rlabel: str | None = None):
    """Hits per track: truth vs reconstructed (fragmentation/merging check)."""
    bins = np.arange(-0.5, 20.5, 1.0)
    fig, ax = plt.subplots(figsize=(9, 7))
    _step_hist(ax, particles["n_hits"], bins, "Truth tracks", "#1f77b4",
               density=True)
    _step_hist(ax, tracks["n_hits"], bins, "Reconstructed tracks", "#d62728",
               density=True)
    ax.set_xlim(0, 20)
    _, ymax = ax.get_ylim()
    ax.set_ylim(0, ymax * 1.45)           # headroom for label + legend
    ax.set_xlabel("Hits per track")
    ax.set_ylabel("Normalised tracks")
    ax.legend(loc="upper right", fontsize=16)
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_truth_distribution(particles: pd.DataFrame, xvar: str,
                            bins: np.ndarray, xlabel: str, out: Path,
                            rlabel: str | None = None, logx: bool = False):
    """Raw counts of truth tracks vs a kinematic variable (+ DM-matched subset)."""
    fig, ax = plt.subplots(figsize=(9, 7))
    _step_hist(ax, particles[xvar], bins, "All truth tracks", "#1f77b4")
    matched = particles.loc[particles["matched_dm"], xvar]
    if len(matched):
        _step_hist(ax, matched, bins, "DM-matched", "#2ca02c")
    ax.set_yscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(max(ymin, 0.5), ymax * 30)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Truth tracks")
    ax.legend(loc="upper right", fontsize=16)
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


# reconstructed-track categories for the property plots
_RECO_CATEGORIES = [
    ("matched_dm", "DM matched", "#1f77b4"),
    ("matched_perfect", "Perfect match", "#2ca02c"),
    ("is_duplicate", "Duplicates", "#ff7f0e"),
    ("is_fake", "Fakes", "#d62728"),
]


def plot_reco_property(tracks: pd.DataFrame, xvar: str, bins: np.ndarray,
                       xlabel: str, out: Path, rlabel: str | None = None,
                       logx: bool = False):
    """Distribution of a reconstructed-track property by matching category.

    Categories overlap by construction (perfect ⊂ DM); duplicates and fakes
    are disjoint from DM.
    """
    fig, ax = plt.subplots(figsize=(9, 7))
    for col, label, color in _RECO_CATEGORIES:
        vals = tracks.loc[tracks[col], xvar]
        if len(vals):
            _step_hist(ax, vals, bins, label, color)
    ax.set_yscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(max(ymin, 0.5), ymax * 30)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Reconstructed tracks")
    ax.legend(loc="upper right", fontsize=15)
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def _binned_mean(x: np.ndarray, y: np.ndarray, bins: np.ndarray):
    """Per-bin mean and standard error of y; nan for empty bins."""
    idx = np.digitize(x, bins) - 1
    valid = (idx >= 0) & (idx < len(bins) - 1)
    idx, y = idx[valid], y[valid].astype(float)
    n = np.bincount(idx, minlength=len(bins) - 1)
    s = np.bincount(idx, weights=y, minlength=len(bins) - 1)
    s2 = np.bincount(idx, weights=y * y, minlength=len(bins) - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n > 0, s / n, np.nan)
        var = np.where(n > 1, s2 / n - mean ** 2, np.nan)
        sem = np.sqrt(np.clip(var, 0, None) / np.clip(n, 1, None))
    return mean, sem


def plot_nhits_vs_eta(particles: pd.DataFrame, tracks: pd.DataFrame,
                      out: Path, rlabel: str | None = None):
    """Mean hits per track vs eta — is efficiency-vs-eta a hit-count effect?

    Truth tracks are profiled vs truth eta (all and DM-matched separately);
    reconstructed tracks vs their predicted eta.
    """
    bins = np.linspace(-4.0, 4.0, 17)
    centers = 0.5 * (bins[:-1] + bins[1:])
    half = 0.5 * np.diff(bins)

    fig, ax = plt.subplots(figsize=(9, 7))
    series = [
        (particles["eta"], particles["n_hits"], "All truth tracks", "o", "#1f77b4"),
        (particles.loc[particles["matched_dm"], "eta"],
         particles.loc[particles["matched_dm"], "n_hits"],
         "DM-matched truth tracks", "s", "#2ca02c"),
        (tracks["pred_eta"], tracks["n_hits"],
         "Reconstructed tracks", "^", "#d62728"),
    ]
    top = 1.0
    for x, y, label, marker, color in series:
        if len(x) == 0:
            continue
        mean, sem = _binned_mean(x.to_numpy(), y.to_numpy(), bins)
        finite = np.isfinite(mean)
        if finite.any():
            top = max(top, np.nanmax(mean))
        ax.errorbar(centers, mean, yerr=sem, xerr=half, fmt=marker,
                    color=color, label=label, markersize=6, capsize=0,
                    linewidth=1.5)

    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, top * 1.45)
    ax.set_xlabel(r"$\eta$")
    ax.set_ylabel("Mean hits per track")
    ax.legend(loc="upper right", fontsize=15)
    _label(ax, rlabel=rlabel)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


_RESIDUALS = [
    ("resid_d0", r"$d_0^\mathrm{reco} - d_0^\mathrm{true}$ [mm]", 5.0),
    ("resid_z0", r"$z_0^\mathrm{reco} - z_0^\mathrm{true}$ [mm]", 20.0),
    ("resid_theta", r"$\theta^\mathrm{reco} - \theta^\mathrm{true}$ [rad]", 0.1),
    ("resid_phi", r"$\phi^\mathrm{reco} - \phi^\mathrm{true}$ [rad]", 0.1),
    ("resid_qop", r"$(q/p)^\mathrm{reco} - (q/p)^\mathrm{true}$ [GeV$^{-1}$]", 0.2),
    ("resid_pt_rel", r"$(p_\mathrm{T}^\mathrm{reco} - p_\mathrm{T}^\mathrm{true})/p_\mathrm{T}^\mathrm{true}$", 0.5),
]


def plot_residuals(tracks: pd.DataFrame, out: Path, rlabel: str | None = None):
    """Track-parameter residuals for DM-matched tracks (regression quality)."""
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    for ax, (col, xlabel, half_range) in zip(axes.flat, _RESIDUALS):
        vals = tracks[col].to_numpy()
        vals = vals[np.isfinite(vals)]
        bins = np.linspace(-half_range, half_range, 51)
        if len(vals):
            _step_hist(ax, vals, bins,
                       rf"$\mu$={np.mean(vals):.3g}, $\sigma$={np.std(vals):.3g}",
                       "#1f77b4")
            ax.legend(loc="upper right", fontsize=14)
        ax.set_xlim(-half_range, half_range)
        _, ymax = ax.get_ylim()
        ax.set_ylim(0, ymax * 1.35)       # headroom for label + legend
        ax.set_xlabel(xlabel, fontsize=18)
        ax.set_ylabel("DM-matched tracks", fontsize=18)
    _label(axes[0, 0])
    if rlabel:
        fig.text(0.99, 1.0, rlabel, ha="right", va="bottom", fontsize=20)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=120)
    plt.close(fig)


def make_all_plots(indir: Path, outdir: Path, rlabel: str | None,
                   logy: bool = False):
    particles = pd.read_parquet(indir / "particles.parquet")
    tracks = pd.read_parquet(indir / "tracks.parquet")
    outdir.mkdir(parents=True, exist_ok=True)

    pt_bins = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 50.0])
    eta_bins = np.linspace(-4.0, 4.0, 17)
    nhit_bins = np.arange(2.5, 16.5, 1.0)

    plot_truth_distribution(particles, "eta", np.linspace(-4.0, 4.0, 33),
                            r"Truth $\eta$", outdir / "truth_eta", rlabel)
    plot_truth_distribution(particles, "pt", np.geomspace(1.0, 50.0, 26),
                            r"Truth $p_\mathrm{T}$ [GeV]",
                            outdir / "truth_pt", rlabel, logx=True)
    plot_truth_distribution(particles, "phi", np.linspace(-3.2, 3.2, 33),
                            r"Truth $\phi$", outdir / "truth_phi", rlabel)
    if "d0" in particles:
        plot_truth_distribution(particles, "d0", np.linspace(-10.0, 10.0, 41),
                                r"Truth $d_0$ [mm]", outdir / "truth_d0", rlabel)
        plot_truth_distribution(particles, "z0", np.linspace(-200.0, 200.0, 41),
                                r"Truth $z_0$ [mm]", outdir / "truth_z0", rlabel)

    plot_efficiency(particles, "pt", pt_bins,
                    r"Truth $p_\mathrm{T}$ [GeV]",
                    outdir / "eff_vs_pt", rlabel, logx=True, logy=logy)
    plot_efficiency(particles, "eta", eta_bins,
                    r"Truth $\eta$", outdir / "eff_vs_eta", rlabel, logy=logy)
    plot_efficiency(particles, "n_hits", nhit_bins,
                    "Truth hits on track", outdir / "eff_vs_nhits", rlabel,
                    logy=logy)

    if len(tracks):
        plot_reco_rates(tracks, "pred_pt", pt_bins,
                        r"Reconstructed $p_\mathrm{T}$ [GeV]",
                        outdir / "rates_vs_pt", rlabel, logy=logy)
        plot_reco_rates(tracks, "pred_eta", eta_bins,
                        r"Reconstructed $\eta$",
                        outdir / "rates_vs_eta", rlabel, logy=logy)

        # diagnostic plots (skip gracefully on outputs from older evals)
        queries = None
        if (indir / "queries.parquet").exists():
            queries = pd.read_parquet(indir / "queries.parquet")
        if "class_score" in tracks:
            plot_class_scores(tracks, queries, outdir / "class_scores", rlabel)
        if "purity" in tracks:
            plot_purity_completeness(tracks, outdir / "purity_completeness", rlabel)
        plot_nhits(particles, tracks, outdir / "nhits", rlabel)
        plot_nhits_vs_eta(particles, tracks, outdir / "nhits_vs_eta", rlabel)

        # reconstructed-track properties by matching category
        plot_reco_property(tracks, "pred_pt", np.geomspace(1.0, 50.0, 26),
                           r"Reconstructed $p_\mathrm{T}$ [GeV]",
                           outdir / "reco_pt", rlabel, logx=True)
        plot_reco_property(tracks, "pred_eta", np.linspace(-4.0, 4.0, 33),
                           r"Reconstructed $\eta$", outdir / "reco_eta", rlabel)
        if "pred_phi" in tracks:
            plot_reco_property(tracks, "pred_phi", np.linspace(-3.2, 3.2, 33),
                               r"Reconstructed $\phi$",
                               outdir / "reco_phi", rlabel)
        if "pred_d0" in tracks:
            plot_reco_property(tracks, "pred_d0", np.linspace(-10.0, 10.0, 41),
                               r"Reconstructed $d_0$ [mm]",
                               outdir / "reco_d0", rlabel)
            plot_reco_property(tracks, "pred_z0", np.linspace(-200.0, 200.0, 41),
                               r"Reconstructed $z_0$ [mm]",
                               outdir / "reco_z0", rlabel)
        if "resid_d0" in tracks:
            plot_residuals(tracks, outdir / "residuals", rlabel)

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
        "d0": rng.normal(0, 1.0, n_particles),
        "z0": rng.normal(0, 50.0, n_particles),
        "q": rng.choice([-1.0, 1.0], n_particles),
        "n_hits": n_hits,
        "matched_dm": matched_dm, "matched_perfect": matched_pm,
    })

    # reco side: matched tracks smeared + fakes concentrated at low pT
    n_match = int(matched_dm.sum())
    n_fake = int(0.15 * n_match)
    n_reco = n_match + n_fake
    pred_pt = np.concatenate([
        pt[matched_dm] * rng.normal(1.0, 0.05, n_match),
        1.0 + rng.exponential(1.0, n_fake),
    ])
    pred_eta = np.concatenate([
        eta[matched_dm] + rng.normal(0, 0.01, n_match),
        rng.uniform(-4, 4, n_fake),
    ])
    is_fake = np.concatenate([np.zeros(n_match, bool), np.ones(n_fake, bool)])
    is_dup = np.concatenate([
        rng.random(n_match) < 0.02, np.zeros(n_fake, bool)
    ])

    # class scores: matched confident, fakes broad and lower
    class_score = np.concatenate([
        np.clip(1.0 - rng.exponential(0.06, n_match), 0.5, 1.0),
        np.clip(rng.normal(0.7, 0.12, n_fake), 0.5, 1.0),
    ])
    # purity/completeness: matched near 1; fakes below the 0.5 majority line
    purity = np.concatenate([
        np.clip(rng.beta(18, 1.5, n_match), 0, 1),
        rng.uniform(0.05, 0.5, n_fake),
    ])
    completeness = np.concatenate([
        np.clip(rng.beta(14, 2.0, n_match), 0, 1),
        rng.uniform(0.05, 0.6, n_fake),
    ])

    # parameter residuals only for DM-matched tracks
    def _resid(width):
        r = np.full(n_reco, np.nan)
        r[:n_match] = rng.normal(0, width, n_match)
        return r

    tracks = pd.DataFrame({
        "event_id": rng.integers(0, 100, n_reco),
        "pred_pt": pred_pt, "pred_eta": pred_eta,
        "pred_phi": rng.uniform(-np.pi, np.pi, n_reco),
        # matched tracks: truth-like perigees; fakes: broader spread
        "pred_d0": np.concatenate([
            rng.normal(0, 1.2, n_match), rng.normal(0, 4.0, n_fake)
        ]),
        "pred_z0": np.concatenate([
            rng.normal(0, 55.0, n_match), rng.normal(0, 120.0, n_fake)
        ]),
        "n_hits": rng.integers(3, 12, n_reco),
        "class_score": class_score,
        "purity": purity, "completeness": completeness,
        "matched_dm": ~is_fake, "matched_perfect": ~is_fake & ~is_dup,
        "is_fake": is_fake, "is_duplicate": is_dup,
        "resid_d0": _resid(1.2), "resid_z0": _resid(5.0),
        "resid_theta": _resid(0.02), "resid_phi": _resid(0.02),
        "resid_qop": _resid(0.05), "resid_pt_rel": _resid(0.1),
    })

    # rejected query slots: scores piled near zero
    n_rejected = 100 * 900
    queries = pd.DataFrame({
        "event_id": rng.integers(0, 100, n_rejected + n_reco),
        "class_score": np.concatenate([
            np.clip(rng.beta(1, 25, n_rejected), 0, 0.499), class_score
        ]),
        "accepted": np.concatenate([
            np.zeros(n_rejected, bool), np.ones(n_reco, bool)
        ]),
    })

    outdir.mkdir(parents=True, exist_ok=True)
    particles.to_parquet(outdir / "particles.parquet")
    tracks.to_parquet(outdir / "tracks.parquet")
    queries.to_parquet(outdir / "queries.parquet")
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
    p.add_argument("--logy", action="store_true",
                   help="Log-scale y-axis on efficiency and rate plots")
    args = p.parse_args()

    _style()
    indir = Path(args.input)
    if args.toy:
        make_toy(indir)
    make_all_plots(indir, Path(args.output), args.rlabel, logy=args.logy)


if __name__ == "__main__":
    main()

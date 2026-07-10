"""Track-to-particle matching criteria for evaluation.

Hit assignment
--------------
Model output is turned into disjoint reconstructed tracks by exclusive
assignment: queries passing the class threshold are "accepted", and every
hit is assigned to the accepted query with the highest mask probability for
it, provided that probability passes the mask threshold (else the hit is
left unassigned). Each hit therefore belongs to at most one reconstructed
track, as required by both matching criteria below.

Matching criteria
-----------------
Double majority (DM): a reconstructed track and a truth particle are
matched if the particle contributes a strict majority (>50%) of the
track's hits AND the track contains a strict majority (>50%) of the
particle's hits. The double condition makes the matching one-to-one by
construction.

Perfect matching (PM): the reconstructed track's hit set is exactly the
truth particle's hit set — every particle hit found, no extra hits. A
strictly stronger condition than DM; used as an auxiliary diagnostic.

Reconstructed-track categories
------------------------------
majority particle : the particle owning >50% of the track's hits (if any)
fake              : track with no majority particle
duplicate         : track whose majority particle's largest-overlap track
                    is a different track (extra reconstructions)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


def assign_hits(
    mask_logits: torch.Tensor,   # (N_q, N_hits) raw logits
    class_logits: torch.Tensor,  # (N_q, 1) raw logits
    class_threshold: float = 0.5,
    mask_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exclusively assign each hit to one accepted query.

    Returns
    -------
    hit_pred  : (N_hits,) int64 — reconstructed-track index [0, P) or -1
    query_idx : (P,) int64 — original query index of each reconstructed track
    """
    with torch.no_grad():
        accepted = (
            torch.sigmoid(class_logits.squeeze(-1)) >= class_threshold
        ).nonzero(as_tuple=True)[0]
        n_hits = mask_logits.shape[1]
        if len(accepted) == 0:
            return np.full(n_hits, -1, dtype=np.int64), accepted.cpu().numpy()

        probs = torch.sigmoid(mask_logits[accepted])       # (P, N_hits)
        best = probs.argmax(dim=0)                          # (N_hits,)
        best_p = probs.gather(0, best.unsqueeze(0)).squeeze(0)
        hit_pred = torch.where(
            best_p >= mask_threshold, best, torch.full_like(best, -1)
        )
    return hit_pred.cpu().numpy(), accepted.cpu().numpy()


@dataclass
class EventMatching:
    """Per-event matching result (arrays indexed by truth track / reco track)."""

    # truth side (T,)
    truth_matched_dm: np.ndarray       # bool
    truth_matched_perfect: np.ndarray  # bool
    truth_n_hits: np.ndarray           # int
    # reco side (P,)
    reco_n_hits: np.ndarray            # int
    reco_matched_dm: np.ndarray        # bool
    reco_matched_perfect: np.ndarray   # bool
    reco_is_fake: np.ndarray           # bool — no majority particle
    reco_is_duplicate: np.ndarray      # bool — extra reco of a particle
    reco_purity: np.ndarray            # float — best overlap / reco hits
    reco_completeness: np.ndarray      # float — best overlap / that particle's hits
    reco_matched_truth: np.ndarray     # int — DM-matched truth index or -1


def match_event(
    hit_pred: np.ndarray,   # (N_hits,) reco index or -1
    hit_true: np.ndarray,   # (N_hits,) truth index or -1
    n_true: int,
    n_reco: int | None = None,
) -> EventMatching:
    """Match reconstructed tracks to truth tracks for one event."""
    if n_reco is None:
        n_reco = int(hit_pred.max()) + 1 if hit_pred.size and hit_pred.max() >= 0 else 0

    truth_n_hits = np.bincount(hit_true[hit_true >= 0], minlength=n_true)
    reco_n_hits = np.bincount(hit_pred[hit_pred >= 0], minlength=n_reco)

    truth_dm = np.zeros(n_true, dtype=bool)
    truth_pm = np.zeros(n_true, dtype=bool)
    reco_dm = np.zeros(n_reco, dtype=bool)
    reco_pm = np.zeros(n_reco, dtype=bool)
    reco_fake = np.ones(n_reco, dtype=bool)
    reco_dup = np.zeros(n_reco, dtype=bool)
    reco_purity = np.zeros(n_reco, dtype=np.float64)
    reco_completeness = np.zeros(n_reco, dtype=np.float64)
    reco_matched_truth = np.full(n_reco, -1, dtype=np.int64)

    both = (hit_pred >= 0) & (hit_true >= 0)
    if n_true == 0 or n_reco == 0 or not both.any():
        return EventMatching(
            truth_dm, truth_pm, truth_n_hits,
            reco_n_hits, reco_dm, reco_pm, reco_fake, reco_dup,
            reco_purity, reco_completeness, reco_matched_truth,
        )

    # Sparse (reco, truth) overlap counts
    keys = hit_pred[both].astype(np.int64) * n_true + hit_true[both].astype(np.int64)
    unique_keys, overlap = np.unique(keys, return_counts=True)
    pk = unique_keys // n_true   # reco index of each pair
    tk = unique_keys % n_true    # truth index of each pair

    # Majority of the reco track's hits from this particle (strict)
    reco_majority = overlap * 2 > reco_n_hits[pk]
    # Majority of the particle's hits in this reco track (strict)
    truth_majority = overlap * 2 > truth_n_hits[tk]

    dm_pair = reco_majority & truth_majority
    truth_dm[tk[dm_pair]] = True
    reco_dm[pk[dm_pair]] = True
    reco_matched_truth[pk[dm_pair]] = tk[dm_pair]

    # Per-reco best pair (largest overlap) -> purity / completeness
    order_best = np.lexsort((-overlap, pk))
    first_of_reco = np.ones(len(order_best), dtype=bool)
    sorted_p = pk[order_best]
    first_of_reco[1:] = sorted_p[1:] != sorted_p[:-1]
    best = order_best[first_of_reco]
    reco_purity[pk[best]] = overlap[best] / np.maximum(reco_n_hits[pk[best]], 1)
    reco_completeness[pk[best]] = (
        overlap[best] / np.maximum(truth_n_hits[tk[best]], 1)
    )

    pm_pair = (overlap == reco_n_hits[pk]) & (overlap == truth_n_hits[tk])
    truth_pm[tk[pm_pair]] = True
    reco_pm[pk[pm_pair]] = True

    # Fakes: reco tracks with no majority particle
    reco_fake[pk[reco_majority]] = False

    # Duplicates: among reco tracks sharing the same majority particle, the
    # one with the largest overlap is the primary; the rest are duplicates.
    maj_p = pk[reco_majority]
    maj_t = tk[reco_majority]
    maj_o = overlap[reco_majority]
    if len(maj_t):
        order = np.lexsort((-maj_o, maj_t))     # group by particle, best first
        first_of_group = np.ones(len(order), dtype=bool)
        sorted_t = maj_t[order]
        first_of_group[1:] = sorted_t[1:] != sorted_t[:-1]
        reco_dup[maj_p[order[~first_of_group]]] = True

    return EventMatching(
        truth_dm, truth_pm, truth_n_hits,
        reco_n_hits, reco_dm, reco_pm, reco_fake, reco_dup,
        reco_purity, reco_completeness, reco_matched_truth,
    )

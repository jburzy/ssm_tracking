"""Unit tests for the double-majority and perfect matching criteria."""

import numpy as np
import torch

from ssm_tracking.matching import assign_hits, match_event


def test_perfect_match():
    # reco 0 == truth 0 exactly
    hit_true = np.array([0, 0, 0, -1])
    hit_pred = np.array([0, 0, 0, -1])
    m = match_event(hit_pred, hit_true, n_true=1)
    assert m.truth_matched_dm[0] and m.truth_matched_perfect[0]
    assert m.reco_matched_dm[0] and m.reco_matched_perfect[0]
    assert not m.reco_is_fake[0] and not m.reco_is_duplicate[0]


def test_double_majority_not_perfect():
    # truth 0 has 4 hits; reco 0 finds 3 of them + 1 noise hit:
    # 3/4 of reco hits from particle (majority), 3/4 of particle found (majority)
    hit_true = np.array([0, 0, 0, 0, -1])
    hit_pred = np.array([0, 0, 0, -1, 0])
    m = match_event(hit_pred, hit_true, n_true=1)
    assert m.truth_matched_dm[0]
    assert not m.truth_matched_perfect[0]


def test_exactly_half_fails_dm():
    # strict majority: 2 of 4 truth hits found -> NOT matched
    hit_true = np.array([0, 0, 0, 0])
    hit_pred = np.array([0, 0, -1, -1])
    m = match_event(hit_pred, hit_true, n_true=1)
    assert not m.truth_matched_dm[0]


def test_fake_track():
    # reco 0 made entirely of noise hits
    hit_true = np.array([-1, -1, 0, 0, 0])
    hit_pred = np.array([0, 0, 1, 1, 1])
    m = match_event(hit_pred, hit_true, n_true=1)
    assert m.reco_is_fake[0]
    assert not m.reco_is_fake[1]
    assert m.truth_matched_dm[0]


def test_duplicate_detection():
    # truth 0 split across reco 0 (4 hits) and reco 1 (2 hits): reco 1's hits
    # are all from particle 0 (majority of reco) but particle majority sits
    # in reco 0 -> reco 0 DM-matched, reco 1 duplicate
    hit_true = np.array([0, 0, 0, 0, 0, 0])
    hit_pred = np.array([0, 0, 0, 0, 1, 1])
    m = match_event(hit_pred, hit_true, n_true=1)
    assert m.truth_matched_dm[0]
    assert m.reco_matched_dm[0] and not m.reco_matched_dm[1]
    assert not m.reco_is_duplicate[0] and m.reco_is_duplicate[1]
    assert not m.reco_is_fake[1]  # it has a majority particle, just a duplicate


def test_dm_is_one_to_one():
    # two truths, two recos, clean separation
    hit_true = np.array([0, 0, 0, 1, 1, 1])
    hit_pred = np.array([0, 0, 0, 1, 1, 1])
    m = match_event(hit_pred, hit_true, n_true=2)
    assert m.truth_matched_dm.all() and m.reco_matched_dm.all()
    assert m.truth_matched_perfect.all()


def test_empty_event():
    m = match_event(np.array([-1, -1]), np.array([-1, -1]), n_true=0)
    assert len(m.truth_matched_dm) == 0
    assert len(m.reco_matched_dm) == 0


def test_assign_hits_exclusive():
    # 3 queries, 4 hits; only queries 0 and 2 accepted; each hit goes to the
    # single highest-probability accepted query (or none below threshold)
    mask_logits = torch.tensor([
        [5.0, 5.0, -5.0, -5.0],
        [9.0, 9.0, 9.0, 9.0],    # rejected by class threshold
        [-5.0, 4.0, 5.0, -5.0],
    ])
    class_logits = torch.tensor([[5.0], [-5.0], [5.0]])
    hit_pred, accepted = assign_hits(mask_logits, class_logits)
    assert accepted.tolist() == [0, 2]
    # hit 0 -> query 0 (reco 0); hit 1 -> query 0 wins tie-break by argmax;
    # hit 2 -> query 2 (reco 1); hit 3 -> below mask threshold everywhere
    assert hit_pred[0] == 0
    assert hit_pred[2] == 1
    assert hit_pred[3] == -1
    # every assigned hit belongs to exactly one reco track by construction
    assert hit_pred.max() < 2

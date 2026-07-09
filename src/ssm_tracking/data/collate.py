"""Collation for variable-size events.

Events differ wildly in N_hits and N_tracks, so we train with batch_size=1
(one full event per step). The collate function strips the spurious outer
batch dimension so downstream code sees plain (N, ...) tensors.
"""

from __future__ import annotations

from typing import Dict, List

import torch


def collate_single_event(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    assert len(batch) == 1, "tracking datasets must be used with batch_size=1"
    return batch[0]

"""Modular data loaders producing a common per-event sample format.

Every dataset yields dicts with the keys documented in
:mod:`ssm_tracking.data.event` — hits are always sorted by pseudorapidity
(eta ascending) so the Mamba backbone consumes a physically meaningful
1D sequence.
"""

from .collate import collate_single_event
from .datamodule import TrackingDataModule, build_dataset

__all__ = ["collate_single_event", "TrackingDataModule", "build_dataset"]

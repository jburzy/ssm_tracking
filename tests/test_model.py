"""Model / loss smoke tests on synthetic data.

The Mamba CUDA kernels require a GPU; backbone tests are skipped on CPU-only
machines, while the head and loss run anywhere.
"""

import pytest
import torch

from ssm_tracking.config import ExperimentConfig, ModelConfig, TrainingConfig
from ssm_tracking.loss import TrackingLoss
from ssm_tracking.metrics import compute_metrics
from ssm_tracking.models import HitEncoder, TrackQueryHead

CUDA = torch.cuda.is_available()


def _small_model_cfg() -> ModelConfig:
    return ModelConfig(
        d_model=32, n_layers=2, n_regions=3, n_layer_ids=7,
        region_embed_dim=4, layer_embed_dim=4,
        n_decoder_layers=2, n_heads=4, d_ff=64,
        n_track_queries=16, d_mask=16,
    )


def _synthetic_event(n_hits=100, n_tracks=5, device="cpu"):
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(n_hits, 5, generator=g).to(device)
    region = torch.randint(0, 3, (n_hits,), generator=g).to(device)
    layer = torch.randint(0, 7, (n_hits,), generator=g).to(device)
    ids = torch.randint(-1, n_tracks, (n_hits,), generator=g).to(device)
    params = torch.randn(n_tracks, 5, generator=g).to(device)
    return feats, region, layer, ids, params


def test_encoder_head_loss_cpu():
    cfg = _small_model_cfg()
    feats, region, layer, ids, params = _synthetic_event()

    encoder = HitEncoder(cfg)
    head = TrackQueryHead(cfg)
    loss_fn = TrackingLoss(TrainingConfig(), cfg)

    emb = encoder(feats, region, layer)
    assert emb.shape == (100, cfg.d_model)

    preds = head(emb)
    assert len(preds) == cfg.n_decoder_layers
    class_logits, track_params, mask_logits = preds[-1]
    assert class_logits.shape == (cfg.n_track_queries, 1)
    assert track_params.shape == (cfg.n_track_queries, 5)
    assert mask_logits.shape == (cfg.n_track_queries, 100)

    loss, loss_dict = loss_fn(preds, ids, params)
    assert torch.isfinite(loss)
    loss.backward()
    assert "loss_mask" in loss_dict

    metrics = compute_metrics(mask_logits.detach(), class_logits.detach(), ids)
    assert 0.0 <= metrics.efficiency <= 1.0


def test_loss_empty_event():
    cfg = _small_model_cfg()
    loss_fn = TrackingLoss(TrainingConfig(), cfg)
    n_q, n_hits = cfg.n_track_queries, 50
    preds = [(torch.zeros(n_q, 1), torch.zeros(n_q, 5), torch.zeros(n_q, n_hits))]
    ids = torch.full((n_hits,), -1, dtype=torch.long)
    params = torch.zeros(0, 5)
    loss, _ = loss_fn(preds, ids, params)
    assert torch.isfinite(loss)


@pytest.mark.skipif(not CUDA, reason="Mamba kernels require CUDA")
def test_full_forward_cuda():
    from ssm_tracking.models import MambaBackbone
    from ssm_tracking.module import SSMTrackingModule

    cfg = ExperimentConfig(model=_small_model_cfg())
    model = SSMTrackingModule(cfg).cuda()
    feats, region, layer, ids, params = _synthetic_event(device="cuda")
    batch = {
        "hit_features": feats, "hit_region": region, "hit_layer": layer,
        "hit_track_ids": ids, "track_params": params,
    }
    preds = model(batch)
    loss, _ = model.loss_fn(preds, ids, params)
    loss.backward()
    assert torch.isfinite(loss)

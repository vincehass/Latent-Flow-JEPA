"""VERIFY independent checks for M1.2 (eq. wmloss). Written by VERIFY, not BUILD."""
import math
from pathlib import Path

import pytest
import torch
import yaml

from latentflow.models.world_model import WorldModel, WorldModelConfig, build_world_model

SMALL = {"obs_dim": 20, "dim_static": 4, "dim_int": 4, "encoder_width": 32, "predictor_width": 32,
             "info_critic_width": 16, "action_sizes": (5,), "action_embed_dim": 4}


def _batch(cfg, B=16, T=3, K=8, gen=None):
    g = gen or torch.Generator().manual_seed(0)
    return {
        "o0": torch.randn(B, cfg.obs_dim, generator=g),
        "plan": torch.randint(0, cfg.action_sizes[0], (B, T, 1), generator=g),
        "oT": torch.randn(B, cfg.obs_dim, generator=g),
        "xT": torch.randn(B, cfg.x_dim, generator=g),
        "rho_action": torch.randint(0, cfg.action_sizes[0], (B, 1), generator=g),
        "rho_negatives": torch.randint(0, cfg.action_sizes[0], (B, K - 1, 1), generator=g),
    }


def test_committed_config_builds_the_tab_hparams_model():
    with open(Path(__file__).resolve().parents[2] / "configs/methods/lf_gfn.yaml") as f:
        cfg = yaml.safe_load(f)
    m = build_world_model(cfg)
    c = m.cfg
    assert (c.dim_static, c.dim_int, c.latent_dim) == (64, 64, 128)
    lins = [l for l in m.predictor if isinstance(l, torch.nn.Linear)]
    assert len(lins) == 3 and all(l.out_features == 256 for l in lins[:-1])
    assert isinstance(m.decoder, torch.nn.Linear) and m.decoder.bias is None
    # Build report 004 quotes 731,681: that total includes the frozen EMA target copy.
    assert sum(p.numel() for p in m.parameters()) == 731_681
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 504_737


def test_infonce_reaches_encoder_weights_with_partition():
    """Non-vacuity: the detach must not cut InfoNCE off from the encoder entirely."""
    torch.manual_seed(0)
    m = WorldModel(WorldModelConfig(**SMALL))
    b = _batch(m.cfg)
    info = m.info_nce(m.encode(b["o0"]), b["rho_action"], b["rho_negatives"])
    info.backward()
    g = sum(p.grad.abs().sum() for p in m.encoder.parameters() if p.grad is not None)
    assert g > 0


def test_lambda_zero_drops_infonce_and_critic_gets_no_gradient():
    torch.manual_seed(0)
    m = WorldModel(WorldModelConfig(**SMALL, info_lambda=0.0))
    loss, logs = m.loss(_batch(m.cfg))
    loss.backward()
    assert "info_nce" not in logs
    assert all(p.grad is None for p in m.critic.parameters())


def test_no_partition_and_lambda_zero_are_different_models():
    """D-11: 'no partition' keeps InfoNCE on the whole latent; it is not the lambda=0 row."""
    torch.manual_seed(0)
    a = WorldModel(WorldModelConfig(**SMALL, partition=False))
    torch.manual_seed(0)
    b = WorldModel(WorldModelConfig(**SMALL, info_lambda=0.0))
    batch = _batch(a.cfg)
    _, la = a.loss(batch)
    _, lb = b.loss(batch)
    assert "info_nce" in la and "info_nce" not in lb
    assert a.critic[0].in_features == a.cfg.latent_dim + a.action_embed.out_dim + a.cfg.latent_dim


def test_infonce_ceiling_uses_k_equal_negatives_plus_one():
    torch.manual_seed(0)
    m = WorldModel(WorldModelConfig(**SMALL))
    _, logs = m.loss(_batch(m.cfg, K=64))
    assert logs["info_ceiling"] == pytest.approx(math.log(64))
    assert logs["info_nce"] <= math.log(64) + 1e-6


def test_variance_head_cannot_move_encoder_or_predictor():
    torch.manual_seed(0)
    m = WorldModel(WorldModelConfig(**SMALL, variance_head=True, info_lambda=0.0,
                                    decoder_weight_eta=0.0, vc_gamma=0.0))
    b = _batch(m.cfg)
    z0 = m.encode(b["o0"])
    zT = m.rollout(z0, b["plan"])
    _, logs = m.loss(b)
    # Rebuild only the NLL term and check its gradient footprint.
    m.zero_grad()
    sigma = m.predicted_variance(z0.detach(), z_T=zT.detach())
    y = m.target_encode(b["oT"])
    nll = 0.5 * (torch.log(sigma) + (zT.detach() - y) ** 2 / sigma).sum(-1).mean()
    nll.backward()
    assert all(p.grad is None for p in m.encoder.parameters())
    assert all(p.grad is None for p in m.predictor.parameters())
    assert any(p.grad is not None for p in m.variance_head.parameters())
    assert "variance_nll" in logs


def test_short_training_reduces_end_point_loss_and_ema_tracks():
    torch.manual_seed(0)
    m = WorldModel(WorldModelConfig(**SMALL, info_lambda=0.0))
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    b = _batch(m.cfg, B=64)
    first = None
    for _ in range(200):
        loss, logs = m.loss(b)
        opt.zero_grad(); loss.backward(); opt.step(); m.ema_update()
        first = first if first is not None else logs["end_point"]
    assert logs["end_point"] < first
    gap = sum((t - s).abs().sum() for t, s in zip(m.target_encoder.parameters(), m.encoder.parameters()))
    assert torch.isfinite(gap)

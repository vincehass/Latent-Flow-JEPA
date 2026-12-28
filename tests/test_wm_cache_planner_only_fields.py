"""`latent_reward` is in the `world_model` block and phase 1 never reads it (report 087).

The world-model cache key promises that a hit is the *same* model. `latent_reward` configures the
reward the planner ranks with; `WorldModel.loss` does not reference it. Keeping it in the key splits
one model into two cache entries, which costs a phase-1 retrain per seed and -- the reason this is
worth a PR -- makes the decoded-versus-latent comparison **unpaired at the model**: two trainings
whose agreement nobody checked, instead of one checkpoint file both arms load.

The exclusion is only safe while the field really cannot change a weight, so that premise is tested
directly by training, not inferred from reading the loss.
"""
from __future__ import annotations

import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig
from latentflow.utils.wm_cache import (
    PLANNER_ONLY_WM_FIELDS,
    cache_key,
    world_model_spec,
)

WM_KWARGS = {"obs_dim": 12, "dim_static": 8, "dim_int": 8, "action_sizes": (7,), "horizon": 3,
             "encoder_layers": 1, "encoder_width": 32, "predictor_width": 32,
             "info_critic_width": 32, "variance_head_width": 32, "latent_reward": False}
TRAIN = {"steps": 10, "batch_size": 4, "lr": 1e-3, "grad_clip": 1.0, "cosine_to_zero": False}


def _spec(**wm):
    kwargs = {**WM_KWARGS, **wm}
    return world_model_spec("lf", kwargs, {}, TRAIN, {"task": "GRN-500"}, 0, torch.device("cpu"))


# --------------------------------------------------------------- the field is out of the key


def test_the_planner_only_field_is_not_in_the_spec():
    assert "latent_reward" not in _spec()["world_model"]
    assert PLANNER_ONLY_WM_FIELDS == ("latent_reward",)


def test_the_two_reward_arms_share_one_cache_entry():
    assert cache_key(_spec(latent_reward=False)) == cache_key(_spec(latent_reward=True))


def test_a_field_that_does_change_a_weight_still_changes_the_key():
    """The positive control. Without it, a spec that dropped the whole block would pass above."""
    assert cache_key(_spec()) != cache_key(_spec(predictor_width=64))
    assert cache_key(_spec()) != cache_key(_spec(encoder_layers=2))
    assert _spec()["world_model"]["predictor_width"] == 32


# --------------------------------------------------------------- and the premise is measured


def _train_a_little(cfg: WorldModelConfig, seed: int = 0) -> dict:
    """A few real optimiser steps on fixed batches, so the comparison is of trained weights."""
    torch.manual_seed(seed)
    model = WorldModel(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed + 1)
    batches = [{"o0": torch.randn(4, cfg.obs_dim, generator=g),
                "plan": torch.randint(0, cfg.action_sizes[0], (4, cfg.horizon, 1), generator=g),
                "oT": torch.randn(4, cfg.obs_dim, generator=g),
                "xT": torch.randn(4, cfg.obs_dim, generator=g)} for _ in range(5)]
    for batch in batches:
        opt.zero_grad()
        out = model.loss(batch)
        loss = out[0] if isinstance(out, tuple) else (out["loss"] if isinstance(out, dict) else out)
        loss.backward()
        opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_training_does_not_depend_on_the_planner_only_field():
    """The premise the exclusion rests on, trained rather than read off the source.

    If `latent_reward` ever reaches the loss, this goes red before any run can be handed a
    checkpoint trained under the other setting.
    """
    plain = _train_a_little(WorldModelConfig(**{**WM_KWARGS, "latent_reward": False}))
    latent = _train_a_little(WorldModelConfig(**{**WM_KWARGS, "latent_reward": True}))
    assert set(plain) == set(latent)
    for key in plain:
        assert torch.equal(plain[key], latent[key]), f"{key} differs between the two reward arms"


def test_the_training_comparison_can_detect_a_difference():
    """The positive control for the test above: it must be able to fail.

    A comparison of two identically-seeded trainings passes for any pair of settings that both do
    nothing, so a setting that *does* reach the loss has to come out different here.
    """
    plain = _train_a_little(WorldModelConfig(**{**WM_KWARGS, "latent_reward": False}))
    wider = _train_a_little(WorldModelConfig(**{**WM_KWARGS, "predictor_width": 64}))
    differing = [k for k in plain if k in wider and plain[k].shape == wider[k].shape
                 and not torch.equal(plain[k], wider[k])]
    assert differing or set(plain) != set(wider)


def test_an_unknown_world_model_field_is_kept(tmp_path):
    """Only the named fields are dropped. A typo in a config must not silently share a key."""
    spec = _spec(some_new_knob=7)
    assert spec["world_model"]["some_new_knob"] == 7
    assert cache_key(spec) != cache_key(_spec())

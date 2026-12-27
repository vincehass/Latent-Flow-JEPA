"""`latent_reward`: the reward with no decoder on the planner's path.

Why (report 078, from F-14). `log_reward` is `-||D z_T - x*||^2`, and the decoder is on the path
**only** to bring the prediction into `x*`'s space. Encode the target instead and the reward becomes
`-||z_T - sg[f_target(x*)]||^2`, which is the end-point training term evaluated at the goal: the
quantity the objective already optimises becomes the quantity the planner ranks, and the gap F-4
names closes by construction rather than by adding a term. It is why published latent world models
need no decoder.

Default **False**, at which `log_reward` is bit-identical to `prop:endpoint`(c) -- the first test
below, asserted against an explicit reconstruction rather than against the method calling itself.

The refusals are half the content. A latent reward cannot take D-73's mask (it indexes measurement
slots), cannot run on a task whose `x*` is not an observation (it encodes `x*`), and must not reuse
the measurement-space variance penalty (`tr(D Sigma D^T)` is derived after the decoder). Each is
raised rather than silently degraded, because every one of them would otherwise score a different
quantity and say nothing.
"""
import math

import pytest
import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig

B, T = 16, 3


def make_cfg(**kw) -> WorldModelConfig:
    base = {"obs_dim": 12, "dim_static": 8, "dim_int": 8, "action_sizes": (7,), "horizon": T,
            "encoder_layers": 1, "encoder_width": 32, "predictor_width": 32,
            "info_critic_width": 32, "variance_head_width": 32}
    base.update(kw)
    return WorldModelConfig(**base)


def _z_and_target(wm, seed=0):
    g = torch.Generator().manual_seed(seed)
    z_T = torch.randn(B, wm.cfg.latent_dim, generator=g)
    x_star = torch.randn(B, wm.cfg.obs_dim, generator=g)
    return z_T, x_star


# --------------------------------------------------------------- the default is untouched
def test_at_the_default_the_reward_is_the_decoded_one_it_always_was():
    """Reconstructed from the formula, not read back from `log_reward`."""
    torch.manual_seed(0)
    wm = WorldModel(make_cfg())
    z_T, x_star = _z_and_target(wm)
    want = -((wm.decode(z_T) - x_star) ** 2).sum(dim=-1)
    assert torch.allclose(wm.log_reward(z_T, x_star), want, atol=1e-6)
    assert wm.cfg.latent_reward is False


def test_the_flag_changes_the_reward():
    """The positive control: without it every test here passes for a flag wired to nothing."""
    torch.manual_seed(0)
    plain = WorldModel(make_cfg())
    z_T, x_star = _z_and_target(plain)
    torch.manual_seed(0)
    latent = WorldModel(make_cfg(latent_reward=True))
    assert not torch.allclose(latent.log_reward(z_T, x_star), plain.log_reward(z_T, x_star))


# ------------------------------------------------------------------- what the flag computes
def test_it_is_the_end_point_term_evaluated_at_the_goal():
    """The whole claim, in one assertion: the reward equals the training term with x* for o_T."""
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(latent_reward=True))
    z_T, x_star = _z_and_target(wm)
    end_point_term = ((z_T - wm.target_encode(x_star)) ** 2).sum(dim=-1)
    assert torch.allclose(wm.log_reward(z_T, x_star), -end_point_term, atol=1e-6)


def test_the_goal_is_embedded_by_the_TARGET_encoder_not_the_online_one():
    """`sg[f_target(.)]` is the end-point term's right argument, so it must be this reward's too.

    The two agree at initialisation only if the EMA copy has not moved, so the encoder is perturbed
    first -- without that, `encode` and `target_encode` are the same function and the test passes
    for either.
    """
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(latent_reward=True))
    with torch.no_grad():
        for p in wm.encoder.parameters():
            p.add_(0.5)
    z_T, x_star = _z_and_target(wm)
    assert not torch.allclose(wm.encode(x_star), wm.target_encode(x_star), atol=1e-3)
    assert torch.allclose(wm.reward_target(x_star), wm.target_encode(x_star), atol=1e-6)
    got = wm.log_reward(z_T, x_star)
    assert torch.allclose(got, -((z_T - wm.target_encode(x_star)) ** 2).sum(dim=-1), atol=1e-6)
    assert not torch.allclose(got, -((z_T - wm.encode(x_star)) ** 2).sum(dim=-1), atol=1e-3)


def test_the_goal_embedding_carries_no_gradient():
    """`target_encode` is `@torch.no_grad` and the reward must not route around it."""
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(latent_reward=True))
    _, x_star = _z_and_target(wm)
    assert wm.reward_target(x_star).requires_grad is False


def test_the_variance_term_is_the_trace_of_sigma_not_of_D_sigma_DT():
    """`prop:endpoint`(c) penalises after the decoder; with no decoder on the path it is tr(Sigma)."""
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(latent_reward=True, variance_head=True))
    z_T, x_star = _z_and_target(wm)
    sigma = torch.rand(B, wm.cfg.latent_dim) + 0.1
    base = wm.log_reward(z_T, x_star)
    got = wm.log_reward(z_T, x_star, sigma_diag=sigma)
    assert torch.allclose(base - got, sigma.sum(dim=-1), atol=1e-5)
    assert not torch.allclose(base - got, wm.variance_penalty(sigma), atol=1e-3)
    assert torch.allclose(wm.latent_variance_penalty(sigma), sigma.sum(dim=-1), atol=1e-6)


# ------------------------------------------------------------------------------ the refusals
def test_a_mask_is_refused_rather_than_applied_to_latent_coordinates():
    """D-73's mask indexes measurement slots; a latent coordinate is not one.

    Refused rather than dropped: a dropped mask scores every slot the task ignores and says nothing.
    """
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(latent_reward=True))
    z_T, x_star = _z_and_target(wm)
    with pytest.raises(ValueError, match="cannot be applied under `latent_reward`"):
        wm.log_reward(z_T, x_star, mask=torch.ones(wm.cfg.obs_dim))


def test_a_task_whose_target_is_not_an_observation_is_refused():
    """PushT-2 sets measure_dim=9: x* is a block pose the encoder has never seen."""
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(latent_reward=True, measure_dim=9))
    z_T = torch.randn(B, wm.cfg.latent_dim)
    with pytest.raises(ValueError, match="needs x\\* to be an OBSERVATION"):
        wm.log_reward(z_T, torch.randn(B, 9))


def test_the_goal_embedding_is_refused_when_the_flag_is_off():
    """So a caller cannot build the latent reward by hand while the config says otherwise."""
    torch.manual_seed(0)
    wm = WorldModel(make_cfg())
    with pytest.raises(ValueError, match="only defined under `latent_reward`"):
        wm.reward_target(torch.randn(B, wm.cfg.obs_dim))


def test_grn500s_shape_is_the_case_that_works():
    """`GRNEndPointDataset.batch` sets x_T = o_T and leaves measure_dim unset, which is why this
    reward is available on the main task with no new machinery."""
    wm = WorldModel(make_cfg(latent_reward=True))
    assert wm.cfg.measure_dim is None
    assert wm.cfg.x_dim == wm.cfg.obs_dim
    z_T, x_star = _z_and_target(wm)
    assert torch.isfinite(wm.log_reward(z_T, x_star)).all()


# -------------------------------------------------------------- the per-gene divisor follows
def test_per_gene_divides_by_the_latent_width_under_the_latent_reward():
    """One rule, not two: divide by the width of the vector whose squared norm was taken.

    The measurement is 12 wide here and the latent 16, so a divisor taken from the wrong one is
    visible. `beta`'s effective temperature is what moves if this is wrong.
    """
    import numpy as np

    from latentflow.planners.interface import model_log_reward

    torch.manual_seed(0)
    wm = WorldModel(make_cfg(latent_reward=True))
    assert wm.cfg.obs_dim == 12 and wm.cfg.latent_dim == 16
    x_star = np.zeros(wm.cfg.obs_dim, dtype=np.float32)
    z0 = torch.randn(4, wm.cfg.latent_dim)
    plans = torch.randint(0, 7, (4, T, 1))

    plain = model_log_reward(wm, x_star, per_gene=False)(z0, plans)
    scaled = model_log_reward(wm, x_star, per_gene=True)(z0, plans)
    assert torch.allclose(scaled * wm.cfg.latent_dim, plain, atol=1e-5)
    assert not torch.allclose(scaled * wm.cfg.obs_dim, plain, atol=1e-3)


def test_the_planner_path_refuses_a_mask_too():
    """The refusal has to hold where the planner enters, not only inside `log_reward`."""
    import numpy as np

    from latentflow.planners.interface import model_log_reward

    torch.manual_seed(0)
    wm = WorldModel(make_cfg(latent_reward=True))
    with pytest.raises(ValueError, match="cannot be applied under `latent_reward`"):
        model_log_reward(wm, np.zeros(wm.cfg.obs_dim, dtype=np.float32),
                         mask=np.ones(wm.cfg.obs_dim, dtype=np.float32))


def test_the_flag_is_declared_in_the_config():
    assert "latent_reward" in WorldModelConfig.__dataclass_fields__
    assert WorldModelConfig().latent_reward is False
    assert math.isfinite(1.0)

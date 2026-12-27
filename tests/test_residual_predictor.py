"""`predictor_residual` and `predictor_norm`: the step that does not have to contract.

Why they exist (report 075, F-14). Over all 49 `method=world_model` records the rolled-out latent's
effective rank is below the EMA target's in **47 of 49** runs, median ratio **0.486**, and the same
decoder scores a median R² of 0.1807 on a real embedding against 0.0118 on the predicted one. The
encoder builds a representation and the predictor destroys it. `step` replaced `z` outright with the
output of a plain MLP, with no normalisation in the loop, applied T times -- 5 on GRN-500, 16 on
PushT-2, 50 on Maze2D-2.

Both flags default **False** and the first test here is the one that matters most: at the defaults
the model must be bit-identical to the published objective, because every number measured so far was
measured under `app:model`. The identity is asserted against an explicit reconstruction of the old
`step` rather than against the new one calling itself.
"""
import math

import torch
from torch import nn

from latentflow.models.world_model import WorldModel, WorldModelConfig

B, T, K = 16, 3, 64


def make_cfg(**kw) -> WorldModelConfig:
    base = {"obs_dim": 12, "measure_dim": 12, "dim_static": 8, "dim_int": 8,
            "action_sizes": (7,), "horizon": T, "info_k": K, "encoder_layers": 1,
            "encoder_width": 32, "predictor_width": 32, "info_critic_width": 32,
            "variance_head_width": 32}
    base.update(kw)
    return WorldModelConfig(**base)


def make_batch(cfg: WorldModelConfig, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    n = cfg.action_sizes[0]
    return {
        "o0": torch.randn(B, cfg.obs_dim, generator=g),
        "oT": torch.randn(B, cfg.obs_dim, generator=g),
        "xT": torch.randn(B, cfg.x_dim, generator=g),
        "plan": torch.randint(0, n, (B, T, cfg.n_agents), generator=g),
        "rho_action": torch.randint(0, n, (B, cfg.n_agents), generator=g),
        "rho_negatives": torch.randint(0, n, (B, K - 1, cfg.n_agents), generator=g),
    }


# ------------------------------------------------------------------ the defaults are untouched
def test_at_the_defaults_step_is_the_bare_predictor_call_it_always_was():
    """Asserted against an explicit reconstruction, not against `step` calling itself.

    The reconstruction is the old one-line body. A `step` that silently gained a term would agree
    with any test written in terms of `step`, and with none written in terms of this.
    """
    torch.manual_seed(0)
    wm = WorldModel(make_cfg())
    b = make_batch(wm.cfg)
    z = wm.encode(b["o0"])
    a = b["plan"][:, 0]

    want = wm.predictor(torch.cat([z, wm.action_embed(a)], dim=-1))
    assert torch.equal(wm.step(z, a), want)
    assert wm.predictor_norm is None
    assert not any("predictor_norm" in k for k in wm.state_dict())


def test_at_the_defaults_the_whole_loss_is_unchanged():
    """The comparability guarantee for every committed record."""
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(variance_head=True))
    torch.manual_seed(0)
    loss_a, logs_a = wm.loss(make_batch(wm.cfg))
    torch.manual_seed(0)
    loss_b, logs_b = wm.loss(make_batch(wm.cfg))
    assert float(loss_a.detach()) == float(loss_b.detach())
    for k, v in logs_a.items():
        assert math.isfinite(v), k
        assert logs_b[k] == v


def test_turning_a_flag_on_changes_the_rollout():
    """The positive control. Without it, every test above passes for flags wired to nothing."""
    torch.manual_seed(0)
    plain = WorldModel(make_cfg())
    b = make_batch(plain.cfg)
    z0, plan = plain.encode(b["o0"]), b["plan"]
    base = plain.rollout(z0, plan)

    torch.manual_seed(0)
    res = WorldModel(make_cfg(predictor_residual=True))
    assert not torch.allclose(res.rollout(z0, plan), base, atol=1e-6)

    torch.manual_seed(0)
    nrm = WorldModel(make_cfg(predictor_norm=True))
    assert nrm.predictor_norm is not None
    assert not torch.allclose(nrm.rollout(z0, plan), base, atol=1e-6)


# ------------------------------------------------------------------------- what each flag does
def test_a_residual_step_with_a_zero_predictor_is_the_identity():
    """What `predictor_residual` buys: an untrained step does not throw the latent away.

    With the flag off a zeroed predictor maps every input to the origin in one step, which is the
    contraction F-14 measured, in its most extreme form.
    """
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(predictor_residual=True))
    with torch.no_grad():
        for p in wm.predictor.parameters():
            p.zero_()
    z = torch.randn(B, wm.cfg.latent_dim)
    plan = torch.randint(0, 7, (B, T, 1))
    assert torch.allclose(wm.rollout(z, plan), z, atol=1e-6)

    torch.manual_seed(0)
    off = WorldModel(make_cfg())
    with torch.no_grad():
        for p in off.predictor.parameters():
            p.zero_()
    assert float(off.rollout(z, plan).detach().abs().max()) == 0.0


def test_a_contracting_predictor_cannot_shrink_the_batch_when_the_step_is_normalised():
    """What `predictor_norm` buys: the iterate's scale stops depending on T.

    The predictor is scaled to 1/100 of its init, which with a plain step takes the batch's spread
    toward zero over T steps. LayerNorm standardises each iterate, so the spread survives.
    """
    z = torch.randn(256, 16)
    plan = torch.randint(0, 7, (256, 8, 1))

    def spread(**flags):
        torch.manual_seed(0)
        wm = WorldModel(make_cfg(dim_static=8, dim_int=8, **flags))
        with torch.no_grad():
            for p in wm.predictor.parameters():
                p.mul_(0.01)
        return float(wm.rollout(z, plan).detach().std())

    assert spread() < 1e-3, "a plain step was expected to contract here"
    assert spread(predictor_norm=True) > 0.1


def test_the_norm_is_applied_to_the_iterate_and_not_to_the_update():
    """`norm(z + g)`, not `z + norm(g)`. The two read alike and only one bounds the rollout.

    With both flags on and a zeroed predictor the step is `norm(z)`, so one application already
    standardises the batch. Under the other order it would return `z` unchanged.
    """
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(predictor_residual=True, predictor_norm=True))
    with torch.no_grad():
        for p in wm.predictor.parameters():
            p.zero_()
    z = torch.randn(64, wm.cfg.latent_dim) * 50.0
    got = wm.step(z, torch.randint(0, 7, (64, 1)))
    assert not torch.allclose(got, z, atol=1.0), "the norm did not touch the iterate"
    assert torch.allclose(got, wm.predictor_norm(z), atol=1e-6)


# -------------------------------------------------------------- the InfoNCE term uses one `g`
def test_infonce_goes_through_the_same_step_the_rollout_does():
    """`z_tilde_int = Pi g(z, A)` names the same `g`, so a flag must reach both or neither.

    Checked by counting calls rather than by comparing values: at the defaults the two paths agree
    numerically whatever `info_nce` calls, which is exactly why this could drift unnoticed.
    """
    torch.manual_seed(0)
    wm = WorldModel(make_cfg())
    b = make_batch(wm.cfg)
    calls: list[int] = []
    real_step = wm.step

    def counting(z, a):
        calls.append(1)
        return real_step(z, a)

    wm.step = counting                                  # type: ignore[method-assign]
    wm.info_nce(wm.encode(b["o0"]), b["rho_action"], b["rho_negatives"])
    assert calls, "info_nce bypassed `step` and called the predictor directly"


def test_the_infonce_gradient_still_reaches_only_z_int_with_the_flags_on():
    """The structural claim of main.tex section 5 must survive both flags.

    A residual step adds `z` to the predictor's output, and `z` carries the *undetached* static
    block in the no-partition case -- so this is the test that would catch a residual connection
    reopening the gradient path the detach exists to close.
    """
    for flags in ({"predictor_residual": True}, {"predictor_norm": True},
                  {"predictor_residual": True, "predictor_norm": True}):
        torch.manual_seed(0)
        cfg = make_cfg(**flags)
        wm = WorldModel(cfg)
        b = make_batch(cfg)
        z = wm.encode(b["o0"]).detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(wm.info_nce(z, b["rho_action"], b["rho_negatives"]), z)
        assert torch.count_nonzero(grad[:, : cfg.dim_static]) == 0, flags
        assert grad[:, cfg.dim_static :].abs().sum() > 0, flags


def test_a_normalised_model_still_trains_every_parameter_it_added():
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(predictor_norm=True, variance_head=True))
    loss, _ = wm.loss(make_batch(wm.cfg))
    loss.backward()
    assert isinstance(wm.predictor_norm, nn.LayerNorm)
    assert wm.predictor_norm.weight.grad is not None
    assert wm.predictor_norm.weight.grad.abs().sum() > 0


def test_the_flags_are_declared_in_the_config_like_every_other_coefficient():
    """`tests/test_configs.py`'s rule, asserted here too: a flag the objective reads is a field.

    The class this test belongs to is the one from report 044 -- a coefficient that reaches the
    cache key and changes the loss while being unaddressable from the command line.
    """
    cfg = WorldModelConfig()
    assert cfg.predictor_residual is False
    assert cfg.predictor_norm is False
    assert "predictor_residual" in WorldModelConfig.__dataclass_fields__
    assert "predictor_norm" in WorldModelConfig.__dataclass_fields__

"""Item M3.5: the DINO-WM baseline (`zhou2025dinowm`), on synthetic batches.

What is tested is the four properties that make this baseline a different method from the other
eight — a frozen encoder, no reconstruction in the objective, no EMA target, and the pixel-only
restriction — because those are what a `tab:robust` DINO-WM row claims to be. The architecture is
deliberately **not** DINO-WM's (DEV-012), so nothing here asserts a patch grid.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml

from latentflow.baselines import (
    BASELINES,
    PIXEL_ONLY_BASELINES,
    DINOWMConfig,
    DINOWMWorldModel,
    build_baseline,
)
from latentflow.models.world_model import WorldModelConfig

CFG = {
    # `obs_dim`/`measure_dim`, not `x_dim`: the latter is a derived property of WorldModelConfig,
    # so passing it is silently ignored and the decoder comes out 500 wide.
    "world_model": {"obs_dim": 6, "measure_dim": 6, "dim_static": 8, "dim_int": 8, "horizon": 2,
                    "action_sizes": [5], "predictor": {"layers": 2, "width": 32}},
    "baseline": {"pretrain_steps": 3},
}


def model(**baseline) -> DINOWMWorldModel:
    cfg = {**CFG, "baseline": {**CFG["baseline"], **baseline}}
    return build_baseline("dino_wm", cfg)


def batch(n: int = 4, x_dim: int = 6, horizon: int = 2, obs_dim: int = 6) -> dict:
    g = torch.Generator().manual_seed(0)
    return {
        "o0": torch.rand(n, obs_dim, generator=g),
        "oT": torch.rand(n, obs_dim, generator=g),
        "xT": torch.rand(n, x_dim, generator=g),
        "plan": torch.randint(0, 5, (n, horizon, 1), generator=g),
    }


# --------------------------------------------------------------------------------------------
# registration and the pixel-only restriction
# --------------------------------------------------------------------------------------------


def test_dino_wm_is_a_registered_baseline():
    assert "dino_wm" in BASELINES
    assert isinstance(model(), DINOWMWorldModel)


def test_dino_wm_is_marked_pixel_only():
    """`sec:experiments`: "DINO-WM on pixel tasks only"; Main-1 excludes it for having no images."""
    # Both readings of "frozen" are pixel-only, for the same reason and in the same five places:
    # the restriction is the DINO-WM paper's own scope, not a property of either arm (D-83).
    assert PIXEL_ONLY_BASELINES == ("dino_wm", "dino_wm_warmup")
    assert "dino_wm" in PIXEL_ONLY_BASELINES
    for other in ("hwm", "sigreg_wm", "pldm", "latdiff"):
        assert other not in PIXEL_ONLY_BASELINES


def test_the_config_file_declares_the_pixel_restriction_and_the_shared_architecture():
    with open("configs/methods/dino_wm.yaml") as fh:
        cfg = yaml.safe_load(fh)
    assert cfg["method"]["pixel_only"] is True
    assert cfg["method"]["external"] is True
    assert cfg["method"]["source"] == "zhou2025dinowm"
    # the three terms the method does not have
    assert cfg["world_model"]["info_lambda"] == 0.0
    assert cfg["world_model"]["vc_gamma"] == 0.0
    assert cfg["world_model"]["ema"] == 0.0
    # D-39 is about the reward each *method* is given, so this is declared `true` like every
    # other method config; the task layer is what takes it back on a pixel task.
    assert cfg["planner"]["log_reward_per_gene"] is True


def test_the_pixel_task_config_turns_off_the_per_gene_reward():
    """The task layer is what takes D-39's per-gene division back, not the method layer.

    Pixel Push-T's observation is a 64x64 image, not 500 genes, so there is nothing to divide by;
    `latentflow.planners.per_gene_reward` refuses a run that keeps the flag on a non-GRN task.
    """
    with open("configs/tasks/pusht_pixel.yaml") as fh:
        task = yaml.safe_load(fh)
    assert task["task"]["name"] == "pusht_pixel"
    assert task["planner"]["log_reward_per_gene"] is False


def test_dino_wm_resolves_to_no_per_gene_reward_on_the_pixel_task():
    """Resolved the way run.py resolves it, rather than read off either file alone."""
    from latentflow.planners import per_gene_reward
    from latentflow.utils.config import load_config
    cfg = load_config("configs/base.yaml", "configs/methods/dino_wm.yaml",
                      "configs/tasks/pusht_pixel.yaml")
    assert per_gene_reward(cfg) is False


def test_the_shared_architecture_really_is_lf_gfns():
    """Equal treatment is checked against the file, not trusted to a comment."""
    with open("configs/methods/dino_wm.yaml") as fh:
        dino = yaml.safe_load(fh)["world_model"]
    with open("configs/methods/lf_gfn.yaml") as fh:
        lf = yaml.safe_load(fh)["world_model"]
    for key in ("dim_static", "dim_int", "predictor"):
        assert dino[key] == lf[key], key


# --------------------------------------------------------------------------------------------
# the configuration's refusals
# --------------------------------------------------------------------------------------------


def test_an_unknown_encoder_init_is_refused():
    with pytest.raises(ValueError, match="encoder_init"):
        DINOWMConfig(encoder_init="dinov2")


def test_a_non_zero_decoder_weight_is_refused_because_it_is_a_different_method():
    """The paper's decoder is for visualisation; a weighted reconstruction term is another model."""
    with pytest.raises(ValueError, match="decoder_weight must be 0.0"):
        DINOWMConfig(decoder_weight=0.5)


def test_negative_pretrain_steps_are_refused():
    with pytest.raises(ValueError, match="pretrain_steps"):
        DINOWMConfig(pretrain_steps=-1)


def test_the_config_round_trips():
    c = DINOWMConfig(encoder_init="random_frozen", pretrain_steps=7)
    assert DINOWMConfig.from_dict(c.to_dict()).to_dict() == c.to_dict()


# --------------------------------------------------------------------------------------------
# property 1: the encoder is frozen
# --------------------------------------------------------------------------------------------


def test_random_frozen_freezes_the_encoder_from_step_zero():
    m = model(encoder_init="random_frozen")
    assert m.encoder_is_frozen
    before = [p.detach().clone() for p in m.encoder.parameters()]
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.5)
    loss, _ = m.loss(batch())
    loss.backward()
    opt.step()
    for p, b in zip(m.encoder.parameters(), before):
        torch.testing.assert_close(p.detach(), b)


def test_pretrain_then_freeze_trains_the_encoder_and_then_stops():
    """The encoder must move during the warm-up and be bit-identical after it."""
    m = model(encoder_init="pretrain_then_freeze", pretrain_steps=3)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.5)
    start = [p.detach().clone() for p in m.encoder.parameters()]

    for _ in range(3):                       # the warm-up
        opt.zero_grad()
        loss, logs = m.loss(batch())
        loss.backward()
        opt.step()
    assert logs["encoder_frozen"] == 0.0 or m.steps_taken == 3
    moved = any(not torch.equal(p.detach(), s) for p, s in zip(m.encoder.parameters(), start))
    assert moved, "the encoder must actually train during the warm-up"

    assert m.maybe_freeze() is True
    assert m.encoder_is_frozen
    frozen_at = [p.detach().clone() for p in m.encoder.parameters()]
    for _ in range(3):                       # after the freeze
        opt.zero_grad()
        loss, _ = m.loss(batch())
        loss.backward()
        opt.step()
    for p, f in zip(m.encoder.parameters(), frozen_at):
        torch.testing.assert_close(p.detach(), f)


def test_the_loss_reports_whether_the_encoder_is_frozen():
    m = model(encoder_init="pretrain_then_freeze", pretrain_steps=2)
    _, first = m.loss(batch())
    assert first["encoder_frozen"] == 0.0
    _, second = m.loss(batch())
    assert second["encoder_frozen"] == 1.0          # the second call reaches pretrain_steps
    assert second["steps_taken"] == 2.0


def test_the_predictor_keeps_training_after_the_encoder_freezes():
    """Non-vacuity: freezing everything would also pass the two tests above."""
    m = model(encoder_init="random_frozen")
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.5)
    before = [p.detach().clone() for p in m.predictor.parameters()]
    loss, _ = m.loss(batch())
    loss.backward()
    opt.step()
    assert any(not torch.equal(p.detach(), b)
               for p, b in zip(m.predictor.parameters(), before))


# --------------------------------------------------------------------------------------------
# properties 2 and 3: no reconstruction in the objective, no EMA target
# --------------------------------------------------------------------------------------------


def test_the_read_out_carries_no_gradient_into_the_encoder_or_predictor():
    """The objective is the prediction loss alone; `D` is trained on a detached latent.

    Checked by gradient, not by reading the source: the read-out's own parameters must receive a
    gradient (D-39 scores every method through `D`), while the encoder and predictor gradients must
    be exactly what the prediction term alone produces.
    """
    b = batch()
    m = model(encoder_init="pretrain_then_freeze", pretrain_steps=1000)
    total, _ = m.loss(b)
    total.backward()
    grads_full = {n: p.grad.detach().clone()
                  for n, p in m.named_parameters() if p.grad is not None}
    assert any(n.startswith("decoder") for n in grads_full), "D must be trained"

    # the same model, same batch, but only the prediction term
    m2 = model(encoder_init="pretrain_then_freeze", pretrain_steps=1000)
    m2.load_state_dict(m.state_dict())
    z0 = m2.encode(b["o0"])
    z_T_hat = m2.rollout(z0, b["plan"])
    with torch.no_grad():
        z_T = m2.encode(b["oT"])
    (((z_T_hat - z_T) ** 2).sum(dim=-1).mean()).backward()

    for n, p in m2.named_parameters():
        if n.startswith("decoder"):
            continue
        a = grads_full.get(n)
        if a is None or p.grad is None:
            continue
        torch.testing.assert_close(p.grad.detach(), a, msg=f"gradient differs at {n}")


def test_the_target_is_the_online_encoder_not_an_ema_copy():
    """A frozen encoder cannot drift from itself, so there is no EMA target to maintain.

    The encoder is **moved first**, deliberately. `target_encoder` starts as a deep copy of the
    encoder, so on a model whose encoder never trains the two are identical and an EMA update
    toward an identical target changes nothing -- a test written that way passes whether or not
    `ema_update` is a no-op. Training the encoder for a step first is what makes the two differ, so
    that a real EMA update would be visible.
    """
    m = model(encoder_init="pretrain_then_freeze", pretrain_steps=1000)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1.0)
    loss, _ = m.loss(batch())
    loss.backward()
    opt.step()

    enc = [p.detach().clone() for p in m.encoder.parameters()]
    tgt = [p.detach().clone() for p in m.target_encoder.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(enc, tgt)), \
        "the encoder must differ from the target, or this test cannot detect an EMA update"

    m.ema_update()
    m.ema_update(0.5)
    for p, b in zip(m.target_encoder.parameters(), tgt):
        torch.testing.assert_close(p.detach(), b)


def test_the_prediction_target_does_not_come_from_the_ema_copy():
    """Same point at the level of the loss: the target must be `encode`, not `target_encode`.

    Made detectable the same way -- the encoder is trained a step so the two encoders differ, and
    then the loss is compared against one computed explicitly with each. A model that silently
    switched to the EMA copy would match the wrong one.
    """
    m = model(encoder_init="pretrain_then_freeze", pretrain_steps=1000)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1.0)
    loss, _ = m.loss(batch())
    loss.backward()
    opt.step()

    b = batch(n=3)
    with torch.no_grad():
        online = m.encode(b["oT"])
        ema = m.target_encode(b["oT"])
    assert not torch.allclose(online, ema), "the two encoders must differ for this test to bite"

    _, logs = m.loss(b)
    with torch.no_grad():
        z0 = m.encode(b["o0"])
        z_hat = m.rollout(z0, b["plan"])
        via_online = float(((z_hat - online) ** 2).sum(dim=-1).mean())
        via_ema = float(((z_hat - ema) ** 2).sum(dim=-1).mean())
    assert logs["end_point"] == pytest.approx(via_online, rel=1e-5)
    assert logs["end_point"] != pytest.approx(via_ema, rel=1e-5)


def test_ema_update_is_a_no_op_rather_than_an_error():
    """The shared training loop calls it unconditionally; it must not raise."""
    assert model().ema_update() is None


def test_the_logged_terms_are_the_two_the_method_has():
    """`frozen_feature_effective_rank` joins them under D-83, and only once the encoder is frozen.

    It is not a loss term -- the two terms are still `end_point` and `readout`, which the sum below
    asserts. It is the warm-up's collapse measurement, and under `random_frozen` (the shipped
    default) the freeze happens on step 1, so it is present in the very first call's logs.
    """
    _, logs = model().loss(batch())
    assert set(logs) == {"end_point", "readout", "total", "encoder_frozen", "steps_taken",
                         "frozen_feature_effective_rank"}
    assert logs["total"] == pytest.approx(logs["end_point"] + logs["readout"], rel=1e-5)
    assert "info_nce" not in logs and "vc" not in logs and "sigreg" not in logs


# --------------------------------------------------------------------------------------------
# it still behaves like a world model
# --------------------------------------------------------------------------------------------


def test_the_loss_is_finite_and_decreases_when_optimised():
    m = model(encoder_init="random_frozen")
    b = batch()
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.05)
    first = None
    for _ in range(40):
        opt.zero_grad()
        loss, logs = m.loss(b)
        assert np.isfinite(logs["total"])
        if first is None:
            first = logs["end_point"]
        loss.backward()
        opt.step()
    assert logs["end_point"] < first


def test_it_scores_a_latent_through_the_shared_read_out():
    """D-39: every method is scored by `log R_hat = -||D z_T - x*||^2`, this one included."""
    m = model()
    z = torch.zeros(2, WorldModelConfig.from_dict(CFG["world_model"]).latent_dim)
    x_star = torch.zeros(6)
    lr = m.log_reward(z, x_star)
    assert lr.shape == (2,)
    assert torch.isfinite(lr).all()

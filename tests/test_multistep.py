"""`multistep_eta` -- the requester's third published-JEPA change: supervise several rollout steps.

    multistep_eta * (1/(T-1)) sum_{t=1}^{T-1} || z_t - sg[f_target(o_t)] ||^2

Default 0.0 and bit-identical there. Three properties carry the whole arm and each is asserted
here rather than argued in a comment:

  1. **The sum stops at T-1.** `end_point` already charges t = T, so including it would give the
     end point weight `1 + multistep_eta` and `tab:hparams`'s coefficient would stop meaning what
     it says.
  2. **One rollout, not two.** The intermediates and the end point come from the same pass, so the
     term cannot be measuring a trajectory the end-point term did not take.
  3. **It raises when the data cannot feed it.** No shipped shard carries `o_steps`; a silent
     fallback to the end-point term would write a run whose config claims multi-step supervision
     and whose objective is the published one, which `results/` cannot tell from a success.
"""
import pytest
import torch

from latentflow.models.world_model import WorldModel
from tests.test_world_model import make_batch, make_cfg


def _with_steps(cfg, batch, steps: int | None = None, seed: int = 1) -> dict:
    g = torch.Generator().manual_seed(seed)
    t = batch["plan"].shape[1] - 1 if steps is None else steps
    b = dict(batch)
    b["o_steps"] = torch.randn(batch["o0"].shape[0], t, cfg.obs_dim, generator=g)
    return b


# ------------------------------------------------------------------ rollout_states vs rollout
def test_rollout_states_last_column_is_bit_identical_to_rollout():
    """`rollout` is the last column of `rollout_states`. Bit-identical, not close: the two are
    used in the same objective and any drift would make the multi-step term supervise a
    trajectory other than the one the end-point term scored."""
    torch.manual_seed(0)
    cfg = make_cfg()
    model, batch = WorldModel(cfg), make_batch(cfg)
    z0 = model.encode(batch["o0"])
    states = model.rollout_states(z0, batch["plan"])
    assert states.shape == (batch["o0"].shape[0], batch["plan"].shape[1], cfg.latent_dim)
    assert torch.equal(model.rollout(z0, batch["plan"]), states[:, -1])


def test_rollout_states_does_not_include_z0():
    """Including it would charge the encoder for its own output at t = 0. Shown by making the
    first step a measurable move away from z0 rather than by reading the loop."""
    torch.manual_seed(0)
    cfg = make_cfg()
    model, batch = WorldModel(cfg), make_batch(cfg)
    z0 = model.encode(batch["o0"])
    states = model.rollout_states(z0, batch["plan"])
    assert not torch.allclose(states[:, 0], z0), "state 0 is z0, so a step was skipped"
    assert torch.equal(states[:, 0], model.step(z0, batch["plan"][:, 0]))


# ------------------------------------------------------------------- the term is off by default
def test_the_term_is_absent_at_the_default():
    torch.manual_seed(0)
    cfg = make_cfg()
    model, batch = WorldModel(cfg), make_batch(cfg)
    assert cfg.multistep_eta == 0.0
    _, logs = model.loss(batch)
    assert "multistep" not in logs


def test_the_objective_at_eta_zero_is_bit_identical_with_and_without_o_steps():
    """`o_steps` in the batch must change nothing while the term is off -- otherwise regenerated
    data would silently move every number measured on it."""
    torch.manual_seed(0)
    cfg = make_cfg()
    model, batch = WorldModel(cfg), make_batch(cfg)
    torch.manual_seed(7)
    a, _ = model.loss(batch)
    torch.manual_seed(7)
    b, _ = model.loss(_with_steps(cfg, batch))
    assert torch.equal(a.detach(), b.detach())


# ----------------------------------------------------------------------- the term when it is on
def test_the_term_is_reported_and_enters_the_total():
    torch.manual_seed(0)
    cfg = make_cfg(multistep_eta=0.5)
    model, batch = WorldModel(cfg), make_batch(cfg)
    b = _with_steps(cfg, batch)
    torch.manual_seed(7)
    total, logs = model.loss(b)
    assert "multistep" in logs and logs["multistep"] > 0.0
    cfg0 = make_cfg(multistep_eta=0.0)
    torch.manual_seed(0)
    ref = WorldModel(cfg0)
    ref.load_state_dict(model.state_dict())
    torch.manual_seed(7)
    base, _ = ref.loss(b)
    assert float(total.detach()) == pytest.approx(
        float(base.detach()) + 0.5 * logs["multistep"], rel=1e-5)


def test_the_term_stops_at_T_minus_1_and_does_not_recharge_the_end_point():
    """The arithmetic above pins the WEIGHT; this pins the POPULATION, and it is written so that
    it can fail. The value reported is recomputed here two ways -- over t = 1..T-1, and over
    t = 1..T -- and the test asserts it equals the first, **after** asserting the two differ, so a
    fixture that cannot separate them would fail the fixture's own check first rather than
    passing vacuously."""
    torch.manual_seed(0)
    cfg = make_cfg(multistep_eta=1.0)
    model, batch = WorldModel(cfg), make_batch(cfg)
    b = _with_steps(cfg, batch)
    n, steps = b["o_steps"].shape[0], b["o_steps"].shape[1]
    assert steps == batch["plan"].shape[1] - 1

    z0 = model.encode(batch["o0"])
    states = model.rollout_states(z0, batch["plan"]).detach()
    y_mid = model.target_encode(b["o_steps"].reshape(n * steps, -1)).reshape(n, steps, -1)
    y_T = model.target_encode(batch["oT"])

    over_T_minus_1 = float(((states[:, :-1] - y_mid) ** 2).sum(dim=-1).mean())
    # The counterfactual: the same term with the end point appended, which is what "supervise
    # every rollout step" would mean read loosely.
    with_end_point = float(
        torch.cat([((states[:, :-1] - y_mid) ** 2).sum(dim=-1),
                   ((states[:, -1] - y_T) ** 2).sum(dim=-1, keepdim=True)], dim=1).mean())
    assert abs(over_T_minus_1 - with_end_point) > 1e-3, \
        "the fixture cannot separate the two populations, so nothing below could fail"

    _, logs = model.loss(b)
    assert logs["multistep"] == pytest.approx(over_T_minus_1, rel=1e-6)
    assert logs["multistep"] != pytest.approx(with_end_point, rel=1e-6)


def test_the_target_encoder_is_used_for_the_intermediate_targets(monkeypatch):
    """`sg[f_target(o_t)]`, not `f(o_t)`: the term must be the end-point term's own quantity
    evaluated earlier in the trajectory. Recorded at the callee, so a caller that encodes with
    the online encoder and discards is caught."""
    torch.manual_seed(0)
    cfg = make_cfg(multistep_eta=1.0)
    model, batch = WorldModel(cfg), make_batch(cfg)
    seen = []
    real = type(model).target_encode
    monkeypatch.setattr(type(model), "target_encode",
                        lambda self, o: seen.append(tuple(o.shape)) or real(self, o))
    b = _with_steps(cfg, batch)
    model.loss(b)
    n, steps = b["o_steps"].shape[0], b["o_steps"].shape[1]
    assert (n * steps, cfg.obs_dim) in seen, f"intermediates were not target-encoded: {seen}"


def test_the_intermediate_targets_carry_no_gradient():
    """`target_encode` is `@torch.no_grad` by construction, so the term trains the predictor and
    never the target. Asserted on graph membership, not on a gradient's value."""
    torch.manual_seed(0)
    cfg = make_cfg(multistep_eta=1.0)
    model, batch = WorldModel(cfg), make_batch(cfg)
    b = _with_steps(cfg, batch)
    n, steps = b["o_steps"].shape[0], b["o_steps"].shape[1]
    y = model.target_encode(b["o_steps"].reshape(n * steps, -1))
    assert y.requires_grad is False and y.grad_fn is None


def test_the_term_reaches_the_predictor_and_the_encoder():
    torch.manual_seed(0)
    cfg = make_cfg(multistep_eta=1.0, info_lambda=0.0, vc_gamma=0.0, decoder_weight_eta=0.0)
    model, batch = WorldModel(cfg), make_batch(cfg)
    total, _ = model.loss(_with_steps(cfg, batch))
    total.backward()
    reached = {n for n, p in model.named_parameters() if p.grad is not None}
    assert any(n.startswith("predictor") for n in reached)
    assert any(n.startswith("encoder.") for n in reached)
    assert not any(n.startswith("target_encoder") for n in reached)


# ------------------------------------------------------------- it refuses data it cannot read
def test_a_missing_o_steps_raises_rather_than_falling_back():
    """Matched on the GUARD'S OWN WORDS, not on the key's name.

    A bare `batch["o_steps"]` raises `KeyError('o_steps')` all by itself, so
    `pytest.raises(KeyError, match="o_steps")` passes whether the explicit guard is there or not
    -- verified by deleting the guard, which left 13 passed. What the arm actually needs is that
    the failure be *explanatory*, because the thing being prevented is a quiet fallback; so the
    assertion is on a phrase only the guard contains.
    """
    torch.manual_seed(0)
    cfg = make_cfg(multistep_eta=1.0)
    model, batch = WorldModel(cfg), make_batch(cfg)
    with pytest.raises(KeyError, match="end-point-only"):
        model.loss(batch)


@pytest.mark.parametrize("steps", [1, 5])
def test_a_wrong_number_of_steps_raises_rather_than_broadcasting(steps):
    """A (B, 1, obs) array would broadcast against (B, T-1, d) and silently supervise every step
    with the same target."""
    torch.manual_seed(0)
    cfg = make_cfg(multistep_eta=1.0)
    model, batch = WorldModel(cfg), make_batch(cfg)
    if steps == batch["plan"].shape[1] - 1:
        pytest.skip("that is the correct count for this fixture")
    with pytest.raises(ValueError, match="o_steps"):
        model.loss(_with_steps(cfg, batch, steps=steps))


def test_no_shipped_shard_promises_o_steps():
    """The honest half of the contract: the key is in neither corpus's EXPECTED_KEYS, so this arm
    is blocked on regeneration and nothing in the repository claims otherwise."""
    from latentflow.data import grn, maze
    assert "o_steps" not in grn.EXPECTED_KEYS
    assert "o_steps" not in maze.EXPECTED_KEYS

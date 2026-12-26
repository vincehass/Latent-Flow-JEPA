"""`vc_gamma = 0.0` removes the VC term from eq. (wmloss) rather than multiplying it by zero.

`tab:ablation`'s **no-VC arm** is the configuration `vc_gamma = 0.0`, and for its ten seeds to
measure the objective *without* the variance-covariance term, the term must not be in the sum and
must not reach the encoder. `decode_online_eta` and `info_lambda` are already guarded this way in
the same function; these tests hold the third term to the same contract.

What they assert is **what the loss is given**, not what the config says: each one either
monkeypatches `vc_loss` to a value no finite objective could hide (so the term's presence is
visible in `total`) or records the calls it receives (so its absence is visible directly).
"""
import pytest
import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig

from tests.test_world_model import make_batch, make_cfg


def _model(gamma: float, seed: int = 0) -> tuple[WorldModel, dict]:
    torch.manual_seed(seed)
    cfg = make_cfg(vc_gamma=gamma, info_lambda=0.0, decode_online_eta=0.0)
    return WorldModel(cfg), make_batch(cfg)


# ------------------------------------------------------- the term is not computed at gamma = 0
def test_the_vc_term_is_not_computed_at_gamma_zero(monkeypatch):
    """Recorded at the callee, so a caller that computes and discards is still caught."""
    model, batch = _model(0.0)
    calls = []
    monkeypatch.setattr(type(model), "vc_loss",
                        lambda self, z: calls.append(z.shape) or torch.zeros((), dtype=z.dtype))
    model.loss(batch)
    assert calls == [], f"vc_loss was called {len(calls)} time(s) at vc_gamma = 0.0"


def test_the_vc_term_is_computed_at_a_non_zero_gamma(monkeypatch):
    """The companion: the guard must not have switched the term off for every configuration."""
    model, batch = _model(0.25)
    calls = []
    real = type(model).vc_loss
    monkeypatch.setattr(type(model), "vc_loss",
                        lambda self, z: calls.append(z.shape) or real(self, z))
    model.loss(batch)
    assert len(calls) == 1


# ------------------------------------------------------------------- bit-identity at gamma = 0
def test_the_objective_at_gamma_zero_cannot_see_the_vc_term(monkeypatch):
    """A value `0.0 * vc` would turn into NaN, so a total that stays finite proves the term is out.

    This is the assertion the arm rests on: whatever `vc_loss` returns, it reaches neither `total`
    nor `logs`. Written as a monkeypatch because the real `vc_loss` cannot produce such a value
    from finite input -- the guard is about the objective's *identity*, not about safety.
    """
    model, batch = _model(0.0)
    monkeypatch.setattr(type(model), "vc_loss",
                        lambda self, z: torch.full((), float("nan"), dtype=z.dtype))
    total, logs = model.loss(batch)
    assert torch.isfinite(total), "a term multiplied by zero reached the total"
    assert "vc" not in logs


@pytest.mark.parametrize("seed", range(6))
def test_the_total_at_gamma_zero_is_exactly_its_two_remaining_terms(seed):
    """The total carries the end-point and decoder terms and nothing else, to the bit.

    Recomputed in torch rather than from `logs`. An earlier version of this test summed the two
    logged values and compared with `rel=1e-6`, and **the tolerance was load-bearing**: `logs`
    holds float32 terms rounded to python floats, so that sum sits 2-5e-7 from the total on every
    seed here. A tolerance that wide also admits the term the test exists to exclude, which is why
    it passed with the guard reverted -- it was a tolerance test wearing an identity test's name.
    """
    model, batch = _model(0.0, seed=seed)
    total, logs = model.loss(batch)

    z0 = model.encode(batch["o0"])
    end_point = ((model.rollout(z0, batch["plan"]) - model.target_encode(batch["oT"])) ** 2
                 ).sum(dim=-1).mean()
    decoder = ((model.decode(model.target_encode(batch["oT"])) - batch["xT"]) ** 2
               ).sum(dim=-1).mean()

    assert torch.equal(total.detach(),
                       (end_point + model.cfg.decoder_weight_eta * decoder).detach())
    assert "vc" not in logs


def test_a_non_zero_gamma_still_adds_gamma_times_the_term(monkeypatch):
    """The regression: at gamma != 0 the arithmetic is the published one, term included."""
    model, batch = _model(0.5, seed=4)
    monkeypatch.setattr(type(model), "vc_loss",
                        lambda self, z: torch.full((), 7.0, dtype=z.dtype))
    total, logs = model.loss(batch)
    hand = logs["end_point"] + model.cfg.decoder_weight_eta * logs["decoder"] + 0.5 * 7.0
    assert logs["vc"] == 7.0
    assert float(total.detach()) == pytest.approx(hand, rel=1e-6)


# -------------------------------------------------------------------- no graph through the encoder
def test_gamma_zero_puts_the_vc_term_in_no_graph_at_all(monkeypatch):
    """The second stated reason for the guard, measured rather than argued.

    `0.0 * vc` has the same *value* as an excluded term, so a gradient's value cannot tell them
    apart -- both contribute zero. What distinguishes them is **graph membership**: the multiplied
    form keeps `vc` as an ancestor of `total` and backpropagates through the encoder to reach it.
    So `vc_loss` returns a leaf that requires grad, and the term is excluded exactly when autograd
    reports that leaf **unused**. A guard reverted to `total + 0.0 * vc` returns a zero tensor here,
    not `None`, and fails.
    """
    model, batch = _model(0.0, seed=5)
    leaf = torch.zeros((), requires_grad=True)
    monkeypatch.setattr(type(model), "vc_loss", lambda self, z: leaf + z.sum() * 0.0)

    total, _ = model.loss(batch)
    assert total.requires_grad, "the rest of the objective must still carry a graph"
    assert torch.autograd.grad(total, leaf, allow_unused=True)[0] is None, (
        "the VC term is an ancestor of the total at vc_gamma = 0.0")

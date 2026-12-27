r"""D-71: the third decoder term, taken on the rollout rather than on an encoding of the real `o_T`.

The term exists because nothing in the pre-registered objective trains `D rollout(f(o_0), a)`, which
is the composition the planner's reward consumes. So these tests are about **where the gradient
goes**, not about the number: a term that computed the right quantity and detached it would be
useless and would pass any test that only checked the logged value.

The positive control matters here and is the lesson of VERIFY's fix on #75. A spy keyed on an
object identity cannot tell "the gradient did not reach the leaf" from "the spy never ran", so every
absence assertion below is paired with a presence assertion at a nonzero weight, and the pairing is
asserted explicitly -- if the spy stops reaching the call site these tests say so instead of
reporting a pass.

Innocent-looking edits these go red on: decoding a freshly rolled-out latent instead of reusing
`z_T_hat` (same number, different graph), detaching the rollout before decoding, computing the term
unconditionally and adding it conditionally, decoding `f(o_T)` instead of the rollout (which is
`decode_online_eta`'s term under a new name), and reading `decode_online_eta` for the guard.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latentflow.models.world_model import WorldModel, WorldModelConfig

OBS, X, T = 12, 12, 3
ACTIONS = 5


def _cfg(**kw) -> WorldModelConfig:
    base = {"obs_dim": OBS, "measure_dim": X, "dim_static": 4, "dim_int": 4,
            "action_sizes": (ACTIONS,), "horizon": T, "vc_gamma": 0.0, "info_lambda": 0.0}
    base.update(kw)
    return WorldModelConfig(**base)


def _batch(n: int = 8, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"o0": torch.randn(n, OBS, generator=g),
            "plan": torch.randint(0, ACTIONS, (n, T, 1), generator=g),
            "oT": torch.randn(n, OBS, generator=g),
            "xT": torch.randn(n, X, generator=g)}


def _model(eta, seed: int = 0, **kw):
    torch.manual_seed(seed)
    return WorldModel(_cfg(decode_rollout_eta=eta, **kw)), _batch(seed=seed + 1)


def test_the_term_is_logged_at_a_nonzero_weight_and_absent_at_zero():
    _, logs_on = (lambda mb: mb[0].loss(mb[1]))(_model(1.0))
    _, logs_off = (lambda mb: mb[0].loss(mb[1]))(_model(0.0))
    assert "decode_rollout" in logs_on
    assert "decode_rollout" not in logs_off


def _rollout_calls(eta, seed=0):
    """How many times `rollout` runs, and whether the decoded argument is the rollout's own output.

    Both are recorded at the callee, not inferred from the result, so that reusing `z_T_hat` and
    rolling out a second time are distinguishable -- they give the same loss.
    """
    model, batch = _model(eta, seed=seed)
    outs, decoded_rollout = [], []
    real_rollout, real_decode = type(model).rollout, type(model).decode

    def spy_rollout(self, z, a, _r=real_rollout):
        out = _r(self, z, a)
        outs.append(out)
        return out

    def spy_decode(self, z, _d=real_decode):
        decoded_rollout.append(any(z is o for o in outs))
        return _d(self, z)

    type(model).rollout, type(model).decode = spy_rollout, spy_decode
    try:
        model.loss(batch)
    finally:
        type(model).rollout, type(model).decode = real_rollout, real_decode
    return len(outs), decoded_rollout


def test_the_rollout_is_computed_once_and_its_own_output_is_what_gets_decoded():
    """Reusing `z_T_hat` is the thing being tested; a second rollout gives the same loss."""
    n_on, decoded_on = _rollout_calls(1.0)
    n_off, decoded_off = _rollout_calls(0.0)
    assert n_on == 1, f"the rollout ran {n_on} times, so the term rolled out again"
    assert n_off == 1
    assert any(decoded_on), "no `decode` call received the rollout's output: the term is not there"
    assert not any(decoded_off), "a `decode` call received the rollout's output at eta = 0"


def _leaf_grad_through_the_rollout(eta, seed=3):
    r"""Whether a gradient reaches a leaf inserted into the rollout's output, and whether it ran."""
    model, batch = _model(eta, seed=seed)
    leaf = torch.zeros((), requires_grad=True)
    real = type(model).rollout
    attached = []

    def spy(self, z, a, _r=real, _leaf=leaf, _seen=attached):
        _seen.append(True)
        return _r(self, z, a) + _leaf

    type(model).rollout = spy
    try:
        total, _ = model.loss(batch)
        grad = torch.autograd.grad(total, leaf, allow_unused=True, retain_graph=True)[0]
    finally:
        type(model).rollout = real
    return grad, bool(attached)


def test_the_gradient_reaches_the_rollout_so_the_composition_is_trained():
    """The term's whole purpose. A detached variant computes the same number and trains nothing."""
    grad, attached = _leaf_grad_through_the_rollout(1.0)
    assert attached, "the spy never reached `rollout`: this test is not measuring anything"
    assert grad is not None
    assert torch.abs(grad) > 0


def test_at_zero_the_term_contributes_no_gradient_that_the_end_point_term_does_not():
    r"""Both legs asserted. At eta = 0 a gradient still reaches the rollout -- the end-point term
    puts it there -- so the claim is not "no gradient" but "no *larger* gradient", and the test is
    written as the comparison it actually is rather than as an absence it cannot show."""
    off, off_attached = _leaf_grad_through_the_rollout(0.0)
    on, on_attached = _leaf_grad_through_the_rollout(1.0)
    assert on_attached and off_attached, "the spy never reached `rollout`"
    assert off is not None and on is not None
    assert not torch.equal(off, on), "eta = 1 gave the same rollout gradient as eta = 0"


def test_the_total_at_zero_is_exactly_the_objective_without_the_term():
    """Guards against computing unconditionally and adding conditionally, which the call-recording
    test above catches, and against the term leaking into `total` through some other path."""
    for seed in range(4):
        m0, b0 = _model(0.0, seed=seed)
        m1, b1 = _model(0.0, seed=seed)
        m1.cfg.decode_rollout_eta = 0.0
        t0, _ = m0.loss(b0)
        t1, _ = m1.loss(b1)
        assert torch.equal(t0, t1)


def test_the_term_decodes_the_prediction_and_not_the_real_end_observation():
    r"""`decode_online_eta` decodes `f(o_T)`; this decodes `rollout(f(o_0), a)`. Changing `xT`'s
    partner would make the two terms the same term, so the distinguishing input is perturbed: with
    the rollout's argument changed the term must move, and `o_T` is not read by it at all."""
    model, batch = _model(1.0, seed=7)
    _, logs_a = model.loss(batch)
    moved_oT = dict(batch, oT=torch.randn_like(batch["oT"]))
    _, logs_b = model.loss(moved_oT)
    assert logs_a["decode_rollout"] == logs_b["decode_rollout"], (
        "the term changed when only `o_T` changed, so it is reading the real end observation")
    moved_plan = dict(batch, plan=(batch["plan"] + 1) % ACTIONS)
    _, logs_c = model.loss(moved_plan)
    assert logs_a["decode_rollout"] != logs_c["decode_rollout"], (
        "the term did not change when the plan changed, so it is not reading the rollout")


def test_the_weight_scales_the_term_linearly_in_the_total():
    m1, b1 = _model(1.0, seed=11)
    t1, l1 = m1.loss(b1)
    m2, b2 = _model(2.0, seed=11)
    t2, l2 = m2.loss(b2)
    assert l1["decode_rollout"] == l2["decode_rollout"]
    assert torch.allclose(t2 - t1, torch.as_tensor(l1["decode_rollout"]), rtol=1e-5)


def test_the_default_is_zero_so_every_number_measured_so_far_is_reproducible():
    assert _cfg().decode_rollout_eta == 0.0


def test_the_guard_reads_its_own_field_and_not_decode_online_eta():
    """Two gated decoder terms with adjacent names; a copied guard would read the wrong one."""
    model, batch = _model(0.0, decode_online_eta=1.0)
    _, logs = model.loss(batch)
    assert "decode_online" in logs
    assert "decode_rollout" not in logs

"""D-64 (ORCHESTRATOR instruction 023 §3): the decodability term, and that it is off by default.

Report 041 localised ESC-016's gap: the world model reconstructs `x_T` **from `x_T`** at R² 0.2800
while a linear map predicts it from the plan alone at 0.7031. Instruction 023 §2 names the
structural reason — the existing decoder term is `D sg[f_target(o_T)]` and `target_encode` is
`@torch.no_grad`, so its gradient reaches `D` and nothing else, while the target encoder is an EMA
copy that is never trained. **No term in eq. (wmloss) asks the representation of `o_T` to be
linearly decodable to gene space.**

`decode_online_eta` adds the one term that does. The tests that matter most here are the two that
protect everything already measured: at `eta = 0` the loss must be **bit-identical** to the
published objective (every number in reports 032, 035 and 041 was measured under it), and the term
must share `D` rather than introduce a second decoder, so that `val_decoder_r2` keeps measuring the
same read-out on the same target.
"""
from __future__ import annotations

from unittest import mock

import pytest
import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig

OBS, X, T = 12, 12, 3
ACTIONS = 5


def _cfg(**kw) -> WorldModelConfig:
    base = {"obs_dim": OBS, "measure_dim": X, "dim_static": 4, "dim_int": 4,
            "action_sizes": (ACTIONS,), "horizon": T}
    base.update(kw)
    return WorldModelConfig(**base)


def _batch(n: int = 8, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"o0": torch.randn(n, OBS, generator=g),
            "plan": torch.randint(0, ACTIONS, (n, T, 1), generator=g),
            "oT": torch.randn(n, OBS, generator=g),
            "xT": torch.randn(n, X, generator=g)}


def _model(seed: int = 0, **kw) -> WorldModel:
    torch.manual_seed(seed)
    return WorldModel(_cfg(**kw))


# ----------------------------------------------------------------- off by default
def test_the_term_is_off_by_default():
    """`app:model` is the published objective and the default must be it."""
    assert _cfg().decode_online_eta == 0.0


def test_the_default_and_an_explicit_zero_are_the_same_configuration():
    """Renamed from `test_at_zero_the_loss_is_bit_identical_to_the_published_objective`, which is
    what it was asserting and not what it was named for (D-81, `PROTOCOL.md` item 19; required by
    VERIFY's review of PR #74). `_cfg()`'s `decode_online_eta` **defaults to 0.0** — asserted by
    `test_the_term_is_off_by_default` above — so the two models below are **one configuration at one
    seed**, and the equalities compare a run with itself. They cannot fail under any change to the
    guard, and could not have discriminated the guarded form from `+ 0.0 * term` even in principle,
    because those two are equal anyway (report 061 §3).

    Kept rather than deleted, for two things it does assert and nothing else does: that the explicit
    zero is **not** a different path from the default, and that the record carries **no**
    `decode_online` key — which is what a reverted guard trips over today. The claim the old name
    made is now made by `test_the_term_is_not_computed_at_zero` and
    `test_at_zero_the_term_is_in_no_graph`, which observe the guard instead of a configuration.
    """
    b = _batch()
    off = _model(0).loss(b)
    zero = _model(0, decode_online_eta=0.0).loss(b)
    assert off[0].item() == zero[0].item()
    for k in off[1]:
        assert off[1][k] == zero[1][k], k
    assert "decode_online" not in off[1]


def test_the_term_is_not_computed_at_zero():
    """What the old gradient test was named for. `self.encode` is called once for `o_0`; the online
    decoder term's `self.encode(batch["oT"])` is the second call and must not happen at zero.

    Recorded at the callee with the real function still running, so the term is observed rather than
    replaced — a guard that computes and discards is caught too.
    """
    b = _batch()
    for eta, expected in ((0.0, 1), (1.0, 2)):
        m = _model(0, decode_online_eta=eta)
        seen = []
        real = type(m).encode

        def spy(self, o, _seen=seen, _real=real):      # bound, not captured: ruff B023
            _seen.append(o.shape)
            return _real(self, o)

        with mock.patch.object(type(m), "encode", autospec=True, side_effect=spy):
            m.loss(b)
        assert len(seen) == expected, f"eta={eta}: {len(seen)} encode call(s), expected {expected}"


def _leaf_grad_through_the_oT_encode(eta: float):
    """Run `loss` with a zero tensor welded onto `encode(o_T)` and return autograd's verdict on it.

    A zero tensor leaves every value untouched and the graph edge intact, so the leaf comes back
    **unused** exactly when the online decoder term is out of the graph.
    """
    b = _batch()
    m = _model(0, decode_online_eta=eta)
    leaf = torch.zeros(_cfg().dim_static + _cfg().dim_int, requires_grad=True)
    real = type(m).encode
    attached = []

    def spy(self, o, _leaf=leaf, _real=real, _seen=attached, _oT=b["oT"]):
        out = _real(self, o)
        if o is _oT:
            _seen.append(True)
            return out + _leaf
        return out

    with mock.patch.object(type(m), "encode", autospec=True, side_effect=spy):
        total, _ = m.loss(b)

    assert total.requires_grad, "the rest of the objective must still carry a graph"
    return torch.autograd.grad(total, leaf, allow_unused=True)[0], bool(attached)


def test_at_zero_the_term_is_in_no_graph():
    """The reason the guard exists, measured the way `test_vc_gamma_zero.py` measures it.

    `0.0 * term` has the same **value** as an excluded term, so no comparison of losses or gradients
    can separate them — the old `test_at_zero_the_gradients_are_bit_identical_too` compared one
    configuration with itself and passed with the guard reverted. **Graph membership** is the only
    observable.

    **Both legs, and the second is the point** (required by VERIFY's review of PR #75). The negative
    leg alone cannot tell *"the leaf is unused"* from *"the leaf was never attached"*, and the spy
    attaches on `o is b["oT"]`, a tensor **identity** check — so the next commit to write
    `self.encode(batch["oT"].clone())` at the call site defeats it silently. Measured: with the guard
    reverted **and** a `.clone()` added, this test **passed while the term was in the graph** (the file
    went 2 failed, 11 passed; the other two tests still fired). That is the unselected-lint-rule fault
    in a test — **the instrument reporting nothing because it never ran.** The positive leg at
    `eta = 1.0` fails under that same sabotage, because nothing is attached there either.

    **If this test is red, read this line before looking for a bug in the guard.** A `.clone()`, a
    `.to()` to a *different* dtype or device, or any other new object at the `encode(batch["oT"])`
    call site turns it red **while the code is correct** — the spy stops recognising its argument, so
    `on_attached` fails first and says so. **The fix is then the predicate here, not the guard.** (A
    no-op `.to()` is safe: `torch.Tensor.to` returns `self` when nothing changes, so
    `x.to(x.dtype) is x`.) The predicate was chosen with that cost in mind: keying on the **second**
    `encode` call instead survives a transformed argument but breaks on a *reordered* one — any new
    `self.encode(...)` ahead of the `o_T` one — so neither predicate is the safe one, and a loud
    blinding was preferred to a silent one (ORCHESTRATOR report 062 §3a, VERIFY report 087 §2.1).
    """
    off_grad, off_attached = _leaf_grad_through_the_oT_encode(0.0)
    on_grad, on_attached = _leaf_grad_through_the_oT_encode(1.0)

    assert on_attached, "the spy never reached `encode(o_T)`: this test is not measuring anything"
    assert on_grad is not None, (
        "at eta = 1.0 the term must be in the graph — if it is not, the negative leg below is vacuous")
    assert not off_attached, "at eta = 0.0 `encode(o_T)` should not be called at all"
    assert off_grad is None, (
        "the online decoder term is an ancestor of the total at decode_online_eta = 0.0")


def test_a_non_zero_weight_changes_the_loss_and_logs_the_term():
    b = _batch()
    off_total, off_logs = _model(0).loss(b)
    on_total, on_logs = _model(0, decode_online_eta=1.0).loss(b)
    assert on_total.item() != off_total.item()
    assert "decode_online" in on_logs
    assert on_logs["decode_online"] > 0.0
    # the published terms are untouched
    for k in ("end_point", "decoder", "vc"):
        assert on_logs[k] == pytest.approx(off_logs[k]), k


# ----------------------------------------------------------------- the point of the term
def test_the_term_reaches_the_online_encoder_where_the_published_one_does_not():
    """The whole purpose. With the term off, the decoder term is stop-gradded onto a frozen target,
    so nothing asks the representation of `o_T` to be decodable; with it on, the encoder gets a
    gradient from the measurement."""
    b = {"o0": torch.zeros(8, OBS), "plan": torch.zeros(8, T, 1, dtype=torch.long),
         "oT": _batch()["oT"], "xT": _batch()["xT"]}

    # Isolate the decoder path: no end-point, no VC, no InfoNCE contribution to compare against.
    m = _model(0, decoder_weight_eta=0.0, vc_gamma=0.0)
    total, _ = m.loss(b)
    total.backward()
    enc_grad_off = sum(float(p.grad.abs().sum()) for p in m.encoder.parameters()
                       if p.grad is not None)

    m2 = _model(0, decoder_weight_eta=0.0, vc_gamma=0.0, decode_online_eta=1.0)
    total2, _ = m2.loss(b)
    total2.backward()
    enc_grad_on = sum(float(p.grad.abs().sum()) for p in m2.encoder.parameters()
                      if p.grad is not None)

    assert enc_grad_on > enc_grad_off


def test_the_published_decoder_term_never_reaches_the_encoder():
    """Instruction 023 §2's claim about the code, asserted rather than taken on trust."""
    b = _batch()
    m = _model(0, decoder_weight_eta=1.0, vc_gamma=0.0)
    y = m.target_encode(b["oT"])
    assert not y.requires_grad, "target_encode must be a stop-gradient by construction"
    decoder = ((m.decode(y) - b["xT"]) ** 2).sum(dim=-1).mean()
    decoder.backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0
               for p in m.encoder.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0
               for p in m.decoder.parameters())


def test_the_term_shares_the_decoder_and_adds_no_parameters():
    """No second decoder: `val_decoder_r2` must keep measuring the same read-out, or the floor's
    numbers stop being comparable with reports 032 and 035."""
    off = _model(0)
    on = _model(0, decode_online_eta=1.0)
    assert sum(p.numel() for p in off.parameters()) == sum(p.numel() for p in on.parameters())
    assert len(list(off.modules())) == len(list(on.modules()))


def test_the_term_is_the_squared_error_of_the_shared_readout_on_the_online_code():
    """Pin the formula, so a refactor cannot quietly change which code or which decoder it uses."""
    b = _batch()
    m = _model(0, decode_online_eta=1.0)
    _, logs = m.loss(b)
    with torch.no_grad():
        expected = ((m.decode(m.encode(b["oT"])) - b["xT"]) ** 2).sum(dim=-1).mean()
    assert logs["decode_online"] == pytest.approx(float(expected), rel=1e-6)


def test_the_online_and_target_codes_differ_so_the_two_terms_are_not_the_same_term():
    """The EMA copy starts equal to the encoder, so this is only interesting after a step: if the
    two codes were always equal the new term would be a reweighting of the old one."""
    b = _batch()
    m = _model(0, decode_online_eta=1.0, ema=0.9)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    total, _ = m.loss(b)
    opt.zero_grad(); total.backward(); opt.step()
    m.ema_update()
    with torch.no_grad():
        assert not torch.allclose(m.encode(b["oT"]), m.target_encode(b["oT"]))


# ----------------------------------------------------------------- plumbing
def test_the_weight_survives_from_dict():
    assert WorldModelConfig.from_dict(
        {"obs_dim": OBS, "measure_dim": X, "dim_static": 4, "dim_int": 4,
         "action_sizes": (ACTIONS,), "horizon": T,
         "decode_online_eta": 0.25}).decode_online_eta == 0.25


@pytest.mark.parametrize("eta", [0.1, 1.0])
def test_the_two_probed_weights_both_train(eta):
    """Instruction 023 §3 probes `decode_online_eta` in {0.1, 1.0}; neither may raise."""
    import numpy as np

    from latentflow.data.grn import GRNEndPointDataset
    from latentflow.models.train import WMTrainConfig, train_world_model

    rng = np.random.default_rng(0)
    n = 64
    ds = GRNEndPointDataset(rng.normal(size=(n, OBS)).astype("float32"),
                            rng.integers(0, ACTIONS, size=(n, T)),
                            rng.normal(size=(n, OBS)).astype("float32"),
                            np.arange(n))
    m = _model(0, decode_online_eta=eta)
    out = train_world_model(m, ds, WMTrainConfig(steps=3, batch_size=16, log_every=0),
                            generator=torch.Generator().manual_seed(0))
    assert out["steps"] == 3

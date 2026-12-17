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


def test_at_zero_the_loss_is_bit_identical_to_the_published_objective():
    """Instruction 023 §3: "at `decode_online_eta = 0` tests must assert the loss is byte-identical
    to today's". Not approximately: every number in reports 032, 035 and 041 was measured under the
    published objective, and a drift here would silently restate all of them."""
    b = _batch()
    off = _model(0).loss(b)
    zero = _model(0, decode_online_eta=0.0).loss(b)
    assert off[0].item() == zero[0].item()
    for k in off[1]:
        assert off[1][k] == zero[1][k], k
    assert "decode_online" not in off[1]


def test_at_zero_the_gradients_are_bit_identical_too():
    """The loss agreeing is not enough: `0.0 * term` would still build the graph and backpropagate
    through the encoder, so the guard is on the weight and this is what proves it."""
    b = _batch()
    grads = []
    for eta in (None, 0.0):
        m = _model(0) if eta is None else _model(0, decode_online_eta=eta)
        total, _ = m.loss(b)
        total.backward()
        grads.append([p.grad.clone() for p in m.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1])
    for a, c in zip(grads[0], grads[1]):
        assert torch.equal(a, c)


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

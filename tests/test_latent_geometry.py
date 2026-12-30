"""The shared-component diagnostics, and the two properties the floor depends on.

Added 2026-12-30 with `latentflow/eval/metrics.py`'s `latent_geometry`, after reading SADL
(arXiv:2611.21596v2) against our own code and records. The audit's two load-bearing measurements
are asserted here rather than left in a report:

* our Demand Regularizer is blind to a component shared by every sample, exactly as the paper says
  a batch-normalised projector is -- for us because `vc_loss` centers its input on its first line,
  not because of any projector, of which we have none;
* `effective_rank` is UNCENTERED, so D-53(b)'s floor screens partly on the latent's offset.

Both are stated as inequalities a future change would break, not as recorded values.
"""
from __future__ import annotations

import inspect
from itertools import pairwise

import numpy as np
import pytest
import torch

from latentflow.eval import metrics
from latentflow.eval.metrics import (
    centered_effective_rank,
    effective_rank,
    excitation,
    latent_geometry,
    mean_sample_cosine,
)
from latentflow.models.world_model import WorldModel, WorldModelConfig
from latentflow.utils.tuning import LATENT_FLOOR_KEYS


def _batch(n=400, d=64, scale=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)) * scale


def test_vc_loss_is_blind_to_a_component_shared_by_every_sample():
    """The paper's Equation 1, with the identity in place of the projector Jacobian.

    `WorldModel.vc_loss` opens with `z = z - z.mean(dim=0, keepdim=True)`, so adding the same
    vector to every row cannot change its value and cannot produce a gradient along that
    direction. Asserted on the value AND on the gradient: the value alone would also hold for a
    term that happened to be flat there, and it is the gradient that decides whether anything in
    the objective pushes back on a growing shared component.
    """
    model = WorldModel(WorldModelConfig(obs_dim=16, measure_dim=16, action_sizes=(5,), horizon=2))
    base = torch.tensor(_batch(d=model.cfg.latent_dim), dtype=torch.float32)
    values, shared_grads = [], []
    for offset in (0.0, 1.0, 10.0, 100.0):
        z = (base + offset).clone().requires_grad_(True)
        v = model.vc_loss(z)
        (g,) = torch.autograd.grad(v, z)
        values.append(float(v.detach()))
        # The shared direction is 1 1^T / N: its inner product with the gradient is the mean.
        shared_grads.append(abs(float(g.mean())))
    assert max(values) - min(values) == pytest.approx(0.0, abs=1e-6), values
    assert max(shared_grads) < 1e-9, shared_grads


def test_effective_rank_cannot_see_the_latent_scale_at_all():
    """Corrects the first reading of the SIGReg-WM records (another thread's F-27, 30 Dec).

    The singular values are normalised by their sum, so the statistic is scale-invariant by
    construction: one fixed sample at three scales returns the same number. A latent at a
    per-dimension std of 3.3e-5 reading a rank of 111 is therefore NOT the metric reading noise at
    a small scale -- the scale is invisible to it, and 111 says only that what variation there is
    is spread out. The scale has to be read from `per_dim_std_*` or from `mean_energy`, which is
    why no rank cell means anything without one of them beside it.
    """
    x = _batch(n=600, d=128, scale=1.0, seed=11)
    ranks = [effective_rank(x * s) for s in (1e-9, 1.0, 1e9)]
    assert max(ranks) - min(ranks) < 1e-6, ranks
    assert ranks[0] > 100.0


def test_effective_rank_is_uncentered_and_the_centered_one_is_not():
    """Hold the sample variation fixed and isotropic; vary only the shared offset.

    The uncentered score -- the one D-53(b)'s floor is applied to and every committed cell reports
    -- falls below the 0.1*d floor while the centered score does not move at all. This is the
    audit's §4 as an assertion: a floor crossed here is crossed by a representation still using
    every direction it has.
    """
    base = _batch(n=600, d=128, scale=0.3, seed=1)
    floor = 0.1 * 128
    uncentered = [effective_rank(base + c) for c in (0.0, 1.0, 10.0, 30.0)]
    centered = [centered_effective_rank(base + c) for c in (0.0, 1.0, 10.0, 30.0)]
    assert uncentered[0] > 100.0, uncentered
    assert uncentered[-1] < floor < uncentered[0], uncentered
    assert all(u1 < u0 for u0, u1 in pairwise(uncentered)), uncentered
    assert max(centered) - min(centered) < 1e-6, centered
    assert centered[0] > 100.0, centered


def test_excitation_is_one_on_an_isotropic_batch_and_zero_on_a_constant_one():
    assert excitation(_batch(n=2000, d=16, scale=1.0, seed=2)) == pytest.approx(1.0, abs=0.05)
    constant = np.tile(np.linspace(-1.0, 1.0, 16), (200, 1))
    assert excitation(constant) == pytest.approx(0.0, abs=1e-9)
    # The property that distinguishes it from an uncentered coding rate, which the paper's
    # ablation says is the closest relative of this score and reports over-regularising: a
    # log-determinant of the uncentered second moment is POSITIVE on that same constant batch.
    second_moment = (constant.T @ constant) / constant.shape[0]
    assert float(np.linalg.slogdet(np.eye(16) + second_moment)[1]) > 1.0


def test_excitation_falls_with_a_shared_component_and_with_concentration():
    """The one score has to cover both of the paper's failure modes, or it covers neither."""
    base = _batch(n=600, d=64, scale=0.3, seed=3)
    assert excitation(base) > excitation(base + 1.0) > excitation(base + 10.0)
    rng = np.random.default_rng(4)
    concentrated = rng.standard_normal((600, 3)) @ rng.standard_normal((3, 64))
    assert excitation(concentrated) < 0.2 < excitation(base)


def test_excitation_is_invariant_to_scale_and_rotation():
    """Both are Appendix A's, and both are why the score is comparable across runs.

    Scale invariance is what makes it readable on our corpus at all: `val_per_dim_std_median`
    spans 1.08e-6 to 0.569 over the records that carry it, so any diagnostic that moved with the
    latent's scale would rank runs by their scale.
    """
    base = _batch(n=500, d=32, scale=0.2, seed=5)
    rng = np.random.default_rng(6)
    q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    assert excitation(base * 7.0) == pytest.approx(excitation(base), rel=1e-6)
    # And at the scale our own records live at, which the paper's energy floor would have swallowed:
    # a mean energy four decades under their 1e-6, where a floored implementation returns 0.0 for
    # every latent whatever its structure. `excitation` here is unfloored for that reason.
    assert excitation(base * 1e-4) == pytest.approx(excitation(base), rel=1e-6)
    assert excitation(base * 1e-4) > 0.5
    assert excitation(base @ q) == pytest.approx(excitation(base), rel=1e-6)


def test_mean_cosine_separates_a_shared_component_from_isotropy():
    base = _batch(n=300, d=32, scale=0.3, seed=7)
    assert abs(mean_sample_cosine(base)) < 0.05
    assert mean_sample_cosine(base + 10.0) > 0.95


def test_mean_cosine_matches_the_pairwise_definition_it_replaces():
    """The linear form is an identity, not an approximation; a drift here would be silent."""
    x = _batch(n=120, d=8, scale=0.4, seed=8) + 0.6
    u = x / np.linalg.norm(x, axis=1, keepdims=True)
    gram = u @ u.T
    n = x.shape[0]
    pairwise = (gram.sum() - np.trace(gram)) / (n * (n - 1))
    assert mean_sample_cosine(x) == pytest.approx(float(pairwise), rel=1e-9, abs=1e-12)


def test_latent_geometry_names_and_recovers_f():
    x = _batch(n=400, d=32, scale=0.25, seed=9) + 2.0
    g = latent_geometry(x, "target_")
    assert set(g) == {f"target_{k}" for k in ("mean_energy", "mean_norm", "var_fraction",
                                              "excitation", "excitation_energy_floor_active",
                                              "centered_effective_rank", "mean_cosine")}
    assert g["target_excitation_energy_floor_active"] is False
    tiny = latent_geometry(_batch(n=200, d=32, scale=3.3e-5, seed=10))
    assert tiny["excitation_energy_floor_active"] is True
    assert tiny["excitation"] > 0.5, "the floor is reported, never applied"
    # f is tr(Sigma) / E||x||^2, which is how it was recovered from the committed records.
    expected = float(x.var(axis=0).sum()) / (float((x ** 2).sum()) / x.shape[0])
    assert g["target_var_fraction"] == pytest.approx(expected, rel=1e-9)
    assert 0.0 < g["target_var_fraction"] < 1.0


def test_the_new_columns_are_diagnostic_and_no_floor_reads_them():
    """`source_effective_rank` carried this assertion for the same reason (report 075).

    D-53(b) is a pre-registered rule; a diagnostic added to the same function must not quietly
    become a limb of it, and the only way to say so is to pin the key list.
    """
    assert LATENT_FLOOR_KEYS == ("val_effective_rank", "val_decoder_r2", "val_latent_dim",
                                 "val_target_effective_rank")


def test_excitation_takes_no_energy_floor_argument_and_the_constant_reaches_only_the_flag():
    """VERIFY report 153's required fix, pinned so the parameter cannot come back unread.

    `excitation` had an `eps` argument that appeared in the signature and in a comment and nowhere
    in the body, so a caller asking for the paper's floored form got the unfloored one with nothing
    raised -- the shape where a guard is cheaper to satisfy than to earn. The floor constant is kept
    and must reach exactly one place: the reported flag, which says whether the paper's
    implementation would have floored the value, while ours is unchanged.
    """
    assert "eps" not in inspect.signature(metrics.excitation).parameters

    # The flag fires at our own records' scale and the score is still the unfloored one, which is
    # the whole reason the constant is recorded rather than applied.
    rng = np.random.default_rng(5)
    small = rng.normal(size=(600, 128)) * 3.3e-5
    g = metrics.latent_geometry(small)
    assert g["mean_energy"] < metrics.EPS_EXC
    assert g["excitation_energy_floor_active"] is True
    assert g["excitation"] == pytest.approx(metrics.excitation(small * 1e6), abs=1e-6)
    assert g["excitation"] > 0.9

    big = rng.normal(size=(600, 128))
    assert metrics.latent_geometry(big)["excitation_energy_floor_active"] is False

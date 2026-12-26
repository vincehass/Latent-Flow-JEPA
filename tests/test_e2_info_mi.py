"""E2's per-block InfoNCE bound: the estimator, and the measurement behind its estimand.

The decisive test here is `test_conditioning_on_the_whole_latent_makes_the_comparison_vacuous`:
it is the measurement that chose the estimand, not a check of an arbitrary choice, and it
fails if the conditioning is put back.
"""

from __future__ import annotations

import math

import pytest
import torch

from latentflow.eval.info_mi import (
    BLOCKS,
    block_mi_estimates,
    e2_metrics,
    info_nce_bound,
)


class _Cfg:
    dim_static = 8


class _Model:
    """Only what the estimator uses: `cfg.dim_static` and a frozen `action_embed`."""

    cfg = _Cfg()

    def __init__(self, n_actions: int = 16, a_dim: int = 4) -> None:
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(n_actions, a_dim)

    def action_embed(self, a: torch.Tensor) -> torch.Tensor:
        return self.emb(a).sum(dim=-2)


def _data(b: int = 512, k: int = 16, n_actions: int = 16, static_noise: bool = True):
    """Static block pure noise, intervention block a clean code of the action."""
    torch.manual_seed(0)
    actions = torch.randint(0, n_actions, (b, 1))
    negatives = torch.randint(0, n_actions, (b, k - 1, 1))
    static = torch.randn(b, 8) if static_noise else None
    inter = torch.zeros(b, 8)
    inter[torch.arange(b), actions[:, 0] % 8] = 3.0
    inter = inter + 0.1 * torch.randn(b, 8)
    if static is None:                      # a static block that DOES carry the action
        static = inter.clone()
    return torch.cat([static, inter], dim=-1), actions, negatives


# --------------------------------------------------------------------------- the bound itself

def test_a_perfect_critic_reaches_the_log_k_ceiling_and_no_further():
    """The InfoNCE bound is capped at log K; a separating critic sits at the cap."""
    b, k = 64, 16
    a_emb = torch.zeros(b, k, 2)
    a_emb[:, 0, 0] = 1.0                    # the true action is marked in channel 0

    class Perfect(torch.nn.Module):
        def forward(self, x):               # score the marked candidate enormously higher
            return (x[..., -2:-1] * 50.0)

    bound = float(info_nce_bound(Perfect(), torch.zeros(b, 4), a_emb))
    assert bound == pytest.approx(math.log(k), abs=1e-6), bound
    # 1e-6, not 0: the bound is computed in float32 and a separating critic lands 7.6e-9
    # ABOVE log 16 by rounding. The cap is a property of the estimator in exact
    # arithmetic, and a test that asserted it exactly would be asserting float64.
    assert bound <= math.log(k) + 1e-6, "the bound cannot exceed its own ceiling"


def test_a_critic_that_cannot_tell_scores_zero():
    b, k = 64, 16
    a_emb = torch.randn(b, k, 2)

    class Constant(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(*x.shape[:-1], 1)

    assert float(info_nce_bound(Constant(), torch.zeros(b, 4), a_emb)) == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------- the estimand, and the measurement that chose it

def test_conditioning_on_the_whole_latent_makes_the_comparison_vacuous():
    """Why E2 estimates `I(block; A)` and not the training term's conditional bound.

    The whole latent contains the intervention block, so a critic nominally scoring the
    *static* block can read the action out of the conditioning. With the static block set
    to pure noise, a conditioned critic scores it like the signal block; unconditioned, it
    does not. This test is the measurement the decision rests on.
    """
    z, actions, negatives = _data()
    model = _Model()
    k = negatives.shape[1] + 1
    torch.manual_seed(0)
    order = torch.randperm(len(z))
    fit, ev = order[: len(z) // 2], order[len(z) // 2 :]
    with torch.no_grad():
        a_emb = model.action_embed(torch.cat([actions.unsqueeze(1), negatives], dim=1))

    def _fit(block, cond):
        torch.manual_seed(0)
        in_dim = block.shape[-1] + a_emb.shape[-1] + (0 if cond is None else cond.shape[-1])
        critic = torch.nn.Sequential(torch.nn.Linear(in_dim, 64), torch.nn.ReLU(),
                                     torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
        for _ in range(200):
            opt.zero_grad(set_to_none=True)
            (-info_nce_bound(critic, block[fit], a_emb[fit],
                             None if cond is None else cond[fit])).backward()
            opt.step()
        with torch.no_grad():
            return float(info_nce_bound(critic, block[ev], a_emb[ev],
                                        None if cond is None else cond[ev]))

    static, inter = z[:, :8], z[:, 8:]
    cond_static, cond_inter = _fit(static, z), _fit(inter, z)
    bare_static, bare_inter = _fit(static, None), _fit(inter, None)

    # Conditioned: the noise block is within half a nat of the signal block, out of a
    # ceiling of log 16 = 2.77 -- the comparison cannot see the difference it exists for.
    assert abs(cond_static - cond_inter) < 0.5, (cond_static, cond_inter)
    # Unconditioned: the noise block is clearly worse, which is the comparison P3 reads.
    assert bare_inter - bare_static > 1.0, (bare_inter, bare_static)


def test_the_estimator_passes_no_conditioning(monkeypatch):
    """Every call gets `cond=None`, and the critic's first layer is block + action wide.

    Asserted by spying on the real calls, not by reading the estimand string the
    estimator writes about itself: with the conditioning restored everywhere, that string
    is unchanged, so a test reading it passes on the code it exists to forbid
    (VERIFY 068's required fix). The width is read off `nn.Linear.in_features`, which the
    sabotage cannot leave alone -- adding `cond` to the critic's input widens it.
    """
    from latentflow.eval import info_mi

    seen: list[tuple[int, bool]] = []
    real = info_mi.info_nce_bound

    def spy(critic, block, a_emb, cond=None):
        first = next(m for m in critic.modules() if isinstance(m, torch.nn.Linear))
        seen.append((int(first.in_features), cond is None))
        assert block.shape[-1] + a_emb.shape[-1] == first.in_features, (
            f"critic takes {first.in_features} inputs for a {block.shape[-1]}-d block "
            f"and a {a_emb.shape[-1]}-d action embedding"
        )
        return real(critic, block, a_emb, cond)

    monkeypatch.setattr(info_mi, "info_nce_bound", spy)
    z, actions, negatives = _data(b=64, k=8)
    model = _Model()
    out = info_mi.block_mi_estimates(model, z, actions, negatives, steps=5, blocks=("static",))

    assert seen, "info_nce_bound was never called"
    assert all(no_cond for _, no_cond in seen), "a call carried conditioning"
    a_dim = model.action_embed(actions.unsqueeze(1)).shape[-1]
    assert {w for w, _ in seen} == {int(_Cfg.dim_static) + a_dim}
    assert out["_shared"]["estimand"].startswith("I(block; A)")


# ------------------------------------------------------------------------- the estimates

def test_the_noise_block_scores_below_the_action_block():
    z, actions, negatives = _data()
    out = block_mi_estimates(_Model(), z, actions, negatives, steps=300)
    assert out["intervention"]["estimate_nats"] - out["static"]["estimate_nats"] > 1.0, out


def test_a_static_block_that_carries_the_action_scores_like_it():
    """The control for the test above: the gap is a fact about the data, not the code."""
    z, actions, negatives = _data(static_noise=False)
    out = block_mi_estimates(_Model(), z, actions, negatives, steps=300)
    gap = out["intervention"]["estimate_nats"] - out["static"]["estimate_nats"]
    assert abs(gap) < 0.5, gap


def test_the_bound_is_read_off_rows_the_critic_did_not_fit():
    """Overfitting must be visible rather than prevented silently.

    A pure-noise block has no information to find, so any bound its critic achieves on the
    fit half is memorisation -- and the held-out number must be lower. If the estimator
    scored the fit half, a noise block would look informative.
    """
    z, actions, negatives = _data()
    out = block_mi_estimates(_Model(), z, actions, negatives, steps=300, blocks=("static",))
    assert out["static"]["estimate_on_fit_half_nats"] > out["static"]["estimate_nats"], out
    assert out["_shared"]["n_fit"] + out["_shared"]["n_eval"] == len(z)


def test_every_block_is_measured_under_the_same_settings():
    z, actions, negatives = _data(b=64, k=8)
    out = block_mi_estimates(_Model(), z, actions, negatives, steps=5)
    assert {out[b]["steps"] for b in BLOCKS} == {5}
    assert {out[b]["k"] for b in BLOCKS} == {8}
    assert {out[b]["ceiling_nats"] for b in BLOCKS} == {math.log(8)}
    assert out["whole"]["dim"] == out["static"]["dim"] + out["intervention"]["dim"]


def test_at_ceiling_is_flagged_and_the_gap_says_it_is_a_lower_bound():
    ceiling = math.log(256)
    estimates = {
        "_shared": {"ceiling_nats": ceiling, "k": 256},
        "intervention": {"estimate_nats": ceiling, "at_ceiling": True},
        "static": {"estimate_nats": 1.0, "at_ceiling": False},
        "whole": {"estimate_nats": ceiling, "at_ceiling": True},
    }
    flat = e2_metrics(estimates)
    assert flat["mi_gap_nats"] == pytest.approx(ceiling - 1.0)
    assert flat["mi_gap_is_a_lower_bound"] is True
    assert flat["mi_ceiling_nats"] == pytest.approx(ceiling)


def test_the_gap_is_intervention_minus_static_and_never_involves_whole():
    """`whole` has twice the input width and is not a fair competitor (probes.py says the
    same of its ridge column), so it must not enter the paired figure P3 reads."""
    estimates = {
        "_shared": {"ceiling_nats": math.log(16), "k": 16},
        "intervention": {"estimate_nats": 2.0, "at_ceiling": False},
        "static": {"estimate_nats": 0.5, "at_ceiling": False},
        "whole": {"estimate_nats": 99.0, "at_ceiling": True},
    }
    assert e2_metrics(estimates)["mi_gap_nats"] == pytest.approx(1.5)


def test_a_mismatched_batch_is_refused():
    z, actions, negatives = _data(b=64, k=8)
    with pytest.raises(ValueError, match="agree on the batch"):
        block_mi_estimates(_Model(), z[:32], actions, negatives, steps=1)

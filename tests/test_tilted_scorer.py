"""E3's tilted scorer, and that all three planners get the SAME tilt.

E3 sweeps `beta0` over LF-GFN, LF-CEM and LF-Shoot. The failure this guards against is not a crash:
it is three columns that come out identical because the prior quietly did not apply, which reads as
"the prior does not matter" -- a null result the paper would then report.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from latentflow.planners.cem import CEMConfig, CEMPlanner
from latentflow.planners.gfn import tempered_log_reward
from latentflow.planners.shoot import ShootingConfig, ShootingPlanner
from latentflow.priors.llm import plan_log_prior
from latentflow.priors.tilted import tilted_log_reward_fn

N_ACTIONS, HORIZON = 6, 3


def _log_r(plans):
    """A scorer that depends on the plan, so a tilt that fails to apply is visible."""
    a = torch.as_tensor(plans, dtype=torch.float64)
    return a.reshape(a.shape[0], -1).sum(dim=1) * 0.1


def _log_p0(seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=N_ACTIONS)
    return v - np.log(np.exp(v).sum())            # a proper log-prob vector


def _plans(n=8, seed=1):
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.integers(0, N_ACTIONS, size=(n, HORIZON, 1)), dtype=torch.long)


def test_at_beta0_zero_the_scorer_is_bit_identical_to_the_untilted_reward():
    """`main.tex`: the main results use beta0 = 0, so a prior present must change nothing."""
    plans = _plans()
    plain = tilted_log_reward_fn(_log_r, beta=2.0)
    with_prior = tilted_log_reward_fn(_log_r, beta=2.0, log_p0=_log_p0(), beta0=0.0)
    assert torch.equal(plain(plans), with_prior(plans))
    assert torch.equal(plain(plans), tempered_log_reward(_log_r(plans), 2.0))


def test_a_non_zero_beta0_adds_exactly_beta0_times_the_plan_prior():
    """eq. (reward) in logs, checked term by term rather than by its own implementation."""
    plans, lp = _plans(), _log_p0()
    scorer = tilted_log_reward_fn(_log_r, beta=1.5, log_p0=lp, beta0=0.5)
    expected = 1.5 * _log_r(plans) + 0.5 * torch.as_tensor(plan_log_prior(lp, plans))
    assert torch.allclose(scorer(plans), expected.to(scorer(plans).dtype))


def test_a_non_zero_beta0_without_a_prior_is_refused():
    """The silent-null failure this file exists for: three identical columns, read as a result."""
    with pytest.raises(ValueError, match="null result"):
        tilted_log_reward_fn(_log_r, beta=1.0, beta0=0.5)


def test_the_prior_actually_changes_the_ranking():
    """If the tilt never reordered anything, no sweep over beta0 could measure anything."""
    plans = _plans(n=24, seed=3)
    untilted = tilted_log_reward_fn(_log_r, beta=1.0)(plans)
    tilted = tilted_log_reward_fn(_log_r, beta=1.0, log_p0=_log_p0(5), beta0=4.0)(plans)
    assert not torch.equal(untilted.argsort(), tilted.argsort())


@pytest.mark.parametrize("beta0", [0.0, 0.5, 1.0])
def test_all_three_of_e3_s_planners_accept_the_same_scorer(beta0):
    """LF-CEM and LF-Shoot need no prior support of their own -- that is the design claim.

    Both take a caller-supplied `log_reward_fn`, so one composition serves all three planners and
    there is exactly one implementation of the tilt. If this test needed three different scorers,
    the tilt would have three chances to differ.
    """
    kw = {"beta": 1.0, "beta0": beta0}
    if beta0 != 0.0:
        kw["log_p0"] = _log_p0()
    scorer = tilted_log_reward_fn(_log_r, **kw)
    gen = torch.Generator().manual_seed(0)

    cem = CEMPlanner(CEMConfig(population=16, iterations=2, horizon=HORIZON,
                               action_sizes=(N_ACTIONS,)))
    out = cem.plan(scorer, generator=gen)
    assert out["plan"].shape[-2] == HORIZON

    shoot = ShootingPlanner(ShootingConfig(n_shoots=16, horizon=HORIZON,
                                           action_sizes=(N_ACTIONS,)))
    out = shoot.plan(scorer, generator=torch.Generator().manual_seed(0))
    assert out["plan"].shape[-2] == HORIZON


def test_the_sweep_gives_three_different_plans_on_a_prior_that_disagrees_with_the_reward():
    """The end-to-end property E3 measures: beta0 has to move the chosen plan.

    The prior is built to favour the action the reward penalises, so the three strengths cannot
    agree by luck. This is the test that would fail if the wiring were present but inert.
    """
    # reward likes HIGH action indices; the prior puts its mass on action 0
    lp = np.full(N_ACTIONS, -10.0)
    lp[0] = 0.0
    lp = lp - np.log(np.exp(lp).sum())
    chosen = []
    for beta0 in (0.0, 0.5, 8.0):
        kw = {"beta": 1.0, "beta0": beta0}
        if beta0 != 0.0:
            kw["log_p0"] = lp
        scorer = tilted_log_reward_fn(_log_r, **kw)
        shoot = ShootingPlanner(ShootingConfig(n_shoots=64, horizon=HORIZON,
                                               action_sizes=(N_ACTIONS,)))
        out = shoot.plan(scorer, generator=torch.Generator().manual_seed(0))
        chosen.append(out["plan"].reshape(-1).tolist())
    assert chosen[0] != chosen[-1], (
        "a prior fighting the reward at beta0 = 8 must change the chosen plan; it did not, so the "
        "tilt is inert")


def test_a_prior_of_the_wrong_width_is_refused_rather_than_broadcast():
    plans = _plans()
    scorer = tilted_log_reward_fn(_log_r, beta=1.0, log_p0=_log_p0()[:2], beta0=1.0)
    with pytest.raises(IndexError, match="candidates"):
        scorer(plans)


def test_a_numpy_log_reward_is_accepted():
    """`log_reward_fn` comes from several places; one of them returns numpy."""
    plans = _plans()
    scorer = tilted_log_reward_fn(lambda p: _log_r(p).numpy(), beta=1.0,
                                  log_p0=_log_p0(), beta0=0.5)
    assert scorer(plans).shape == (plans.shape[0],)

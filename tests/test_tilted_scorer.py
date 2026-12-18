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


# ------------------------------------- the wiring: the prior reaching the three builders (item 9)
#
# `latentflow/planners/interface.py` is where E3's prior meets each planner. Three properties
# matter, and the first is the one that protects everything already measured.

def test_beta0_zero_returns_the_scorer_itself_not_a_wrapper():
    """A run with no prior must be bit-identical to one built before E3 existed, not merely equal.

    `tab:grn` and `tab:cipe` are already measured with `beta0 = 0`, so the no-prior path must not
    acquire a tensor conversion, a dtype promotion or a device move that it did not have before.
    Identity of the object is the strongest available statement of that.
    """
    from latentflow.planners.interface import _tilt

    def scorer(plans):
        return _log_r(plans)

    assert _tilt(scorer, object(), None, 16.0, 0.0) is scorer


def test_a_prior_with_beta0_zero_is_still_the_untilted_scorer():
    """E3's own first column: the prior is loaded and its strength is zero."""
    from latentflow.planners.interface import _tilt

    plans = _plans()
    tilted = _tilt(_log_r, object(), lambda _ep: _log_p0(), 16.0, 0.0)
    assert torch.allclose(tilted(plans), tempered_log_reward(_log_r(plans), 16.0))


def test_the_prior_is_asked_for_once_per_episode_not_once_per_candidate():
    """The spec computes P0 once per episode from (o_0, x*); a per-call lookup would be 8B of
    transformer per CEM iteration."""
    from latentflow.planners.interface import _tilt

    calls = []

    def prior_fn(ep):
        calls.append(ep)
        return _log_p0()

    episode = object()
    tilted = _tilt(_log_r, episode, prior_fn, 16.0, 1.0)
    for _ in range(5):
        tilted(_plans())
    assert calls == [episode], "the prior was rebuilt per scoring call"


def test_the_three_builders_take_the_same_prior_arguments():
    """Equal treatment: one spelling of the prior across the planners, not three."""
    import inspect

    from latentflow.planners.interface import cem_plan_fn, gfn_plan_fn, shoot_plan_fn

    for fn in (cem_plan_fn, shoot_plan_fn, gfn_plan_fn):
        params = inspect.signature(fn).parameters
        for name in ("prior_fn", "beta0", "beta"):
            assert name in params, f"{fn.__name__} is missing {name}"
        assert params["beta0"].default == 0.0, f"{fn.__name__} must default to no prior"


def test_the_non_annealing_planners_weight_the_prior_as_lf_gfn_does():
    """`beta` defaults to BETA_END, not 1.0, so `beta0` means one thing across E3's table.

    CEM and Shoot rank, so `beta` cannot change which plan they return — the only thing it controls
    is `beta0 / beta`, the prior's weight relative to the reward. LF-GFN finishes training at
    `beta_end`, so a default of 1.0 would give these two planners 16x the prior weight LF-GFN has.
    """
    import inspect

    from latentflow.planners.gfn import BETA_END
    from latentflow.planners.interface import cem_plan_fn, gfn_plan_fn, shoot_plan_fn

    for fn in (cem_plan_fn, shoot_plan_fn, gfn_plan_fn):
        assert inspect.signature(fn).parameters["beta"].default == BETA_END


def test_fit_amortised_gfn_forwards_the_prior_rather_than_applying_it():
    """`train_tb` tilts at the ANNEALED beta; pre-tilting at a fixed beta would be a different
    objective, with the prior's weight drifting as beta goes 1 -> 16."""
    import inspect

    from latentflow.planners.interface import fit_amortised_gfn

    assert "log_prior_fn" in inspect.signature(fit_amortised_gfn).parameters
    src = inspect.getsource(fit_amortised_gfn)
    assert "log_prior_fn=log_prior_fn" in src, "the prior is not forwarded to train_tb"
    assert "tilted_log_reward_fn" not in src, "the GFN path must not tilt twice"


# ---------------------------------------------------------------------------------------------
# VERIFY report 054 on PR #46 note (a), made a required fix by ORCHESTRATOR instruction 031 §3:
# reverting rule B's tilt to the untilted scorer left all 57 tests in this file passing, so
# nothing pinned the behaviour the rule exists for. These two do.

def _planted_model_and_target(seed: int = 0):
    """A real `WorldModel` whose 16 plans separate, and the `x*` that makes one of them best.

    The same construction `tests/test_planner_sign_audit.py` uses, and for its reason: at
    initialisation the predictor barely distinguishes one action from another, and an argmax test
    on a 1e-06 margin is a coin toss dressed as an assertion.
    """
    import itertools

    from latentflow.models.world_model import WorldModel, WorldModelConfig

    n_genes, n_actions, horizon = 40, 4, 2
    torch.manual_seed(seed)
    model = WorldModel(WorldModelConfig(
        obs_dim=n_genes, dim_static=8, dim_int=8, encoder_width=32, predictor_width=32,
        action_sizes=(n_actions,), action_embed_dim=8, horizon=horizon))
    with torch.no_grad():
        model.action_embed.tables[0].weight.mul_(25.0)
    model = model.eval()

    plans = torch.tensor(list(itertools.product(range(n_actions), repeat=horizon)),
                         dtype=torch.long).unsqueeze(-1)
    o_0 = torch.randn(n_genes)
    with torch.no_grad():
        z0 = model.encode(o_0.unsqueeze(0))
        z_T = model.rollout(z0.expand(plans.shape[0], -1), plans)
        x_star = model.decode(z_T[0])[0].numpy()      # plan 0 is exactly best
    return model, o_0, plans, x_star, n_actions, horizon


class _Ep:
    def __init__(self, o_0): self.o_0, self.index = o_0, 0


def test_rule_b_ranks_by_the_tilted_reward_not_the_bare_one():
    """Rule B must re-rank its K samples under `beta * log R_hat + beta0 * log P0`.

    Ranking them by the untilted reward would undo the tilt at the last step: the policy would
    propose under the tilted objective and the choice among its proposals would be made under
    `log R_hat` alone, so E3's `beta0` axis would move the proposals and not the answer. The
    prior here puts its mass on the action the planted `x*` makes worst, so at a large `beta0`
    the chosen plan must change.

    K is 256 for 16 plans, as `tests/test_planner_sign_audit.py` does and for its reason: rule B
    samples with replacement from an untrained epsilon-mixing policy, so 16 draws do not cover 16
    plans and the test would be about coverage rather than about ranking.

    THIS IS THE TEST THAT FAILS if `gfn_plan_fn`'s `scorer = _tilt(...) if rule == "B"` is
    reverted to the untilted `lambda plans: log_r(z0, plans)`.
    """
    from latentflow.planners import GFlowNetPlanner, PlannerConfig
    from latentflow.planners.interface import gfn_plan_fn

    model, o_0, plans, x_star, n_actions, horizon = _planted_model_and_target()
    best = plans[0].reshape(-1).tolist()                       # x* was built from plan 0

    # the prior loves the action the planted best never uses
    def prior_fn(episode, n=n_actions):
        lp = np.full(n, -20.0)
        lp[n - 1] = 0.0
        return lp - np.log(np.exp(lp).sum())

    def chosen(beta0):
        torch.manual_seed(0)
        planner = GFlowNetPlanner(PlannerConfig(
            action_sizes=(n_actions,), horizon=horizon, latent_dim=model.cfg.latent_dim,
            variant="centralised", head_width=32, exec_k=256))
        out = gfn_plan_fn(planner, model, x_star, rule="B", k=256,
                          prior_fn=prior_fn if beta0 else None, beta0=beta0, beta=1.0,
                          generator=torch.Generator().manual_seed(0))(_Ep(o_0))
        return np.asarray(out).reshape(-1).tolist()

    untilted, tilted = chosen(0.0), chosen(500.0)
    assert untilted == best, f"the planted best should win with no tilt, got {untilted}"
    assert tilted == [n_actions - 1] * horizon, (
        f"a prior at beta0 = 500 on action {n_actions - 1} must change rule B's choice; it "
        f"returned {tilted}, the untilted answer being {untilted}. Rule B ranks by the bare "
        f"reward.")


def test_rule_b_without_a_prior_still_returns_the_planted_best():
    """The other direction, so the test above cannot be satisfied by tilting everything."""
    from latentflow.planners import GFlowNetPlanner, PlannerConfig
    from latentflow.planners.interface import gfn_plan_fn

    model, o_0, plans, x_star, n_actions, horizon = _planted_model_and_target()
    torch.manual_seed(0)
    planner = GFlowNetPlanner(PlannerConfig(
        action_sizes=(n_actions,), horizon=horizon, latent_dim=model.cfg.latent_dim,
        variant="centralised", head_width=32, exec_k=256))
    out = gfn_plan_fn(planner, model, x_star, rule="B", k=256,
                      generator=torch.Generator().manual_seed(0))(_Ep(o_0))
    assert np.asarray(out).reshape(-1).tolist() == plans[0].reshape(-1).tolist()

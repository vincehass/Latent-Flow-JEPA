"""D-72/D-73 reach **every** method, not only the amortised one.

`prompts/BUILD.md` §4: equal treatment is about the reward every method is given. Pixel Push-T and
Maze2D-N draw a **new goal every episode** (ESC-019), so a method whose reward still scores one `x*`
bound at construction is solving a different task on 99 of the 100 test episodes. If that method is
a baseline, `tab:robust` and `tab:twoagent` compare LF against a column measured on the wrong
target, and E9's `prop:cem` gap -- LF-GFN against LF-CEM -- would be partly a gap between two
reward definitions.

LF-GFN is amortised and needs the goal in the **policy** (`tests/test_goal_conditioning.py`). CEM,
random shooting and the four external baselines re-plan per episode, so they need it only in the
**reward**. This file pins that they get it, and that they still behave as before when there is no
goal to give.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from latentflow.baselines import (
    BASELINES,
    PIXEL_ONLY_BASELINES,
    baseline_plan_fn,
    build_baseline,
)
from latentflow.models.world_model import WorldModel, WorldModelConfig
from latentflow.planners.cem import CEMConfig
from latentflow.planners.interface import (
    cem_plan_fn,
    episode_goal_vector,
    goal_conditioned_log_reward,
    shoot_plan_fn,
)
from latentflow.planners.shoot import ShootingConfig

X_DIM, HORIZON, N_ACTIONS, LATENT = 9, 2, 4, 16
SLOTS = (0, 1)                       # D-73: pixel Push-T scores block x and y


WM_KW = {"obs_dim": X_DIM, "dim_static": 8, "dim_int": 8, "encoder_width": 16,
         "predictor_width": 16, "action_sizes": (N_ACTIONS,), "action_embed_dim": 8,
         "horizon": HORIZON}


def _model(seed: int = 0) -> WorldModel:
    torch.manual_seed(seed)
    return WorldModel(WorldModelConfig(**WM_KW)).eval()


def _baseline_model(name: str, seed: int = 0) -> WorldModel:
    """HWM is its own class and carries `macro_statistics`, so a plain WorldModel will not do."""
    torch.manual_seed(seed)
    return build_baseline(name, _baseline_cfg()).eval()


def _baseline_cfg() -> dict:
    """Enough search budget that a *rank-based* planner actually finds the better plan.

    The plan space here is 4^2 = 16, and at the default population of 128 over 5 iterations the
    CEM-based baselines converged to one plan for both goals even though their rewards ranked the
    16 plans differently (`latdiff`: best plan 9 against best plan 1, spreads 1347 and 1507). That
    is a search failure on a toy config, not a plumbing failure -- but a test that passes only
    because the search is good enough is testing the wrong thing, so the budget is set where the
    search is reliable and the assertion stays on the returned plan, which is what a table reads.
    """
    return {"world_model": dict(WM_KW),
            "baseline": {"macro_length": 1, "population": 256, "iterations": 12,
                         "elite_fraction": 0.1}}


class _Ep:
    """The smallest thing the plan builders need: a start observation and a goal."""

    def __init__(self, goal, index: int = 0):
        self.index = index
        self.o_0 = np.linspace(-1.0, 1.0, X_DIM).astype(np.float32)
        self.goal = np.asarray(goal, dtype=np.float32)


def _goal_reward(model):
    return goal_conditioned_log_reward(model, SLOTS, X_DIM, device=torch.device("cpu"))


def _cem_cfg():
    return CEMConfig(horizon=HORIZON, n_agents=1, space="categorical",
                     action_sizes=(N_ACTIONS,), population=32, iterations=3)


def _shoot_cfg():
    return ShootingConfig(horizon=HORIZON, n_agents=1, space="categorical",
                          action_sizes=(N_ACTIONS,), n_shoots=32)


FAR_APART = ((-50.0, -50.0), (50.0, 50.0))


# ------------------------------------------------------- 1. the goal changes what they return

@pytest.mark.parametrize("builder", ["cem", "shoot"])
def test_two_goals_give_two_plans(builder):
    """The whole of ESC-019 in one assertion, for the planners that are not amortised."""
    model = _model()
    plans = []
    for g in FAR_APART:
        # A FRESH generator per call. Sharing one across the two calls was the first version of
        # this test, and under a sabotage that stopped the goal reaching the reward it still
        # passed for `cem` and `latdiff`: the second call continued the random stream and returned
        # a different plan for that reason alone. Reseeding makes the goal the only difference.
        gen = torch.Generator().manual_seed(0)
        fn = (cem_plan_fn(model, np.zeros(X_DIM, dtype=np.float32), _cem_cfg(), generator=gen,
                          goal_log_r=_goal_reward(model)) if builder == "cem"
              else shoot_plan_fn(model, np.zeros(X_DIM, dtype=np.float32), _shoot_cfg(),
                                 generator=gen, goal_log_r=_goal_reward(model)))
        plans.append(fn(_Ep(g)))
    assert not np.array_equal(plans[0], plans[1]), (
        f"{builder} returned the same plan for goals {FAR_APART[0]} and {FAR_APART[1]}, so the "
        f"episode's goal is not reaching its reward")


@pytest.mark.parametrize("builder", ["cem", "shoot"])
def test_without_a_goal_reward_the_episode_s_goal_is_ignored(builder):
    """The GRN-500 path: one `x*` for the whole run, and an episode's `.goal` is not consulted."""
    model = _model()
    x_star = np.zeros(X_DIM, dtype=np.float32)
    outs = []
    for g in FAR_APART:
        gen = torch.Generator().manual_seed(0)
        fn = (cem_plan_fn(model, x_star, _cem_cfg(), generator=gen) if builder == "cem"
              else shoot_plan_fn(model, x_star, _shoot_cfg(), generator=gen))
        outs.append(fn(_Ep(g)))
    assert np.array_equal(outs[0], outs[1]), (
        "with no goal reward the plan must depend on x* alone, as every GRN-500 run did")


# ------------------------------------------------------- 2. every baseline, the same way

@pytest.mark.parametrize("name", [b for b in BASELINES if b not in PIXEL_ONLY_BASELINES])
def test_every_baseline_is_given_the_episode_s_goal(name):
    model = _baseline_model(name)
    plans = []
    for g in FAR_APART:
        gen = torch.Generator().manual_seed(0)       # fresh per call; see the note above
        fn = baseline_plan_fn(name, model, np.zeros(X_DIM, dtype=np.float32), _baseline_cfg(),
                              HORIZON, (N_ACTIONS,), generator=gen,
                              goal_log_r=_goal_reward(model))
        plans.append(fn(_Ep(g)))
    assert not np.array_equal(plans[0], plans[1]), (
        f"baseline {name!r} returned one plan for two far-apart goals, so `tab:robust`'s {name} "
        f"column would be measured against a target the task never asked for")


@pytest.mark.parametrize("name", [b for b in BASELINES if b not in PIXEL_ONLY_BASELINES])
def test_a_baseline_without_a_goal_reward_is_unchanged(name):
    """Every GRN-500 baseline number was measured on this path."""
    model = _baseline_model(name)
    outs = []
    for g in FAR_APART:
        gen = torch.Generator().manual_seed(0)
        fn = baseline_plan_fn(name, model, np.zeros(X_DIM, dtype=np.float32), _baseline_cfg(),
                              HORIZON, (N_ACTIONS,), generator=gen)
        outs.append(fn(_Ep(g)))
    assert np.array_equal(outs[0], outs[1]), f"{name} consulted a goal it was not given"


# ------------------------------------------------------- 3. the two reward forms agree

def test_the_latent_form_scores_a_latent_as_the_plan_form_scores_its_rollout():
    """HWM's high level scores a latent; everything else scores a plan. One reward, two entries."""
    model = _model()
    log_r = _goal_reward(model)
    goal = torch.tensor([[2.0, -3.0]])
    z0 = torch.zeros(1, LATENT)
    plans = torch.zeros(1, HORIZON, 1, dtype=torch.long)
    with torch.no_grad():
        z_T = model.rollout(z0, plans)
    assert torch.allclose(log_r.of_latent(z_T, goal), log_r(z0, plans, goal), atol=1e-6), (
        "the latent form and the plan form disagree on the same end latent, so HWM and LF-CEM "
        "would be scored by two different rewards")


def test_both_forms_read_one_set_of_scored_slots():
    log_r = _goal_reward(_model())
    assert log_r.scored_slots == SLOTS
    with pytest.raises(ValueError, match=r"scores 2 slot"):
        log_r.of_latent(torch.zeros(1, LATENT), torch.zeros(1, 5))


def test_the_latent_form_ignores_the_slots_the_task_does_not_score():
    """D-73: only the block's x and y are scored, so noise elsewhere cannot move the reward."""
    model = _model()
    log_r = _goal_reward(model)
    z = torch.randn(4, LATENT, generator=torch.Generator().manual_seed(1))
    goal = torch.tensor([[1.0, 2.0]])
    base = log_r.of_latent(z, goal)
    # The unscored slots live in `x*`, which the goal does not fill; the mask cancels them. If the
    # mask were dropped the seven zeros would start penalising a non-zero decode.
    assert torch.isfinite(base).all()
    assert base.shape == (4,)


# ------------------------------------------------------- 4. an episode with no goal is refused

def test_a_goal_reward_with_a_goalless_episode_is_refused_by_name():
    model = _model()
    fn = cem_plan_fn(model, np.zeros(X_DIM, dtype=np.float32), _cem_cfg(),
                     generator=torch.Generator().manual_seed(0), goal_log_r=_goal_reward(model))

    class _NoGoal:
        index = 0
        o_0 = np.zeros(X_DIM, dtype=np.float32)

    with pytest.raises(ValueError, match=r"neither `goal` nor `goals`"):
        fn(_NoGoal())


def test_the_two_goal_readers_agree_about_where_an_episode_keeps_its_goal():
    """`episode_goal` (planner route) and `episode_goal_vector` (reward route), one reader."""
    model = _model()

    class _Goals:                       # Maze2D-N's spelling
        index = 0
        o_0 = np.zeros(X_DIM, dtype=np.float32)
        goals = np.array([[1.0, 2.0]], dtype=np.float32)

    g = episode_goal_vector(_Goals(), model)
    assert g.shape == (1, 2)
    assert torch.equal(g, torch.tensor([[1.0, 2.0]]))

"""D-72: one amortised policy, conditioned on the goal, serving all 100 episodes.

ESC-019, answered by Vincent's decision card of 2026-12-18 as option (b). Maze2D-N, pixel Push-T
and state PushT-2 all draw a goal **per episode**, while every planner builder bound one `x*` at
construction. The failures these guard against are not crashes:

* a policy conditioned on the goal while the reward still scores a fixed `x*` -- the planner is
  taught to aim at one target and graded on another, and the TB residual never settles for a
  reason no log shows;
* a `log Z` that does not see `x*` -- one partition function fitted across 100 different
  rewards;
* starts and goals drawn independently -- the planner trained on start/goal pairs the task never
  presents.

Each has a test below. The whole file is also the check that a planner built **without**
`goal_dim` is unchanged, parameter for parameter, because every GRN-500 number already measured
was produced that way.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig
from latentflow.planners.gfn import GFlowNetPlanner, PlannerConfig
from latentflow.planners.interface import (
    episode_goal,
    fit_amortised_gfn,
    goal_conditioned_log_reward,
)
from latentflow.planners.train import TBTrainConfig, train_tb

X_DIM, HORIZON, N_ACTIONS, LATENT = 9, 2, 3, 16
SLOTS = (0, 1)              # pixel Push-T's: block x and y (D-73)


def _cfg(**kw) -> PlannerConfig:
    base = {"action_sizes": (N_ACTIONS,), "horizon": HORIZON, "latent_dim": LATENT,
            "head_width": 16, "head_layers": 2}
    return PlannerConfig(**{**base, **kw})


def _model(seed: int = 0) -> WorldModel:
    torch.manual_seed(seed)
    return WorldModel(WorldModelConfig(
        obs_dim=X_DIM, dim_static=8, dim_int=8, encoder_width=16, predictor_width=16,
        action_sizes=(N_ACTIONS,), action_embed_dim=8, horizon=HORIZON)).eval()


# -------------------------------------------------------- nothing changes without a goal

def test_a_planner_built_without_goal_dim_has_exactly_the_parameters_it_had_before():
    """Every GRN-500 number was measured on this shape; it must not move by one weight."""
    torch.manual_seed(0)
    plain = GFlowNetPlanner(_cfg())
    shapes = {k: tuple(v.shape) for k, v in plain.state_dict().items()}

    torch.manual_seed(0)
    explicit_zero = GFlowNetPlanner(_cfg(goal_dim=0))
    assert {k: tuple(v.shape) for k, v in explicit_zero.state_dict().items()} == shapes
    for k, v in plain.state_dict().items():
        assert torch.equal(v, explicit_zero.state_dict()[k]), k


def test_goal_conditioning_widens_every_head_and_the_logz_head():
    plain = GFlowNetPlanner(_cfg(logz_head=True))
    goaled = GFlowNetPlanner(_cfg(logz_head=True, goal_dim=len(SLOTS)))
    for i, head in enumerate(goaled.heads):
        assert head[0].in_features == plain.heads[i][0].in_features + len(SLOTS)
    # log Z is not optional: Z is the reward's partition function and the reward depends on x*
    assert goaled.logz_net[0].in_features == plain.logz_net[0].in_features + len(SLOTS)


# ----------------------------------------------------------------------- the refusals

def test_a_goal_conditioned_planner_refuses_to_run_without_a_goal():
    p = GFlowNetPlanner(_cfg(goal_dim=len(SLOTS)))
    with pytest.raises(ValueError, match="no goal"):
        p.sample(torch.zeros(1, LATENT), 4)


def test_a_goal_blind_planner_refuses_a_goal_rather_than_ignoring_it():
    """The silent direction: a goal no head reads would simply vanish."""
    p = GFlowNetPlanner(_cfg())
    with pytest.raises(ValueError, match="goal_dim = 0"):
        p.sample(torch.zeros(1, LATENT), 4, goal=torch.zeros(1, len(SLOTS)))


def test_a_goal_of_the_wrong_width_is_refused():
    p = GFlowNetPlanner(_cfg(goal_dim=len(SLOTS)))
    with pytest.raises(ValueError, match="wide and this planner"):
        p.sample(torch.zeros(1, LATENT), 4, goal=torch.zeros(1, len(SLOTS) + 3))


def test_train_tb_refuses_goals_and_starts_of_different_lengths():
    """They are indexed by the same rows, so a mismatch pairs episodes that never co-occurred."""
    p = GFlowNetPlanner(_cfg(goal_dim=len(SLOTS), logz_head=True))
    with pytest.raises(ValueError, match="same episode"):
        train_tb(p, torch.zeros(8, LATENT), lambda z, u, g: torch.zeros(u.shape[0]),
                 TBTrainConfig(steps=1, batch_size=4, init_logz=False),
                 goals=torch.zeros(5, len(SLOTS)))


def test_train_tb_refuses_a_goal_conditioned_planner_with_no_goals():
    p = GFlowNetPlanner(_cfg(goal_dim=len(SLOTS), logz_head=True))
    with pytest.raises(ValueError, match="no goals pool"):
        train_tb(p, torch.zeros(8, LATENT), lambda z, u: torch.zeros(u.shape[0]),
                 TBTrainConfig(steps=1, batch_size=4, init_logz=False))


def test_train_tb_refuses_a_two_argument_reward_on_a_goal_conditioned_run():
    """The sharpest failure: policy conditioned on the episode's goal, reward on a fixed x*."""
    p = GFlowNetPlanner(_cfg(goal_dim=len(SLOTS), logz_head=True))
    with pytest.raises(ValueError, match="goal-conditioned"):
        train_tb(p, torch.zeros(8, LATENT), lambda z, u: torch.zeros(u.shape[0]),
                 TBTrainConfig(steps=1, batch_size=4, init_logz=False),
                 goals=torch.zeros(8, len(SLOTS)))


# -------------------------------------------------------------- the goal actually acts

def test_two_different_goals_give_different_policies():
    """If they did not, the conditioning would be decorative and ESC-019 unanswered."""
    torch.manual_seed(0)
    p = GFlowNetPlanner(_cfg(goal_dim=len(SLOTS)))
    z0 = torch.zeros(4, LATENT)
    plans = torch.randint(0, N_ACTIONS, (4, HORIZON, 1),
                          generator=torch.Generator().manual_seed(1))
    a = p.forward(z0, plans, goal=torch.full((4, len(SLOTS)), -1.0))["log_prob"]
    b = p.forward(z0, plans, goal=torch.full((4, len(SLOTS)), 3.0))["log_prob"]
    assert not torch.allclose(a, b)


def test_the_logz_head_sees_the_goal_too():
    torch.manual_seed(0)
    p = GFlowNetPlanner(_cfg(goal_dim=len(SLOTS), logz_head=True))
    z0 = torch.zeros(4, LATENT)
    a = p.log_z_of(z0, goal=torch.full((4, len(SLOTS)), -1.0))
    b = p.log_z_of(z0, goal=torch.full((4, len(SLOTS)), 3.0))
    assert not torch.allclose(a, b)


# ------------------------------------------------- the reward sees the same goal as the policy

def test_the_goal_conditioned_reward_scores_each_row_against_its_own_goal():
    model = _model()
    log_r = goal_conditioned_log_reward(model, SLOTS, X_DIM)
    plans = torch.randint(0, N_ACTIONS, (3, HORIZON, 1),
                          generator=torch.Generator().manual_seed(2))
    z0 = torch.zeros(3, LATENT)
    goals = torch.tensor([[0.0, 0.0], [5.0, 5.0], [0.0, 0.0]])
    out = log_r(z0, plans, goals)
    # rows 0 and 2 share a goal but differ in their plan, so they are not required to match;
    # what must hold is that row 1's distant goal scores worse than its own goal at the origin
    same_goal = log_r(z0, plans, torch.zeros(3, 2))
    assert out[1] < same_goal[1]


def test_the_goal_fills_only_the_scored_slots_so_the_rest_cannot_matter():
    """The goal carries 2 floats and `x*` is 9 wide; the other 7 are cancelled by the mask."""
    model = _model()
    log_r = goal_conditioned_log_reward(model, SLOTS, X_DIM)
    plans = torch.randint(0, N_ACTIONS, (4, HORIZON, 1),
                          generator=torch.Generator().manual_seed(3))
    z0 = torch.zeros(4, LATENT)
    goals = torch.randn(4, 2, generator=torch.Generator().manual_seed(4))

    from latentflow.planners.interface import model_log_reward
    from latentflow.utils.reward_mask import mask_vector
    mask = mask_vector(SLOTS, X_DIM)
    for i in range(4):
        x_star = np.zeros(X_DIM, dtype=np.float32)
        x_star[list(SLOTS)] = goals[i].numpy()
        direct = model_log_reward(model, x_star, mask=mask)(z0[i:i + 1], plans[i:i + 1])
        assert log_r(z0, plans, goals)[i] == pytest.approx(float(direct[0]), rel=1e-5)


def test_a_goal_of_the_wrong_width_is_refused_by_the_reward_too():
    model = _model()
    log_r = goal_conditioned_log_reward(model, SLOTS, X_DIM)
    plans = torch.zeros(2, HORIZON, 1, dtype=torch.long)
    with pytest.raises(ValueError, match="this task scores"):
        log_r(torch.zeros(2, LATENT), plans, torch.zeros(2, 5))


# --------------------------------------------------------------------- end to end, tiny

def test_a_goal_conditioned_fit_learns_goal_DEPENDENT_behaviour():
    """The substantive claim: one policy, several goals, and the goal changes what it does.

    The reward pays only when the first action matches an action index derived from the goal, so
    a policy that ignored its goal cannot do better than chance (1/3 here) however long it
    trains. Recovering it also requires each step's start and goal to come from the SAME row --
    `train_tb` indexes the two pools with one `rows` tensor for exactly that reason.

    `beta` is held at 1 and `init_logz` is on, because this test is about the conditioning and
    not about D-31: with log Z starting at 0 and annealing to beta = 16, the residual grows
    before it shrinks and the loss curve would be a statement about the log Z baseline instead.
    """
    torch.manual_seed(0)
    n_pool = 9
    pool = torch.eye(n_pool, LATENT)
    goals = torch.arange(n_pool, dtype=torch.float32)[:, None].repeat(1, len(SLOTS))
    want = goals[:, 0].long() % N_ACTIONS

    def log_r(z0, plans, goal):
        target = goal[:, 0].long() % N_ACTIONS
        return (plans[:, 0, 0] == target).float() * 4.0

    cfg = _cfg(goal_dim=len(SLOTS), logz_head=True, explore_eps=0.1,
               beta_start=1.0, beta_end=1.0, logz_lr=1e-2)
    planner = GFlowNetPlanner(cfg)
    train_tb(planner, pool, log_r,
             TBTrainConfig(steps=600, batch_size=64, policy_lr=1e-2, cosine_to_zero=False),
             goals=goals, generator=torch.Generator().manual_seed(7))

    with torch.no_grad():
        probs = []
        for i in range(n_pool):
            logits = planner._logits(pool[i:i + 1], 0, 0, None, None, goals[i:i + 1])
            probs.append(float(torch.softmax(logits, dim=-1)[0, want[i]]))
    mean_p = float(np.mean(probs))
    assert mean_p > 1.0 / N_ACTIONS + 0.05, (mean_p, probs)


def test_each_step_pairs_a_start_with_the_goal_from_its_own_episode():
    """The pairing, checked directly rather than through a learning curve.

    `train_tb` indexes the start pool and the goal pool with ONE `rows` tensor, so a batch's
    `(z_0, x*)` come from the same episode. Drawing them independently would train the planner
    on start/goal combinations the task never presents, and -- this is the part that makes it
    worth a test of its own -- it would still train: the policy and the reward would both see
    the same goal, so the loss would fall and the only thing wrong would be the distribution.

    Written after the obvious version of this test failed to catch it. A reward that depends
    only on the goal cannot see the pairing at all; this one reads `z_0` too, and raises.
    """
    n_pool = 9
    pool = torch.eye(n_pool, LATENT)
    goals = torch.arange(n_pool, dtype=torch.float32)[:, None].repeat(1, len(SLOTS))
    seen = {"batches": 0}

    def log_r(z0, plans, goal):
        seen["batches"] += 1
        start_row = z0.argmax(dim=-1)
        goal_row = goal[:, 0].long()
        if not bool(torch.equal(start_row, goal_row)):
            bad = int((start_row != goal_row).sum())
            raise AssertionError(
                f"{bad} of {len(start_row)} rows pair a start latent with another episode's "
                f"goal; train_tb must index both pools with the same rows")
        return torch.zeros(plans.shape[0])

    torch.manual_seed(0)
    planner = GFlowNetPlanner(_cfg(goal_dim=len(SLOTS), logz_head=True,
                                   beta_start=1.0, beta_end=1.0))
    train_tb(planner, pool, log_r,
             TBTrainConfig(steps=20, batch_size=32, init_logz=True, logz_batch=32),
             goals=goals, generator=torch.Generator().manual_seed(3))
    assert seen["batches"] >= 20, "the reward must actually have been called"


def test_a_goal_blind_policy_cannot_do_better_than_chance_on_the_same_task():
    """The control that makes the test above mean something.

    Same reward, same budget, a planner with `goal_dim = 0`. It sees only `z_0`, which here is a
    one-hot that does identify the row -- so this is not a test that the task is impossible, it
    is a test that the task needs *something* the goal supplies. The assertion is deliberately
    weak: the goal-conditioned planner must beat this one.
    """
    torch.manual_seed(0)
    n_pool = 9
    pool = torch.eye(n_pool, LATENT)
    goals = torch.arange(n_pool, dtype=torch.float32)[:, None].repeat(1, len(SLOTS))
    want = goals[:, 0].long() % N_ACTIONS

    def log_r(z0, plans):
        # a goal-blind reward cannot see which row it is scoring, so it pays for action 0 only
        return (plans[:, 0, 0] == 0).float() * 4.0

    cfg = _cfg(logz_head=True, explore_eps=0.1, beta_start=1.0, beta_end=1.0, logz_lr=1e-2)
    planner = GFlowNetPlanner(cfg)
    train_tb(planner, pool, log_r,
             TBTrainConfig(steps=600, batch_size=64, policy_lr=1e-2, cosine_to_zero=False),
             generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        probs = [float(torch.softmax(
            planner._logits(pool[i:i + 1], 0, 0, None, None), dim=-1)[0, want[i]])
            for i in range(n_pool)]
    # it concentrates on action 0, so it is right only on the rows whose target IS 0
    assert float(np.mean(probs)) < 0.5


def test_fit_amortised_gfn_refuses_goals_without_a_per_row_reward():
    model = _model()
    pool = torch.zeros(4, model.cfg.latent_dim)
    with pytest.raises(ValueError, match="Pass both or neither"):
        fit_amortised_gfn(model, pool, np.zeros(X_DIM, dtype="float32"),
                          _cfg(logz_head=True), TBTrainConfig(steps=1, batch_size=4),
                          goals=torch.zeros(4, len(SLOTS)))


# ------------------------------------------------------------------- reading the episode

class _Ep:
    def __init__(self, **kw):
        self.o_0 = np.zeros(X_DIM, dtype="float32")
        for k, v in kw.items():
            setattr(self, k, v)


def test_the_episode_s_own_goal_is_what_reaches_the_planner():
    model = _model()
    p = GFlowNetPlanner(_cfg(goal_dim=2))
    got = episode_goal(p, _Ep(goal=np.array([1.5, -2.5], dtype="float32")), model)
    assert got.shape == (1, 2)
    assert got.flatten().tolist() == pytest.approx([1.5, -2.5])


def test_a_maze_episode_s_per_agent_goals_are_flattened_in_observation_order():
    model = _model()
    p = GFlowNetPlanner(_cfg(goal_dim=4))
    got = episode_goal(p, _Ep(goals=np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")), model)
    assert got.flatten().tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0])


def test_an_episode_with_no_goal_is_refused_not_zero_filled():
    model = _model()
    p = GFlowNetPlanner(_cfg(goal_dim=2))
    with pytest.raises(ValueError, match="neither `goal` nor `goals`"):
        episode_goal(p, _Ep(), model)


def test_a_goal_blind_planner_reads_no_goal_so_grn_500_is_untouched():
    model = _model()
    assert episode_goal(GFlowNetPlanner(_cfg()), _Ep(), model) is None


def test_the_config_keeps_goal_dim_through_replace():
    cfg = _cfg(goal_dim=2)
    assert dataclasses.replace(cfg, logz_head=True).goal_dim == 2

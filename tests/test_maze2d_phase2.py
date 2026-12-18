"""Maze2D-N's phase 2: the joins between the episodes, the goals and the planners.

The mask itself is `tests/test_reward_mask.py`'s and the config object is
`tests/test_maze2d_run.py`'s. What is new here is the wiring instruction 034 §6.3 asks for, and
the two joins in it that a wrong answer would not announce:

* an episode's goal must be flattened in the SAME order the observation stacks the positions, or
  every agent is steered to another agent's goal and the only symptom is a low success rate;
* a plan must come back `(horizon, n_agents)`, which `evaluate_maze` refuses rather than pads.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from latentflow.envs.maze2d import HORIZON, Maze, MazeConfig, MazeState, log_reward
from latentflow.eval.maze2d import evaluate_maze, make_maze_episodes, maze_config_from
from latentflow.models.world_model import WorldModel, WorldModelConfig
from latentflow.planners.cem import CEMConfig
from latentflow.planners.gfn import GFlowNetPlanner, PlannerConfig
from latentflow.planners.interface import (
    cem_plan_fn,
    episode_goal_vector,
    gfn_plan_fn,
    goal_conditioned_log_reward,
    shoot_plan_fn,
)
from latentflow.planners.shoot import ShootingConfig
from latentflow.utils.reward_mask import reward_slots
from latentflow.utils.task_dims import task_dims

N = 2
TASK = {"name": "maze2d", "n_agents": N, "horizon": HORIZON, "goal_tolerance": 1.0}


def _episodes(n=4, n_agents=N):
    cfg = maze_config_from({**TASK, "n_agents": n_agents})
    return make_maze_episodes(Maze(), cfg, eval_seed=7, n_episodes=n), cfg


def _model(n_agents=N, horizon=4):
    return WorldModel(WorldModelConfig(obs_dim=4 * n_agents, action_sizes=(5,) * n_agents,
                                       horizon=horizon, dim_static=4, dim_int=4,
                                       encoder_width=16, predictor_width=16))


# --------------------------------------------------------------- the observation the planner reads
def test_the_episode_s_observation_is_the_state_s_own_flat():
    """`o_0` is `MazeState.flat()`, the function `scripts/gen_maze_data.py` wrote every training
    `o_0` with. Assembling `[pos, vel]` in the run path instead would be a second concatenation
    that could order the two halves differently from the ones the encoder trained on."""
    eps, _ = _episodes()
    for ep in eps:
        assert np.array_equal(ep.o_0, ep.state.flat())


def test_the_observation_is_as_wide_as_task_dims_says():
    for n_agents in (1, 2, 3):
        eps, _ = _episodes(n=2, n_agents=n_agents)
        assert eps[0].o_0.shape == (task_dims({"task": {**TASK, "n_agents": n_agents}}).obs_dim,)
        assert eps[0].o_0.shape == (4 * n_agents,)


def test_two_episodes_do_not_share_an_observation():
    eps, _ = _episodes()
    assert not np.array_equal(eps[0].o_0, eps[1].o_0)


# ------------------------------------------------------------------------- the ordering join
def test_the_goal_is_flattened_in_the_order_the_observation_stacks_the_positions():
    """The join that a wrong answer would not announce.

    Build an episode whose goals ARE the start positions. The goal vector the planner is handed
    must then equal the position half of the observation exactly. If `goals` were flattened
    column-major -- all the x's then all the y's -- this still has the right width and the right
    multiset of numbers, and every agent is sent to another agent's goal.
    """
    eps, _ = _episodes(n=1, n_agents=3)
    ep = eps[0]
    ep.goals = np.asarray(ep.state.pos, dtype=float).copy()
    g = episode_goal_vector(ep, _model(n_agents=3)).cpu().numpy().reshape(-1)
    slots = reward_slots({**TASK, "n_agents": 3})
    assert g.shape == (len(slots),) == (6,)
    np.testing.assert_allclose(g, ep.o_0[list(slots)], rtol=0, atol=1e-6)
    # and the reward agrees that this is the goal already reached
    assert log_reward(ep.state, ep.goals) == pytest.approx(0.0, abs=1e-9)


def test_a_column_major_flattening_would_be_a_different_vector():
    """The test above is only worth having if the wrong order is actually a different vector."""
    pos = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    assert not np.array_equal(pos.reshape(-1), pos.T.reshape(-1))


def test_the_dataset_pairs_each_goal_with_the_observation_it_was_generated_beside():
    """`MazeEndPointDataset` sorts o0, goals and episode_index by episode_index with one stable
    permutation, which is what makes `goals[i]` the goal of the episode `o0[i]` starts. Phase 2's
    pool relies on it: `train_tb` checks the row counts but cannot check the pairing."""
    from latentflow.data.maze import MazeEndPointDataset

    n = 6
    idx = np.array([5, 0, 3, 1, 4, 2])
    o0 = np.stack([np.full(4 * N, float(i)) for i in idx])
    goals = np.stack([np.full(2 * N, float(i)) for i in idx])
    d = MazeEndPointDataset(o0=o0, plans=np.zeros((n, HORIZON, N), dtype=int), oT=o0, goals=goals,
                            episode_index=idx, n_agents=N)
    for i in range(n):
        assert float(d.o0[i][0]) == float(d.goals[i][0]) == float(d.episode_index[i])


# ------------------------------------------------------------------------- the plan's shape
@pytest.mark.parametrize("n_agents", [1, 2, 3])
def test_every_planner_family_returns_a_plan_of_the_shape_the_evaluator_requires(n_agents):
    horizon = 4
    model = _model(n_agents=n_agents, horizon=horizon)
    slots = reward_slots({**TASK, "n_agents": n_agents})
    glr = goal_conditioned_log_reward(model, slots, model.cfg.x_dim,
                                      device=torch.device("cpu"))
    x_star = np.zeros(model.cfg.x_dim, dtype=np.float32)
    sizes = (5,) * n_agents

    class Ep:
        o_0 = np.zeros(4 * n_agents, dtype=np.float32)
        goals = np.zeros((n_agents, 2))
        index = 0

    planner = GFlowNetPlanner(PlannerConfig(action_sizes=sizes, horizon=horizon,
                                            latent_dim=model.cfg.dim_static + model.cfg.dim_int,
                                            goal_dim=len(slots)))
    builders = {
        "lf_gfn": gfn_plan_fn(planner, model, x_star, rule="S",
                             generator=torch.Generator().manual_seed(0), goal_log_r=glr),
        "lf_cem": cem_plan_fn(model, x_star,
                              CEMConfig(horizon=horizon, n_agents=n_agents, action_sizes=sizes,
                                        population=8, iterations=2),
                              generator=torch.Generator().manual_seed(0), goal_log_r=glr),
        "lf_shoot": shoot_plan_fn(model, x_star,
                                  ShootingConfig(horizon=horizon, n_agents=n_agents,
                                                 action_sizes=sizes, n_shoots=8),
                                  generator=torch.Generator().manual_seed(0), goal_log_r=glr),
    }
    for name, fn in builders.items():
        plan = np.asarray(fn(Ep()))
        assert plan.shape == (horizon, n_agents), f"{name} returned {plan.shape}"
        assert plan.min() >= 0 and plan.max() < 5, f"{name} left the action table"


def test_the_evaluator_refuses_a_plan_of_the_wrong_agent_count():
    """Not padded: a plan short an agent, scored against a full reference, reads as a worse
    planner rather than as the bug it is."""
    eps, cfg = _episodes(n=1)
    with pytest.raises(ValueError, match="not the task's"):
        evaluate_maze(eps, lambda ep: np.zeros((cfg.horizon, 1), dtype=int), Maze(), cfg)


def test_the_evaluator_takes_a_maze_episode_with_no_adapter():
    """Pixel Push-T needs `_PixelPlannerEpisode` because its episodes render on demand. A
    `MazeEpisode` already carries both things a plan builder reads, so the run path hands the
    episode straight to `plan_fn`; this pins that it really does."""
    eps, cfg = _episodes(n=2)
    seen = []

    def plan_fn(ep):
        seen.append((np.asarray(ep.o_0).copy(), np.asarray(ep.goals).copy()))
        return np.zeros((cfg.horizon, cfg.n_agents), dtype=int)

    out = evaluate_maze(eps, plan_fn, Maze(), cfg)
    assert len(seen) == 2 and out["success"].shape == (2,)
    assert seen[0][0].shape == (4 * N,) and seen[0][1].shape == (N, 2)


# ------------------------------------------------------------------------- the goal reaches it
def test_two_goals_give_the_maze_planner_two_different_plans():
    """D-72 on this task. Reseeded per call, so the plan can differ only by the goal: a shared
    generator made the pixel version of this test pass under a sabotage that cut the goal out."""
    horizon, n_agents = 4, N
    model = _model(horizon=horizon)
    slots = reward_slots(TASK)
    glr = goal_conditioned_log_reward(model, slots, model.cfg.x_dim, device=torch.device("cpu"))
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(5,) * n_agents, horizon=horizon,
                                            latent_dim=model.cfg.dim_static + model.cfg.dim_int,
                                            goal_dim=len(slots)))

    def plan_for(goal):
        class Ep:
            o_0 = np.zeros(4 * n_agents, dtype=np.float32)
            goals = np.asarray(goal, dtype=float)
            index = 0
        fn = cem_plan_fn(model, np.zeros(model.cfg.x_dim, dtype=np.float32),
                         CEMConfig(horizon=horizon, n_agents=n_agents,
                                   action_sizes=(5,) * n_agents, population=32, iterations=3),
                         generator=torch.Generator().manual_seed(0), goal_log_r=glr)
        return np.asarray(fn(Ep()))

    far = plan_for([[-9.0, -9.0], [-9.0, -9.0]])
    near = plan_for([[9.0, 9.0], [9.0, 9.0]])
    assert not np.array_equal(far, near)
    _ = planner  # the amortised planner's goal route is tests/test_goal_conditioning.py's


def test_a_goal_of_the_wrong_width_is_refused_by_the_reward():
    model = _model()
    glr = goal_conditioned_log_reward(model, reward_slots(TASK), model.cfg.x_dim,
                                      device=torch.device("cpu"))
    z = torch.zeros(1, model.cfg.dim_static + model.cfg.dim_int)
    plans = torch.zeros(1, 4, N, dtype=torch.long)
    with pytest.raises(ValueError):
        glr(z, plans, torch.zeros(1, 2 * N + 1))


def test_the_scored_slots_are_the_position_half_at_every_agent_count():
    for n_agents in (1, 2, 3, 4, 6, 8):
        slots = reward_slots({**TASK, "n_agents": n_agents})
        assert slots == tuple(range(2 * n_agents))
        # the velocity half is NOT scored, and there are exactly as many unscored slots
        assert len(slots) == task_dims({"task": {**TASK, "n_agents": n_agents}}).obs_dim // 2


def test_an_episode_s_goal_is_two_floats_per_agent():
    eps, _ = _episodes(n=3, n_agents=4)
    for ep in eps:
        assert np.asarray(ep.goals).shape == (4, 2)
        assert ep.n_agents == 4


def test_the_state_s_flat_puts_positions_first():
    """The assumption `reward_slots` records in its own comment, checked against the class."""
    pos = np.array([[1.0, 2.0], [3.0, 4.0]])
    vel = np.array([[5.0, 6.0], [7.0, 8.0]])
    flat = MazeState(pos=pos, vel=vel, collided=False, steps=0).flat()
    np.testing.assert_allclose(flat, [1, 2, 3, 4, 5, 6, 7, 8])
    assert np.array_equal(flat[:4], pos.reshape(-1))


def test_the_maze_config_the_run_path_uses_comes_from_the_task_block():
    cfg = maze_config_from(TASK)
    assert isinstance(cfg, MazeConfig)
    assert cfg.n_agents == N and cfg.horizon == HORIZON and cfg.goal_tolerance == 1.0

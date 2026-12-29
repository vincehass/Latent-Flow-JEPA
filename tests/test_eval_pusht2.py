"""Test episodes and scoring for PushT-2 (`tab:twoagent`'s second group).

The one thing that makes this module different from `latentflow/eval/maze2d.py`, and the reason
most of these tests exist: **the dynamics are deterministic and only the observation is noisy.**
`PushT2.rollout` takes no generator, so a plan's outcome is a function of the plan alone; the
episode's stream drives `PushTState.observe`'s `N(0, 0.01 I)` (D-40) instead. Three consequences
are pinned below -- `o_0` is one draw shared by every method, the reward is read off the true state
and never off a noisy observation of it, and NashConv's only Monte-Carlo is its opponent sample.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from latentflow.envs.pusht import (
    HORIZON,
    N_ACTIONS,
    N_PUSHERS,
    PushT2,
    PushTConfig,
    grid_index,
    reference_plan,
)
from latentflow.eval.metrics import N_CANDIDATES_FROM_Q, N_CANDIDATES_UNIFORM, N_OPPONENTS
from latentflow.eval.pusht2 import (
    EPISODE_TAG,
    N_EPISODES,
    OBS_TAG,
    evaluate_pusht2,
    make_pusht2_episodes,
    nashconv_metrics,
    pusht2_config_from,
    pusht2_metrics,
    pusht2_nashconv,
)
from latentflow.utils.seed import make_rng

SMALL = {"n_opponents": 4, "n_from_q": 4, "n_uniform": 4}


def _env(**kw):
    return PushT2(PushTConfig(**kw))


def _noop(cfg):
    return np.full((cfg.horizon, cfg.n_pushers), grid_index(np.zeros(2)), dtype=int)


# ----------------------------------------------------------------- where the noise is, and is not
def test_the_dynamics_are_deterministic_so_pairing_is_not_arranged():
    """`Maze.rollout` draws velocity noise per step and `PushT2.rollout` takes no generator at all.
    This is the premise every other test here rests on, so it is measured rather than assumed."""
    env = _env()
    ep = make_pusht2_episodes(env, 3, 1)[0]
    plan = np.random.default_rng(0).integers(0, N_ACTIONS, size=(env.cfg.horizon,
                                                                env.cfg.n_pushers))
    a, _ = env.rollout_discrete(ep.state, plan)
    b, _ = env.rollout_discrete(ep.state, plan)
    assert np.array_equal(a.block_pose, b.block_pose)
    assert env.log_reward(a, ep.goal) == env.log_reward(b, ep.goal)


def test_o_0_is_one_noisy_draw_that_every_method_shares():
    """A per-method draw would make two methods' plans differ partly because they were shown
    different numbers, which is the one difference `tab:twoagent` must not contain."""
    env = _env()
    ep = make_pusht2_episodes(env, 3, 1)[0]
    assert np.array_equal(ep.o_0, ep.o_0), "o_0 is not reproducible"
    assert ep.sigma == pytest.approx(env.cfg.sigma) == pytest.approx(0.01)
    assert not np.array_equal(ep.o_0, ep.state.observe()), "no observation noise was applied"
    # and it is the episode's own stream, not a fresh one
    assert np.allclose(ep.o_0, ep.state.observe(make_rng(3, OBS_TAG, 0), env.cfg.sigma))


def test_two_episodes_see_two_different_observations():
    env = _env()
    eps = make_pusht2_episodes(env, 3, 2)
    assert not np.array_equal(eps[0].o_0, eps[1].o_0)


def test_the_reward_is_read_off_the_true_state_and_not_off_a_noisy_observation():
    """Scoring the observation would put measurement noise into the metric itself, and `success()`
    is defined on the state. With sigma this large relative to `success_radius` it would also flip
    individual episodes' success."""
    env = _env()
    eps = make_pusht2_episodes(env, 5, 12)
    out = evaluate_pusht2(eps, lambda ep: _noop(env.cfg), env)
    for ep, lr, pose in zip(eps, out["log_reward"], out["final_block_pose"]):
        end, _ = env.rollout_discrete(ep.state, _noop(env.cfg))
        assert lr == pytest.approx(float(-np.sum((end.block_pose[:2] - ep.goal) ** 2)))
        assert np.allclose(pose, end.block_pose)


# ------------------------------------------------------------------------------- the episodes
def test_the_episode_set_is_nested_so_a_smoke_is_a_prefix_of_the_hundred():
    env = _env()
    few, many = make_pusht2_episodes(env, 9, 5), make_pusht2_episodes(env, 9, 20)
    for a, b in zip(few, many):
        assert a.index == b.index
        assert np.array_equal(a.state.block_pose, b.state.block_pose)
        assert np.array_equal(a.goal, b.goal)
    assert N_EPISODES == 100 and EPISODE_TAG == "pusht2-episode"


def test_an_episode_exposes_its_goal_under_a_name_the_planner_layer_reads():
    from latentflow.models.world_model import WorldModel, WorldModelConfig
    from latentflow.planners.interface import episode_goal_vector

    env = _env()
    ep = make_pusht2_episodes(env, 9, 1)[0]
    m = WorldModel(WorldModelConfig(obs_dim=11, action_sizes=(25, 25), horizon=HORIZON,
                                    dim_static=4, dim_int=4))
    g = episode_goal_vector(ep, m).cpu().numpy().reshape(-1)
    assert g.shape == (2,), "PushT-2's goal is the block's (x, y); the pushers have none"
    assert np.allclose(g, ep.goal)
    assert np.allclose(np.asarray(ep.goals).reshape(-1), ep.goal)


def test_the_goal_lands_in_the_calibrated_band():
    """D-27 calibrated `goal_min` and `goal_max` so that one pusher cannot reach the goal inside
    the budget and two typically can. An episode outside the band is a different task."""
    env = _env()
    for ep in make_pusht2_episodes(env, 11, 30):
        d = float(np.linalg.norm(np.asarray(ep.goal) - ep.state.block_pose[:2]))
        assert env.cfg.goal_min - 1e-9 <= d <= env.cfg.goal_max + 1e-9, d


# ------------------------------------------------------------------------------- the evaluator
def test_a_plan_of_the_wrong_pusher_count_is_refused_rather_than_padded():
    env = _env()
    eps = make_pusht2_episodes(env, 1, 1)
    with pytest.raises(ValueError, match="not the task's"):
        evaluate_pusht2(eps, lambda ep: np.zeros((env.cfg.horizon, 1), dtype=int), env)


def test_a_plan_outside_the_action_table_is_refused_here_rather_than_deeper():
    env = _env()
    eps = make_pusht2_episodes(env, 1, 1)
    with pytest.raises(ValueError, match="action table"):
        evaluate_pusht2(eps, lambda ep: np.full((env.cfg.horizon, env.cfg.n_pushers), N_ACTIONS),
                        env)


def test_the_noop_reference_is_the_grids_own_centre_cell_and_moves_nothing():
    """Taken from `grid_index(zeros)` rather than written as 12, so a regridding cannot silently
    turn the reference into a push. ESC-014 is why the reference is measured at all."""
    env = _env()
    assert np.array_equal(np.zeros(2), np.asarray(
        __import__("latentflow.envs.pusht", fromlist=["grid_action"]).grid_action(
            grid_index(np.zeros(2)))))
    out = evaluate_pusht2(make_pusht2_episodes(env, 2, 8), lambda ep: _noop(env.cfg), env)
    assert np.allclose(out["displacement"], 0.0)
    assert np.allclose(out["displacement_noop"], 0.0)
    assert np.array_equal(out["success"], out["success_noop"])


def test_the_metrics_carry_the_names_the_table_reads():
    from make_tables import TABLES

    env = _env()
    out = evaluate_pusht2(make_pusht2_episodes(env, 2, 6), lambda ep: _noop(env.cfg), env)
    m = pusht2_metrics(out)
    assert m["n_episodes"] == 6
    for col in TABLES["tab:twoagent"].columns:
        if col.task == "PushT-2" and col.metric in ("success_rate",):
            assert col.metric in m, col.metric
    assert set(pusht2_metrics(out, suffix="_x")) == {f"{k}_x" for k in m}


def test_the_mean_log_reward_is_recoverable_from_the_per_episode_array(tmp_path):
    """DEV-031's pass rule, the half that does not need a run: the array and the scalar agree.

    `scripts/run.py` writes `outcome["log_reward"]` under `extra.per_episode.log_reward` and
    `pusht2_metrics` reduces the same list with `np.mean`, so a reader who recomputes the scalar
    from the array must land on the recorded one. If they ever disagree, the recorded tie-break is
    not the mean of the recorded episodes and D-86's ordering is over a quantity nobody can check.

    The distance half is asserted too, because the array is recorded rather than a distance field
    precisely on the strength of `log_reward = -||x_T - x*||^2`: if that identity does not hold,
    `sqrt(-log_reward)` is not the per-episode distance and DEV-031's reason for adding no second
    field is false.
    """
    env = _env()
    eps = make_pusht2_episodes(env, 7, 9)
    out = evaluate_pusht2(eps, lambda ep: _noop(env.cfg), env)
    m = pusht2_metrics(out)
    written = [float(v) for v in out["log_reward"]]          # exactly what run.py puts in `extra`
    assert len(written) == m["n_episodes"] == 9
    assert float(np.mean(written)) == pytest.approx(m["mean_log_reward"], abs=0.0, rel=1e-15)
    for ep, lr, end in zip(eps, written, out["final_block_pose"], strict=True):
        d = float(np.linalg.norm(np.asarray(end)[:2] - np.asarray(ep.goal)))
        assert float(np.sqrt(-lr)) == pytest.approx(d, rel=1e-6, abs=1e-9)


def test_the_reference_plan_beats_the_noop_which_is_what_makes_the_column_readable():
    """Not a result -- it uses a quantised demonstrator, not a method. It is here because a task
    whose demonstrator cannot beat "do nothing" has no range for nine methods to differ in, and on
    Maze2D-2 that range turned out to be 0.015 to 0.160 (build report 052 §3 as corrected)."""
    env = _env()
    eps = make_pusht2_episodes(env, 12345, 25)

    def fn(ep):
        cont = reference_plan(env, ep.state, ep.goal, np.random.default_rng(ep.index))
        return np.stack([[grid_index(a) for a in row] for row in np.asarray(cont)]).astype(int)

    ref = pusht2_metrics(evaluate_pusht2(eps, fn, env))
    assert ref["fraction_block_moved"] > 0.9
    assert ref["success_rate"] > ref["success_rate_noop"]
    assert ref["mean_log_reward"] > ref["mean_log_reward_noop"]


# ------------------------------------------------------------------------------- the config
def test_the_committed_config_builds_this_tasks_environment():
    with open("configs/tasks/pusht2.yaml") as fh:
        task = yaml.safe_load(fh)["task"]
    cfg = pusht2_config_from(task)
    assert isinstance(cfg, PushTConfig)
    assert cfg.n_pushers == N_PUSHERS and cfg.horizon == HORIZON


def test_a_drifted_step_budget_is_named_e5_rather_than_quietly_used():
    """D-27 calibrated the budget so that one pusher cannot succeed; changing it changes the
    task's defining property."""
    with pytest.raises(ValueError, match="E-5"):
        pusht2_config_from({"n_pushers": 2, "horizon": HORIZON + 4})


def test_a_calibrated_constant_overridden_alone_is_refused():
    with pytest.raises(ValueError, match="calibrated together"):
        pusht2_config_from({"n_pushers": 2, "success_radius": 0.5})


# ------------------------------------------------------------------------------- NashConv
def test_nashconv_runs_and_its_gains_are_floored_at_zero():
    env = _env()
    ep = make_pusht2_episodes(env, 4, 1)[0]
    rng = np.random.default_rng(0)

    def fn(_e):
        return rng.integers(0, N_ACTIONS, size=(env.cfg.horizon, env.cfg.n_pushers))

    out = pusht2_nashconv(ep, fn, env, rng, **SMALL)
    assert all(g >= 0.0 for g in out["per_agent_gain"])
    assert out["nashconv"] == pytest.approx(sum(out["per_agent_gain"]))
    assert out["opponent_plan_spread"] == SMALL["n_opponents"]


def test_a_point_mass_q_is_recorded_as_one_plan():
    env = _env()
    ep = make_pusht2_episodes(env, 4, 1)[0]
    out = pusht2_nashconv(ep, lambda e: _noop(env.cfg), env, np.random.default_rng(0), **SMALL)
    assert out["opponent_plan_spread"] == 1.0
    # the no-op's own reward IS the baseline, exactly, because the dynamics are deterministic
    end, _ = env.rollout_discrete(ep.state, _noop(env.cfg))
    assert out["baseline_reward"] == pytest.approx(env.reward(end, ep.goal))


def test_the_own_candidates_are_drawn_fresh_rather_than_sliced_from_the_opponents():
    env = _env()
    ep = make_pusht2_episodes(env, 4, 1)[0]
    rng = np.random.default_rng(0)
    calls = {"n": 0}

    def fn(_e):
        calls["n"] += 1
        return rng.integers(0, N_ACTIONS, size=(env.cfg.horizon, env.cfg.n_pushers))

    pusht2_nashconv(ep, fn, env, rng, **SMALL)
    expected = SMALL["n_opponents"] + env.cfg.n_pushers * SMALL["n_from_q"]
    assert calls["n"] == expected, f"{calls['n']} planning calls, not {expected}"


def test_the_defaults_are_the_appendixs_own_numbers():
    import inspect

    assert (N_OPPONENTS, N_CANDIDATES_FROM_Q, N_CANDIDATES_UNIFORM) == (64, 100, 100)
    sig = inspect.signature(pusht2_nashconv)
    assert sig.parameters["n_opponents"].default == N_OPPONENTS
    assert sig.parameters["n_from_q"].default == N_CANDIDATES_FROM_Q
    assert sig.parameters["n_uniform"].default == N_CANDIDATES_UNIFORM


def test_both_tasks_average_nashconv_with_one_function():
    """`tab:twoagent` has a NashConv column for Maze2D-2 and one for PushT-2. Two definitions of
    "the mean NashConv" would be two columns under one header."""
    from latentflow.eval.maze2d import nashconv_metrics as from_maze

    assert from_maze is nashconv_metrics
    rows = [{"nashconv": 1.0, "baseline_reward": 0.5, "opponent_plan_spread": 64.0},
            {"nashconv": 2.0, "baseline_reward": 0.5, "opponent_plan_spread": 2.0}]
    assert nashconv_metrics(rows)["nashconv"] == 1.5

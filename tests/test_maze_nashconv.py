"""`tab:twoagent`'s NashConv column on Maze2D-N.

The estimator itself is `tests/test_metrics.py`'s, including its bias on the coordination game.
What is new here is the four task-specific pieces `maze_nashconv` supplies, each of which could
have gone another way and only one of which is right:

* `q` is what the method's own `plan_fn` induces;
* `q^i` is drawn FRESH, not sliced out of the opponent sample;
* the reward is scored in the TRUE environment under the episode's own noise, paired;
* it is `reward` and not `log_reward`, because a collision has no value in logs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from latentflow.envs.maze2d import (
    HORIZON,
    Maze,
    reward,
    rollout,
    sample_uniform_plan,
)
from latentflow.eval.maze2d import (
    make_maze_episodes,
    maze_config_from,
    maze_nashconv,
    nashconv_metrics,
)
from latentflow.eval.metrics import N_CANDIDATES_FROM_Q, N_CANDIDATES_UNIFORM, N_OPPONENTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

TASK = {"name": "maze2d", "n_agents": 2, "horizon": HORIZON, "goal_tolerance": 1.0}
# A reduced budget: the appendix's 64/100/100 is 25,664 true-environment rollouts an episode, and
# the protocol's own numbers are checked separately below rather than paid for in every test.
SMALL = {"n_opponents": 6, "n_from_q": 5, "n_uniform": 5}


def _setup(n=1, seed=7):
    cfg = maze_config_from(TASK)
    maze = Maze()
    return maze, cfg, make_maze_episodes(maze, cfg, eval_seed=seed, n_episodes=n)


def _sampler(cfg, rng):
    def fn(_ep):
        return sample_uniform_plan(rng, cfg.n_agents, cfg.horizon)
    return fn


def _point_mass(cfg, action=0):
    def fn(_ep):
        return np.full((cfg.horizon, cfg.n_agents), action, dtype=int)
    return fn


# ---------------------------------------------------------------------- what q is, and its spread
def test_a_sampling_method_gives_a_spread_opponent_sample():
    maze, cfg, eps = _setup()
    rng = np.random.default_rng(0)
    out = maze_nashconv(eps[0], _sampler(cfg, rng), maze, cfg, rng, **SMALL)
    assert out["opponent_plan_spread"] == SMALL["n_opponents"], "a uniform q repeated a plan"
    assert out["n_opponents"] == SMALL["n_opponents"]
    assert out["n_candidates"] == SMALL["n_from_q"] + SMALL["n_uniform"]


def test_a_point_mass_method_is_recorded_as_one_plan_rather_than_hidden():
    """NashConv 0 means two different things -- "no unilateral improvement" and "there was only one
    plan to deviate from". The spread is what tells them apart, so it is in the record."""
    maze, cfg, eps = _setup()
    out = maze_nashconv(eps[0], _point_mass(cfg), maze, cfg, np.random.default_rng(0), **SMALL)
    assert out["opponent_plan_spread"] == 1.0
    assert out["nashconv"] >= 0.0


def test_the_own_candidates_are_drawn_fresh_and_not_sliced_from_the_opponents():
    """Reusing one draw for both would correlate agent i's candidates with the opponents they are
    scored against, which inflates the best response for a centralised q exactly where the metric
    is meant to detect a coordination failure. Counted, because the shapes alone cannot show it."""
    maze, cfg, eps = _setup()
    calls = {"n": 0}
    rng = np.random.default_rng(0)
    inner = _sampler(cfg, rng)

    def counting(ep):
        calls["n"] += 1
        return inner(ep)

    maze_nashconv(eps[0], counting, maze, cfg, rng, **SMALL)
    expected = SMALL["n_opponents"] + cfg.n_agents * SMALL["n_from_q"]
    assert calls["n"] == expected, (
        f"{calls['n']} planning calls, not {expected}: the own candidates were not drawn fresh")


# ------------------------------------------------------------------------- the true reward
def test_the_reward_is_the_true_environment_under_the_episode_s_own_noise():
    """Paired: the baseline is reproducible from the episode and the plan alone, so a gain is a
    difference between plans and never between noise draws."""
    maze, cfg, eps = _setup()
    ep = eps[0]
    fixed = np.zeros((cfg.horizon, cfg.n_agents), dtype=int)
    a, _ = rollout(maze, ep.state, fixed, ep.exec_rng("exec"), cfg)
    b, _ = rollout(maze, ep.state, fixed, ep.exec_rng("exec"), cfg)
    assert reward(a, ep.goals) == reward(b, ep.goals)
    out = maze_nashconv(ep, _point_mass(cfg), maze, cfg, np.random.default_rng(0), **SMALL)
    assert out["baseline_reward"] == pytest.approx(reward(a, ep.goals))


def test_a_collision_enters_the_baseline_as_minus_one_not_as_a_log():
    """D-25: `reward` is exp(-||.||^2), or -1 for a collision. In log units a collision has no
    value at all and the mean would not exist, so `log_reward` is the wrong function here.

    The fixture must MOVE: the no-op plan never collides at any eval_seed, because stationary
    agents cannot reach each other's collision radius -- which is why the first version of this
    test, built on `_point_mass(cfg)` at action 0, asserted an empty list. Action 2 held constant
    collides on 6 of this seed's first 40 episodes, and the fixture asserts that rather than
    trusting it.
    """
    maze, cfg, eps = _setup(n=40, seed=2)
    plan = np.full((cfg.horizon, cfg.n_agents), 2, dtype=int)
    collided = [ep for ep in eps
                if rollout(maze, ep.state, plan, ep.exec_rng("exec"), cfg)[0].collided]
    assert len(collided) >= 3, f"the fixture must collide; got {len(collided)} of 40"
    out = maze_nashconv(collided[0], _point_mass(cfg, action=2), maze, cfg,
                        np.random.default_rng(0), **SMALL)
    assert out["baseline_reward"] == -1.0, "a colliding point-mass q must score exactly -1"
    # and a no-op q on the SAME episode does not collide, so the two branches are distinguishable
    quiet = maze_nashconv(collided[0], _point_mass(cfg, action=0), maze, cfg,
                          np.random.default_rng(0), **SMALL)
    assert quiet["baseline_reward"] > -1.0


def test_every_gain_is_floored_at_zero():
    maze, cfg, eps = _setup(n=3)
    rng = np.random.default_rng(1)
    for ep in eps:
        out = maze_nashconv(ep, _sampler(cfg, rng), maze, cfg, rng, **SMALL)
        assert all(g >= 0.0 for g in out["per_agent_gain"])
        assert out["nashconv"] == pytest.approx(sum(out["per_agent_gain"]))


def test_the_uniform_half_of_the_candidate_set_reaches_the_scorer():
    """Half of the appendix's 200 candidates are "uniformly random", and on a point-mass `q` they
    are the ONLY source of a positive gain: every candidate from `q^i` is the same plan the
    baseline already scored. So a point-mass method with a positive gain proves the uniform half
    is drawn and scored, which no shape assertion can show.

    An earlier version of this test asserted that 200 uniform draws cover the five actions -- it
    drew them itself and so tested numpy, not this module.
    """
    maze, cfg, eps = _setup(n=12, seed=3)
    rng = np.random.default_rng(0)
    gains = [maze_nashconv(ep, _point_mass(cfg), maze, cfg, rng,
                           n_opponents=2, n_from_q=2, n_uniform=40)["nashconv"]
             for ep in eps]
    assert max(gains) > 0.0, (
        "no uniform candidate ever beat the no-op across 12 episodes; the uniform half of the "
        "candidate set is not reaching the scorer")


# ------------------------------------------------------------------------- the protocol's numbers
def test_the_defaults_are_the_appendix_s_own_numbers():
    assert (N_OPPONENTS, N_CANDIDATES_FROM_Q, N_CANDIDATES_UNIFORM) == (64, 100, 100)
    import inspect

    sig = inspect.signature(maze_nashconv)
    assert sig.parameters["n_opponents"].default == N_OPPONENTS
    assert sig.parameters["n_from_q"].default == N_CANDIDATES_FROM_Q
    assert sig.parameters["n_uniform"].default == N_CANDIDATES_UNIFORM


def test_the_metrics_average_over_episodes_under_the_name_the_table_reads():
    from make_tables import TABLES

    rows = [{"nashconv": 1.0, "baseline_reward": -0.5, "opponent_plan_spread": 64.0},
            {"nashconv": 3.0, "baseline_reward": 0.5, "opponent_plan_spread": 1.0}]
    m = nashconv_metrics(rows)
    assert m["nashconv"] == 2.0
    assert m["nashconv_baseline_reward"] == 0.0
    assert m["nashconv_opponent_plan_spread"] == 32.5
    assert m["nashconv_n_episodes"] == 2
    assert nashconv_metrics([]) == {}
    # the column `tab:twoagent` reads is spelled exactly this way
    assert any(c.metric == "nashconv" for c in TABLES["tab:twoagent"].columns)


def test_the_suffix_renames_every_key_together():
    rows = [{"nashconv": 1.0, "baseline_reward": 0.0, "opponent_plan_spread": 2.0}]
    m = nashconv_metrics(rows, suffix="_x")
    assert set(m) == {"nashconv_x", "nashconv_baseline_reward_x",
                      "nashconv_opponent_plan_spread_x", "nashconv_n_episodes_x"}

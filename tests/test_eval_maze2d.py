"""M3.1 (instruction 020 item 5): the 100 test episodes and the metrics `tab:twoagent` reads.

The properties worth pinning are not the arithmetic of a mean. They are the ones that make two
columns of `tab:twoagent` comparable to each other:

1. the episodes are a function of `eval_seed` alone, and a short smoke is a **prefix** of the full
   100 rather than a different sample;
2. the **noise belongs to the episode**, so two methods are scored on identical draws -- without
   this the protocol's paired comparison compares noise as well as planners;
3. the do-nothing reference is drawn under the **same** tag as the plan it references;
4. the joint rate (pre-registered) and the per-agent rate (D-41) stand in the right relation, and a
   collided episode scores 0 for all of its agents in the gated diagnostic.
"""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.envs.maze2d import Maze, MazeConfig, sample_uniform_plan
from latentflow.eval.maze2d import (
    EPISODE_TAG,
    N_EPISODES,
    evaluate_maze,
    make_maze_episodes,
    maze_metrics,
)
from latentflow.utils.seed import make_rng


@pytest.fixture
def maze():
    return Maze()


@pytest.fixture
def cfg():
    return MazeConfig()


def _noop_fn(cfg):
    return lambda ep: np.zeros((cfg.horizon, cfg.n_agents), dtype=int)


def _fixed_plan_fn(cfg, seed=0):
    plan = sample_uniform_plan(make_rng(seed, "fixed"), cfg.n_agents, cfg.horizon)
    return lambda ep: plan


# ----------------------------------------------------------------- 1. the episodes

def test_the_protocol_asks_for_a_hundred_episodes():
    assert N_EPISODES == 100


def test_the_episodes_are_a_function_of_the_eval_seed_alone(maze, cfg):
    a = make_maze_episodes(maze, cfg, eval_seed=7, n_episodes=5)
    b = make_maze_episodes(maze, cfg, eval_seed=7, n_episodes=5)
    for x, y in zip(a, b):
        assert np.array_equal(x.goals, y.goals)
        assert np.array_equal(x.state.pos, y.state.pos)


def test_a_different_eval_seed_gives_different_episodes(maze, cfg):
    a = make_maze_episodes(maze, cfg, eval_seed=7, n_episodes=5)
    b = make_maze_episodes(maze, cfg, eval_seed=8, n_episodes=5)
    assert not all(np.array_equal(x.goals, y.goals) for x, y in zip(a, b))


def test_a_smoke_run_is_a_prefix_of_the_full_hundred(maze, cfg):
    """So a 20-episode smoke is the first 20 of the protocol's 100, not another sample of 20."""
    few = make_maze_episodes(maze, cfg, eval_seed=3, n_episodes=5)
    many = make_maze_episodes(maze, cfg, eval_seed=3, n_episodes=25)
    for x, y in zip(few, many):
        assert x.index == y.index
        assert np.array_equal(x.goals, y.goals)
        assert np.array_equal(x.state.pos, y.state.pos)


# ----------------------------------------------------------------- 2. the paired noise

def test_the_noise_belongs_to_the_episode_not_the_method(maze, cfg):
    """The load-bearing one: the same plan on the same episode gives the same outcome, always."""
    eps = make_maze_episodes(maze, cfg, eval_seed=1, n_episodes=8)
    plan_fn = _fixed_plan_fn(cfg)
    first = evaluate_maze(eps, plan_fn, maze, cfg)
    second = evaluate_maze(eps, plan_fn, maze, cfg)
    assert np.array_equal(first["success"], second["success"])
    assert np.allclose(first["log_reward"], second["log_reward"])


def test_two_methods_are_scored_on_identical_noise(maze, cfg):
    """Two *different* plans on one episode must still meet the same velocity noise.

    Checked through the public surface: executing the no-op plan in a run that also executes a real
    plan must give exactly what executing the no-op alone gives, since both are drawn from the
    episode. If the rng were threaded through the method, the second would differ.
    """
    eps = make_maze_episodes(maze, cfg, eval_seed=2, n_episodes=8)
    with_plan = evaluate_maze(eps, _fixed_plan_fn(cfg), maze, cfg)
    noop_only = evaluate_maze(eps, _noop_fn(cfg), maze, cfg)
    assert np.allclose(with_plan["log_reward_noop"], noop_only["log_reward"]), (
        "the no-op reference computed beside a plan differs from the no-op computed alone, so the "
        "noise is not a function of the episode")
    assert np.array_equal(with_plan["success_noop"], noop_only["success"])


def test_the_exec_rng_is_derived_from_the_seed_tag_and_index(maze, cfg):
    """All three parts of the seed, checked on more than one episode.

    This test used to draw `n_episodes=1`, and at one episode the index is 0. That is enough
    to catch an index dropped from the seed outright -- `derive_seed(5, "exec")` is 1102414071
    and `derive_seed(5, "exec", 0)` is 4088422361, so the comparison below fails -- but it
    cannot see the likelier mutation, a hard-coded `0` standing in for `self.index`. At one
    episode those two are the same program. Three episodes separate them: every episode would
    then share one execution noise stream, which is what the per-episode assertion rules out.
    """
    eps = make_maze_episodes(maze, cfg, eval_seed=5, n_episodes=3)
    assert [ep.index for ep in eps] == [0, 1, 2], "the episode index is the position in the list"
    for ep in eps:
        assert np.array_equal(ep.exec_rng("exec").integers(0, 1 << 30, 4),
                              make_rng(5, "exec", ep.index).integers(0, 1 << 30, 4)), (
            f"episode {ep.index}'s execution noise is not make_rng(eval_seed, tag, index)")
    # The index has to reach the seed: two episodes of one evaluation must not share a stream.
    streams = [tuple(ep.exec_rng("exec").integers(0, 1 << 30, 4).tolist()) for ep in eps]
    assert len(set(streams)) == len(streams), (
        f"two episodes of eval_seed=5 draw the same execution noise: {streams}")
    assert not np.array_equal(eps[0].exec_rng("exec").integers(0, 1 << 30, 4),
                              eps[0].exec_rng("other").integers(0, 1 << 30, 4))
    assert EPISODE_TAG != "exec", "the episode tag and the execution tag must not collide"


# ----------------------------------------------------------------- 3. refusals

def test_a_plan_of_the_wrong_horizon_is_refused(maze, cfg):
    eps = make_maze_episodes(maze, cfg, eval_seed=0, n_episodes=2)
    short = lambda ep: np.zeros((cfg.horizon - 1, cfg.n_agents), dtype=int)
    with pytest.raises(ValueError, match=r"not the task's"):
        evaluate_maze(eps, short, maze, cfg)


def test_a_plan_for_the_wrong_number_of_agents_is_refused(maze, cfg):
    eps = make_maze_episodes(maze, cfg, eval_seed=0, n_episodes=2)
    wide = lambda ep: np.zeros((cfg.horizon, cfg.n_agents + 1), dtype=int)
    with pytest.raises(ValueError, match=r"not the task's"):
        evaluate_maze(eps, wide, maze, cfg)


# ----------------------------------------------------------------- 4. the two rates

def test_the_joint_rate_never_exceeds_the_per_agent_rate(maze, cfg):
    """The joint event is a conjunction over agents, so it cannot be the larger of the two."""
    eps = make_maze_episodes(maze, cfg, eval_seed=4, n_episodes=30)
    m = maze_metrics(evaluate_maze(eps, _fixed_plan_fn(cfg), maze, cfg))
    assert m["success_rate"] <= m["success_rate_agent"] + 1e-12


def test_a_collided_episode_scores_zero_for_all_its_agents_in_the_gated_rate(maze, cfg):
    """D-41's diagnostic: the gap between the two is how much of SR_agent comes from collisions.

    The fixture is chosen, not inherited. At `eval_seed=11` this evaluation had one collision
    and no agent on its goal in it, so `per_agent[collided]` was already all zeros: deleting the
    gating left every assertion here passing and the two rates equal at 0.0375. `eval_seed=2`
    has three collisions and an agent on its goal in one of them, so the gating has something
    to zero -- SR_agent 0.0500 against SR_agent_gated 0.0375 -- and the strict inequality below
    is what fails if the gate goes away.
    """
    eps = make_maze_episodes(maze, cfg, eval_seed=2, n_episodes=40)
    out = evaluate_maze(eps, _fixed_plan_fn(cfg), maze, cfg)
    collided = np.asarray(out["collided"], dtype=bool)
    per_agent = np.asarray(out["per_agent"], dtype=float)

    # Pin the fixture itself. Without these the rest of the test can pass on an empty premise,
    # which is how it passed for 37 runs while measuring nothing.
    assert collided.sum() >= 2, f"the fixture must collide at least twice, got {collided.sum()}"
    assert per_agent[collided].sum() >= 1, (
        "at least one agent must reach its goal in a collided episode, or the gating has "
        f"nothing to take away; got {per_agent[collided].tolist()}")

    assert np.all(out["per_agent_gated"][collided] == 0.0)
    assert np.array_equal(out["per_agent_gated"][~collided], out["per_agent"][~collided])
    m = maze_metrics(out)
    assert m["success_rate_agent_gated"] < m["success_rate_agent"], (
        "the gated rate must be strictly below the ungated one on this fixture: "
        f"{m['success_rate_agent_gated']} vs {m['success_rate_agent']}")


def test_a_successful_joint_episode_has_every_agent_on_its_goal(maze, cfg):
    eps = make_maze_episodes(maze, cfg, eval_seed=12, n_episodes=40)
    out = evaluate_maze(eps, _fixed_plan_fn(cfg), maze, cfg)
    won = np.asarray(out["success"], dtype=bool)
    if won.any():
        assert np.all(out["per_agent"][won] == 1.0)


def test_the_metric_names_are_the_ones_the_table_reads(maze, cfg):
    """`scripts/make_tables.py` names `success_rate` and `success_rate_agent` for Maze2D-2."""
    eps = make_maze_episodes(maze, cfg, eval_seed=0, n_episodes=4)
    m = maze_metrics(evaluate_maze(eps, _noop_fn(cfg), maze, cfg))
    for key in ("success_rate", "success_rate_agent", "collision_rate", "mean_log_reward",
                "success_rate_noop", "n_episodes"):
        assert key in m, key
    assert m["n_episodes"] == 4


def test_a_suffix_renames_every_metric(maze, cfg):
    eps = make_maze_episodes(maze, cfg, eval_seed=0, n_episodes=3)
    out = evaluate_maze(eps, _noop_fn(cfg), maze, cfg)
    assert set(maze_metrics(out, "_n8")) == {f"{k}_n8" for k in maze_metrics(out)}


# ----------------------------------------------------------------- 5. the table's own key

def test_the_task_label_is_the_key_tab_twoagent_reads():
    """The load-bearing agreement, asserted against the table rather than against a literal.

    `make_tables.cell_value` looks a cell up as `summary[task][method][metric]`, where `task` comes
    from the column spec. If `task_label` spells it any other way, every Maze2D-2 cell stays `\\TBD`
    however many runs have finished -- and nothing would fail, which is the dangerous part. So this
    reads the column's own `task` and requires the label to equal it.
    """
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
    from latentflow.utils.results import task_label
    from scripts.make_tables import TABLES

    wanted = {c.task for c in TABLES["tab:twoagent"].columns if (c.task or "").startswith("Maze2D")}
    assert wanted, "tab:twoagent no longer has a Maze2D column; this test needs rewriting"
    for key in wanted:
        n = int(key.rsplit("-", 1)[1])
        assert task_label({"task": {"name": "maze2d", "n_agents": n}}) == key


def test_each_agent_count_gets_its_own_directory():
    """N = 2 and N = 8 are different tasks; sharing a directory would mix them in one cell."""
    from latentflow.utils.results import task_label
    labels = {task_label({"task": {"name": "maze2d", "n_agents": n}}) for n in (1, 2, 3, 4, 6, 8)}
    assert len(labels) == 6


def test_the_grn_and_pixel_labels_have_not_moved():
    """Both have records already written under them, so neither may change."""
    from latentflow.utils.results import task_label
    assert task_label({"task": {"name": "grn500", "n_genes": 500}}) == "GRN-500"
    assert task_label({"task": {"name": "pusht_pixel"}}) == "pusht_pixel"

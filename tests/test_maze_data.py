"""Maze2D-N data generation and loading (item M2.4): waypoints, plans, shards, splits."""
from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
import torch

import scripts.gen_maze_data as gen
from latentflow.data.maze import (
    N_TRAIN_EPISODES,
    N_VAL_EPISODES,
    MazeEndPointDataset,
    load_maze_dataset,
)
from latentflow.envs.maze2d import (
    MOVES,
    N_ACTIONS,
    NOOP,
    Maze,
    MazeConfig,
    cell_path,
    goal_directed_plan,
    rollout,
    sample_episode,
)


# --------------------------------------------------------------------------- waypoints
def test_cell_path_is_a_contiguous_free_path() -> None:
    maze = Maze()
    cells = [tuple(c) for c in maze.free_cells()]
    path = cell_path(maze, cells[0], cells[-1])
    assert path[0] == cells[0] and path[-1] == cells[-1]
    for a, b in pairwise(path):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1       # one orthogonal step
        assert not maze.is_wall(*b)


def test_cell_path_is_shortest_and_handles_the_degenerate_cases() -> None:
    maze = Maze()
    cells = [tuple(c) for c in maze.free_cells()]
    assert cell_path(maze, cells[3], cells[3]) == [cells[3]]
    assert cell_path(maze, (0, 0), cells[0]) == []             # (0,0) is the outer wall
    # Manhattan distance is a lower bound on any path through a 4-neighbourhood.
    a, b = cells[0], cells[-1]
    assert len(cell_path(maze, a, b)) - 1 >= abs(a[0] - b[0]) + abs(a[1] - b[1])


def test_every_free_cell_pair_is_connected() -> None:
    """The medium maze has one free component, so a goal is always reachable from a start."""
    maze = Maze()
    cells = [tuple(c) for c in maze.free_cells()]
    assert all(cell_path(maze, cells[0], c) for c in cells)


# ------------------------------------------------------------------------ the plan itself
def test_goal_directed_plan_has_the_right_shape_and_alphabet() -> None:
    maze = Maze()
    rng = np.random.default_rng(0)
    cfg = MazeConfig(n_agents=3, horizon=20)
    state, goals = sample_episode(maze, rng, cfg)
    plan = goal_directed_plan(maze, state, goals, rng, horizon=cfg.horizon)
    assert plan.shape == (20, 3)
    assert plan.min() >= 0 and plan.max() < N_ACTIONS


def test_goal_directed_plan_depends_only_on_the_start_and_the_goals() -> None:
    """`ass:unconf`: the plan is a function of `o_0` (and the goals), never of what follows."""
    maze = Maze()
    cfg = MazeConfig(n_agents=2, horizon=30)
    state, goals = sample_episode(maze, np.random.default_rng(1), cfg)
    a = goal_directed_plan(maze, state, goals, np.random.default_rng(4), epsilon=0.1,
                           horizon=cfg.horizon)
    b = goal_directed_plan(maze, state, goals, np.random.default_rng(4), epsilon=0.1,
                           horizon=cfg.horizon)
    assert np.array_equal(a, b)
    # A different start gives a different plan, so the start really is an input.
    other, other_goals = sample_episode(maze, np.random.default_rng(2), cfg)
    c = goal_directed_plan(maze, other, other_goals, np.random.default_rng(4), epsilon=0.1,
                           horizon=cfg.horizon)
    assert not np.array_equal(a, c)


def test_goal_directed_plan_closes_most_of_the_distance_without_noise() -> None:
    """Not an oracle (ESC-005), but it must beat doing nothing, or the data has no coverage.

    Run under **both** readings of the dynamics, because the plan's impulse arithmetic depends on
    the damping: with the pre-D-40 hard-coded `(2, 2)` bursts this fell to 25 of 40 at damping
    0.8, which is what `impulse_schedule` now prevents.
    """
    maze = Maze()
    for damping in (MazeConfig().damping, 1.0):
        cfg = MazeConfig(n_agents=1, velocity_noise=0.0, damping=damping)
        closer = 0
        for seed in range(40):
            rng = np.random.default_rng(seed)
            state, goals = sample_episode(maze, rng, cfg)
            plan = goal_directed_plan(maze, state, goals, rng, epsilon=0.0,
                                      horizon=cfg.horizon, cfg=cfg)
            end, _ = rollout(maze, state, plan, rng, cfg)
            before = np.linalg.norm(state.pos - goals)
            after = np.linalg.norm(end.pos - goals)
            closer += int(after < before)
        assert closer >= 36, damping          # measured 40/40 at 0.8, 37/40 at 1.0


def test_the_impulse_schedule_is_derived_from_the_damping() -> None:
    """D-40: the undamped `(2, 2)` advances only 0.41 of a cell once the damping is 0.8."""
    from latentflow.envs.maze2d import impulse_schedule
    assert impulse_schedule(MazeConfig(damping=1.0)) == (2, 2)      # the literal reading
    assert impulse_schedule(MazeConfig()) == (3, 2)                 # D-40's

    def travel(cfg, forward, brake):
        vel = pos = 0.0
        for u in [1] * forward + [-1] * brake:
            vel = cfg.damping * (vel + cfg.impulse * u)
            pos += vel
        return pos, vel

    damped = MazeConfig()
    assert travel(damped, 2, 2)[0] == pytest.approx(0.4147, abs=1e-4)   # what it used to do
    pos, vel = travel(damped, *impulse_schedule(damped))
    assert pos == pytest.approx(0.9526, abs=1e-4)                      # what it does now
    assert abs(vel) < 0.05                                             # and near rest, so
    assert travel(MazeConfig(damping=1.0), 2, 2) == (                  # segments compose
        pytest.approx(0.8), pytest.approx(0.0))


def test_each_impulse_pair_nets_a_forward_move_and_stops() -> None:
    """`k` impulses then `k` braking impulses move `a k^2` and leave the agent at rest.

    That identity is a property of the **undamped** point mass, so it is asserted at
    `damping=1.0`. Under D-40's damping of 0.8 the braking impulses no longer cancel the
    velocity they are braking -- each one is itself damped -- so the agent travels less far and
    does not come to rest. Both are asserted, because the braking plan is what
    `goal_directed_plan` builds and this is where its arithmetic changes.
    """
    maze = Maze()
    from latentflow.envs.maze2d import MazeState
    east, west = 3, 4
    plan = np.array([[east], [east], [west], [west]])

    cfg = MazeConfig(n_agents=1, velocity_noise=0.0, horizon=4, damping=1.0)
    state = MazeState(pos=np.array([[1.5, 1.5]]), vel=np.zeros((1, 2)))
    end, _ = rollout(maze, state, plan, np.random.default_rng(0), cfg)
    assert end.pos[0, 0] == pytest.approx(1.5 + cfg.impulse * 4, abs=1e-9)
    assert np.allclose(end.vel, 0.0)

    damped = MazeConfig(n_agents=1, velocity_noise=0.0, horizon=4)
    state = MazeState(pos=np.array([[1.5, 1.5]]), vel=np.zeros((1, 2)))
    end, _ = rollout(maze, state, plan, np.random.default_rng(0), damped)
    assert end.pos[0, 0] < 1.5 + damped.impulse * 4           # measured 1.91472
    assert end.pos[0, 0] > 1.5                                # but still a net forward move
    assert not np.allclose(end.vel, 0.0)                      # and not at rest
    assert np.allclose(MOVES[east] + MOVES[west], 0.0)


def test_stagger_only_applies_with_more_than_one_agent() -> None:
    maze = Maze()
    cfg = MazeConfig(n_agents=1, horizon=HORIZON_FOR_STAGGER)
    state, goals = sample_episode(maze, np.random.default_rng(0), cfg)
    plan = goal_directed_plan(maze, state, goals, np.random.default_rng(0), epsilon=0.0,
                              horizon=cfg.horizon)
    assert plan[0, 0] != NOOP                                  # a single agent sets off at once


HORIZON_FOR_STAGGER = 30


# ------------------------------------------------------------------------------- shards
def test_generate_is_independent_of_how_the_work_is_sharded() -> None:
    """The point of seeding per episode index: shards may be split any way without changing data."""
    cfg = MazeConfig(n_agents=2, horizon=12)
    whole = gen.generate(2, 8, 0, cfg, data_seed=0)
    first = gen.generate(2, 4, 0, cfg, data_seed=0)
    second = gen.generate(2, 4, 4, cfg, data_seed=0)
    for key in ("o_0", "plans", "o_T", "goals", "episode_index"):
        assert np.array_equal(whole[key], np.concatenate([first[key], second[key]])), key


def test_generate_labels_the_split_by_episode_index() -> None:
    cfg = MazeConfig(n_agents=1, horizon=10)
    data = gen.generate(1, 4, N_TRAIN_EPISODES - 2, cfg, data_seed=0)
    assert list(data["is_train"]) == [True, True, False, False]
    assert N_TRAIN_EPISODES == 5_000 and N_VAL_EPISODES == 1_000     # app:tasks


def test_generate_shapes_and_dtypes(tmp_path) -> None:
    cfg = MazeConfig(n_agents=4, horizon=15)
    data = gen.generate(4, 6, 0, cfg, data_seed=3)
    assert data["o_0"].shape == (6, 16) and data["o_T"].shape == (6, 16)   # 4 x (pos, vel)
    assert data["plans"].shape == (6, 15, 4)
    assert data["goals"].shape == (6, 8)
    assert data["o_0"].dtype == np.float32 and data["episode_index"].dtype == np.int64
    assert 0.0 <= data["_stats"]["success_rate_of_the_data"] <= 1.0


def test_mixture_is_about_half_goal_directed() -> None:
    """D-26: "half uniform, half goal-directed". A uniform 50-step plan is almost never all
    no-ops in its tail, which is what makes the two halves distinguishable here."""
    cfg = MazeConfig(n_agents=1, horizon=50)
    data = gen.generate(1, 200, 0, cfg, data_seed=0, goal_directed_fraction=0.5, epsilon=0.0)
    tail_is_quiet = (data["plans"][:, -5:, 0] == NOOP).all(axis=1)
    assert 0.3 < tail_is_quiet.mean() < 0.7


# ------------------------------------------------------------------------------ loading
def _write(tmp_path, n_agents: int, n_episodes: int, horizon: int = 10) -> None:
    cfg = MazeConfig(n_agents=n_agents, horizon=horizon)
    out = tmp_path / f"n_{n_agents}"
    out.mkdir(parents=True, exist_ok=True)
    for shard in range(2):
        half = n_episodes // 2
        data = gen.generate(n_agents, half, shard * half, cfg, data_seed=0)
        data.pop("_stats")
        np.savez_compressed(out / f"shard_{shard}.npz", **data)


def test_load_maze_dataset_round_trip(tmp_path) -> None:
    _write(tmp_path, 2, 8)
    ds = load_maze_dataset(tmp_path, 2, "all")
    assert len(ds) == 8
    assert ds.n_agents == 2 and ds.obs_dim == 8 and ds.horizon == 10
    assert list(ds.episode_index.numpy()) == list(range(8))
    batch = ds.batch(torch.arange(3)).as_dict()
    assert batch["plan"].shape == (3, 10, 2) and batch["o0"].shape == (3, 8)
    assert torch.equal(batch["xT"], batch["oT"])              # the decoder target is `o_T`


def test_load_maze_dataset_splits_and_limits(tmp_path) -> None:
    _write(tmp_path, 1, 6)
    assert len(load_maze_dataset(tmp_path, 1, "train")) == 6        # all indices < 5,000
    assert len(load_maze_dataset(tmp_path, 1, "validation")) == 0
    assert len(load_maze_dataset(tmp_path, 1, "all", max_examples=2)) == 2


def test_load_maze_dataset_reports_a_missing_directory(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="gen_maze_data"):
        load_maze_dataset(tmp_path, 3)


def test_dataset_rejects_an_observation_width_that_contradicts_the_agent_count() -> None:
    with pytest.raises(ValueError, match="not 4 x 2"):
        MazeEndPointDataset(o0=np.zeros((2, 5), dtype=np.float32),
                            plans=np.zeros((2, 3, 2), dtype=np.int64),
                            oT=np.zeros((2, 5), dtype=np.float32),
                            goals=np.zeros((2, 4), dtype=np.float32),
                            episode_index=np.arange(2), n_agents=2)


def test_rho_samples_use_the_first_sub_action(tmp_path) -> None:
    _write(tmp_path, 2, 8)
    ds = load_maze_dataset(tmp_path, 2, "all")
    idx = torch.arange(4)
    out = ds.rho_samples(idx, N_ACTIONS, info_k=5, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out["rho_action"], ds.plans[idx][:, 0, :])
    assert out["rho_negatives"].shape == (4, 4, 2)
    assert int(out["rho_negatives"].max()) < N_ACTIONS

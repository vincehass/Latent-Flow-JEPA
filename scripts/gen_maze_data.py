#!/usr/bin/env python
"""Maze2D-N end-point dataset generation (item M2.4).

`app:tasks`: "Data: 5,000 training and 1,000 validation episodes per N", N in {1,2,3,4,6,8}.
One episode is a start state, one goal per agent, one open-loop plan and the end state the plan
reaches in the true environment; only `(o_0, a_{0:T-1}, o_T)` is used for training, which is the
end-point setting of eq. (wmloss).

The appendix does not say how the plans are drawn (for GRN-500 it says half uniform, half
expert). D-26: half uniform, half **goal-directed** -- an open-loop plan built from the start
state and the goals alone, so `ass:unconf` holds exactly as it does for the GRN expert. The
goal-directed plan is a data-coverage device, not an optimality oracle; on this task
`\\bar R^star` is "the best-known reward: the maximum over all methods of a 10x-budget search"
(appendix, Optimality gap), so nothing here is ever used as a reference reward.

    python scripts/gen_maze_data.py --n-agents 2 --data-root data/maze2d
    python scripts/gen_maze_data.py --all --n-shards 6 --shard 0      # one shard of every N

A shard holds a contiguous block of episode indices, so the shards of one N are disjoint and
their union is index-ordered, as `latentflow.data.maze.load_maze_dataset` expects.
"""
from __future__ import annotations

import argparse
import os
import resource
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from latentflow.data.maze import N_TRAIN_EPISODES, N_VAL_EPISODES
from latentflow.envs.maze2d import (
    HORIZON,
    N_AGENTS,
    Maze,
    MazeConfig,
    goal_directed_plan,
    impulse_schedule,
    per_agent_success,
    reward,
    rollout,
    sample_episode,
    sample_uniform_plan,
    success,
)
from latentflow.utils.results import anonymise_path, peak_rss_mb, save_result
from latentflow.utils.seed import make_rng

GOAL_DIRECTED_FRACTION = 0.5     # D-26, mirroring GRN-500's "half uniform and half expert"
EPSILON = 0.1                    # the goal-directed half's action noise, so its support is full


def generate(n_agents: int, n_episodes: int, first_index: int, cfg: MazeConfig,
             data_seed: int, goal_directed_fraction: float = GOAL_DIRECTED_FRACTION,
             epsilon: float = EPSILON) -> dict:
    """`n_episodes` episodes, indices `first_index ...`, as the arrays a shard stores.

    One RNG per episode, seeded from `(data_seed, "maze", index)`, so an episode's content
    depends on its index and not on how the work was sharded -- the same rule the GRN generator
    follows.
    """
    maze = Maze()
    o0, plans, oT, goals, index, is_train = [], [], [], [], [], []
    n_success = 0
    agent_flags: list[np.ndarray] = []
    rewards = []
    for i in range(n_episodes):
        idx = first_index + i
        rng = make_rng(data_seed, f"maze{n_agents}", idx)
        state, goal = sample_episode(maze, rng, cfg)
        if rng.random() < goal_directed_fraction:
            plan = goal_directed_plan(maze, state, goal, rng, epsilon=epsilon,
                                      horizon=cfg.horizon, cfg=cfg)
        else:
            plan = sample_uniform_plan(rng, cfg.n_agents, cfg.horizon)
        end, _ = rollout(maze, state, plan, rng, cfg)
        o0.append(state.flat())
        plans.append(plan.astype(np.int16))
        oT.append(end.flat())
        goals.append(np.asarray(goal, dtype=np.float32).reshape(-1))
        index.append(idx)
        # The split is by index, so a shard's own episodes are labelled without seeing the rest:
        # the first N_TRAIN_EPISODES indices are training episodes and the next N_VAL are not.
        is_train.append(idx < N_TRAIN_EPISODES)
        n_success += int(success(end, goal, cfg.goal_tolerance))
        agent_flags.append(per_agent_success(end, goal, cfg.goal_tolerance))
        rewards.append(reward(end, goal))
    return {
        "o_0": np.stack(o0).astype(np.float32),
        "plans": np.stack(plans),
        "o_T": np.stack(oT).astype(np.float32),
        "goals": np.stack(goals).astype(np.float32),
        "episode_index": np.asarray(index, dtype=np.int64),
        "is_train": np.asarray(is_train, dtype=bool),
        "_stats": {"success_rate_of_the_data": n_success / max(n_episodes, 1),
                   # D-41 (ESC-007 answered, instruction 012): the joint rate above is a product
                   # over agents and reads 0.000 from N = 4 up, so the per-agent rate goes beside
                   # it in every record rather than being derivable only from a re-run.
                   "per_agent_success_rate_of_the_data":
                       float(np.mean(np.stack(agent_flags))) if agent_flags else 0.0,
                   "mean_reward_of_the_data": float(np.mean(rewards)),
                   "collision_rate_of_the_data":
                       float(np.mean([r < 0 for r in rewards]))},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-agents", type=int, default=2, choices=N_AGENTS)
    ap.add_argument("--all", action="store_true", help="every N in app:tasks, in one process")
    ap.add_argument("--n-episodes", type=int, default=N_TRAIN_EPISODES + N_VAL_EPISODES)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0, help="appended by fir_cpu_array.sbatch")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--data-seed", type=int, default=0,
                    help="the data stream's seed; not a run seed (app:common seeds 0-9 are runs)")
    ap.add_argument("--data-root", default=None,
                    help="default $SCRATCH_DIR/data/maze2d, else data/maze2d")
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--goal-directed-fraction", type=float, default=GOAL_DIRECTED_FRACTION)
    # D-40 (ESC-005 answered, instruction 011): "N(0,0.05 I)" is a standard deviation, and the
    # velocity is damped by 0.8 per step. Both defaults come from `MazeConfig` so that there is
    # one place to read them, and both stay switchable for the literal reading.
    ap.add_argument("--noise-is-variance", action="store_true",
                    default=MazeConfig().noise_is_variance,
                    help='read "N(0,0.05 I)" as a variance, the literal text (sd 0.2236); '
                         "D-40 reads it as an sd and that is the default")
    ap.add_argument("--sd-noise", dest="noise_is_variance", action="store_false")
    ap.add_argument("--damping", type=float, default=MazeConfig().damping,
                    help="per-step velocity damping; D-40's 0.8, or 1.0 for the literal reading")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else (
        Path(os.environ["SCRATCH_DIR"]) / "data/maze2d" if os.environ.get("SCRATCH_DIR")
        else Path("data/maze2d"))
    todo = list(N_AGENTS) if args.all else [args.n_agents]
    per_shard = args.n_episodes // args.n_shards
    if per_shard * args.n_shards != args.n_episodes:
        raise SystemExit(f"--n-episodes {args.n_episodes} is not a multiple of "
                         f"--n-shards {args.n_shards}")
    print(f"[maze-data] N={todo} {per_shard} episodes in shard {args.shard} of "
          f"{args.n_shards} -> {root}")
    if args.dry_run:
        return

    for n in todo:
        cfg = MazeConfig(n_agents=n, horizon=args.horizon,
                         noise_is_variance=args.noise_is_variance, damping=args.damping)
        t0 = time.time()
        cpu0 = resource.getrusage(resource.RUSAGE_SELF).ru_utime
        data = generate(n, per_shard, args.shard * per_shard, cfg, args.data_seed,
                        args.goal_directed_fraction)
        stats = data.pop("_stats")
        wall = time.time() - t0
        cpu = resource.getrusage(resource.RUSAGE_SELF).ru_utime - cpu0
        out = root / f"n_{n}" / f"shard_{args.shard}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **data)
        metrics = {
            "cpu_seconds_per_episode": cpu / max(per_shard, 1),
            "cpu_seconds_total": cpu,
            "wall_seconds_total": wall,
            "episodes": float(per_shard),
            "peak_rss_mb": peak_rss_mb(),
            "shard_bytes_on_disk": float(out.stat().st_size),
            **stats,
        }
        config = {"task": f"maze2d-{n}", "n_agents": n, "horizon": args.horizon,
                  "impulse": cfg.impulse, "restitution": cfg.restitution,
                  "velocity_noise": cfg.velocity_noise, "sigma": cfg.sigma,
                  "noise_is_variance": cfg.noise_is_variance, "damping": cfg.damping,
                  # D-40: the burst lengths the goal-directed half was built with. They are
                  # derived from the impulse and the damping, so a record that does not carry
                  # them cannot be reproduced from the other constants alone.
                  "impulse_schedule": list(impulse_schedule(cfg)),
                  "collision_radius": cfg.collision_radius,
                  "goal_tolerance": cfg.goal_tolerance,
                  "goal_directed_fraction": args.goal_directed_fraction,
                  "epsilon": EPSILON, "data_seed": args.data_seed,
                  "n_episodes": args.n_episodes, "n_shards": args.n_shards,
                  "shard": args.shard, "n_train_episodes": N_TRAIN_EPISODES,
                  "n_val_episodes": N_VAL_EPISODES}
        save_result(args.results_root, "maze-data", f"maze2d-{n}", "uniform+goal_directed",
                    args.shard, metrics, config, device="cpu", wall_time_s=wall,
                    extra={"shard_path": anonymise_path(out)})
        print(f"[maze-data] N={n}: {per_shard} episodes in {wall:.1f}s "
              f"({metrics['cpu_seconds_per_episode'] * 1e3:.1f} ms CPU each), "
              f"data SR={stats['success_rate_of_the_data']:.3f}, "
              f"per-agent SR={stats['per_agent_success_rate_of_the_data']:.3f}, "
              f"collisions={stats['collision_rate_of_the_data']:.3f} -> {out}")


if __name__ == "__main__":
    main()

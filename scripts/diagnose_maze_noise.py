#!/usr/bin/env python
"""Is Maze2D-N controllable open-loop under its stated constants? Evidence for ESC-005.

Three measurements, all on the medium maze with the appendix's impulse (0.2), restitution (0.4),
collision radius (0.08), horizon (50) and one-cell success tolerance:

1. `--mode drift`: mean `||x_T - x_0||` after `T` no-op steps, for each reading of
   "velocity noise N(0,0.05 I)" and each damping. This is the noise floor on the end state: a
   plan can only be worth following if the agent's own drift is smaller than the tolerance.
2. `--mode sr`: success rate of one open-loop goal-directed plan per episode, against the noise
   scale and the number of agents.
3. `--mode search`: success rate of a best-of-K search -- K candidates scored on `--draws` noise
   draws each, the winner re-evaluated on a fresh draw. This is `app:metrics`'s "best-known
   reward: the maximum over all methods of a 10x-budget search" in miniature, so it bounds what
   *any* planner could reach on this task.

Nothing here is a paper number: it is a property of the environment, written under
`results/_smoke/`. Run `--mode all` to reproduce the tables in the ESC-005 entry.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from latentflow.envs.maze2d import (
    HORIZON,
    NOOP,
    Maze,
    MazeConfig,
    MazeState,
    goal_directed_plan,
    log_reward,
    rollout,
    sample_episode,
    sample_uniform_plan,
    success,
)
from latentflow.utils.results import save_result

READINGS = (("variance (sd 0.2236)", True), ("sd (0.05)", False))
DAMPINGS = (1.0, 0.9, 0.8)
SIGMAS = (0.0, 0.01, 0.05, float(np.sqrt(0.05)))


def drift(maze: Maze, cfg: MazeConfig, rng: np.random.Generator, n: int = 300) -> float:
    """Mean distance travelled in `cfg.horizon` no-op steps, from a random free cell."""
    out = []
    cells = maze.free_cells()
    for _ in range(n):
        cell = cells[rng.integers(len(cells))]
        pos = np.array([[cell[1] + 0.5, cell[0] + 0.5]])
        state = MazeState(pos=pos.copy(), vel=np.zeros((1, 2)))
        end, _ = rollout(maze, state, np.full((cfg.horizon, 1), NOOP), rng, cfg)
        out.append(float(np.linalg.norm(end.pos - pos)))
    return float(np.mean(out))


def single_plan_sr(maze: Maze, cfg: MazeConfig, rng: np.random.Generator,
                   n: int = 200) -> tuple[float, float, float]:
    """SR, collision rate and mean log-reward of one goal-directed plan per episode."""
    sr, coll, lrs = 0, 0, []
    for _ in range(n):
        state, goals = sample_episode(maze, rng, cfg)
        plan = goal_directed_plan(maze, state, goals, rng, epsilon=0.0, horizon=cfg.horizon)
        end, _ = rollout(maze, state, plan, rng, cfg)
        sr += int(success(end, goals, cfg.goal_tolerance))
        coll += int(end.collided)
        lrs.append(log_reward(end, goals))
    return sr / n, coll / n, float(np.mean(lrs))


def search_sr(maze: Maze, cfg: MazeConfig, rng: np.random.Generator, n: int = 12,
              candidates: int = 128, draws: int = 4) -> tuple[float, float]:
    """Best-of-`candidates` open-loop search, scored on `draws` noise draws per candidate."""
    sr, lrs = 0, []
    for _ in range(n):
        state, goals = sample_episode(maze, rng, cfg)
        plans = [goal_directed_plan(maze, state, goals, rng, epsilon=0.0, horizon=cfg.horizon)]
        plans += [goal_directed_plan(maze, state, goals, rng, epsilon=0.2, horizon=cfg.horizon)
                  for _ in range(candidates // 2)]
        plans += [sample_uniform_plan(rng, cfg.n_agents, cfg.horizon)
                  for _ in range(candidates - len(plans))]
        scores = [float(np.mean([log_reward(rollout(maze, state, p, rng, cfg)[0], goals)
                                 for _ in range(draws)])) for p in plans]
        end, _ = rollout(maze, state, plans[int(np.argmax(scores))], rng, cfg)
        sr += int(success(end, goals, cfg.goal_tolerance))
        lrs.append(log_reward(end, goals))
    return sr / n, float(np.mean(lrs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=("drift", "sr", "search", "all"))
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--search-episodes", type=int, default=12)
    ap.add_argument("--candidates", type=int, default=128)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results-root", default="results/_smoke")
    args = ap.parse_args()
    maze, metrics = Maze(), {}
    t0 = time.time()

    if args.mode in ("drift", "all"):
        print(f"mean ||x_T - x_0|| after {args.horizon} no-op steps, in cell widths "
              f"(tolerance is 1.0)")
        for label, is_var in READINGS:
            row = []
            for damping in DAMPINGS:
                cfg = MazeConfig(n_agents=1, horizon=args.horizon, noise_is_variance=is_var,
                                 damping=damping)
                d = drift(maze, cfg, np.random.default_rng(args.seed))
                metrics[f"drift_{'var' if is_var else 'sd'}_damping{damping}"] = d
                row.append(f"{d:5.2f}")
            print(f"  {label:22s} damping 1.0/0.9/0.8: {' / '.join(row)}")

    if args.mode in ("sr", "all"):
        print(f"SR of one open-loop goal-directed plan, {args.episodes} episodes "
              f"(sigma is the per-step velocity-noise sd)")
        for sigma in SIGMAS:
            cells = []
            for n in (1, 2, 4, 8):
                cfg = MazeConfig(n_agents=n, horizon=args.horizon, velocity_noise=sigma,
                                 noise_is_variance=False)
                sr, coll, lr = single_plan_sr(maze, cfg, np.random.default_rng(args.seed + 5),
                                              args.episodes)
                metrics[f"sr_sigma{sigma:.4f}_n{n}"] = sr
                metrics[f"collision_rate_sigma{sigma:.4f}_n{n}"] = coll
                metrics[f"log_reward_sigma{sigma:.4f}_n{n}"] = lr
                cells.append(f"N={n}: {sr:.3f}")
            print(f"  sigma={sigma:6.4f}  " + "  ".join(cells))

    if args.mode in ("search", "all"):
        print(f"SR of a best-of-{args.candidates} search on {args.draws} draws, "
              f"{args.search_episodes} episodes")
        for sigma in SIGMAS:
            cells = []
            for n in (1, 2):
                cfg = MazeConfig(n_agents=n, horizon=args.horizon, velocity_noise=sigma,
                                 noise_is_variance=False)
                sr, lr = search_sr(maze, cfg, np.random.default_rng(args.seed + 7),
                                   args.search_episodes, args.candidates, args.draws)
                metrics[f"search_sr_sigma{sigma:.4f}_n{n}"] = sr
                metrics[f"search_log_reward_sigma{sigma:.4f}_n{n}"] = lr
                cells.append(f"N={n}: {sr:.3f}")
            print(f"  sigma={sigma:6.4f}  " + "  ".join(cells))

    # The mode and the horizon go in the method name: `--mode drift --horizon 5` and
    # `--mode all` are different measurements and must not overwrite each other's record.
    path = save_result(args.results_root, "maze-noise-diagnostic", "maze2d",
                       f"open_loop_{args.mode}_h{args.horizon}", args.seed, metrics,
                       {"horizon": args.horizon, "episodes": args.episodes,
                        "search_episodes": args.search_episodes,
                        "candidates": args.candidates, "draws": args.draws,
                        "note": "ESC-005 evidence; a property of the environment, not a result"},
                       device="cpu", wall_time_s=time.time() - t0)
    print(f"-> {path}")


if __name__ == "__main__":
    main()

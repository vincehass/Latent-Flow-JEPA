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
    impulse_schedule,
    log_reward,
    per_agent_success,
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
                   n: int = 200) -> tuple[float, float, float, float, float]:
    """Joint SR, per-agent SR, collision-gated per-agent SR, collision rate, mean log-reward.

    D-41 (ESC-007 answered, instruction 012): the joint rate is the pre-registered one and is
    reported unchanged; the per-agent rate is `SR_agent`, the mean over agents and episodes of
    `1[||s^i_T - g^i|| <= 1]` with **no collision term**, which is how instruction 012 defines it.
    The third number is the same mean with a collided episode scoring 0 for every one of its
    agents. It is measured, not reported as a metric: the gap between the second and the third is
    how much of `SR_agent` comes from episodes the joint rate failed for colliding, and that
    quantity has to be known rather than guessed before the paper prints either.
    """
    sr, coll, lrs = 0, 0, []
    flags, gated = [], []
    for _ in range(n):
        state, goals = sample_episode(maze, rng, cfg)
        plan = goal_directed_plan(maze, state, goals, rng, epsilon=0.0,
                                  horizon=cfg.horizon, cfg=cfg)
        end, _ = rollout(maze, state, plan, rng, cfg)
        sr += int(success(end, goals, cfg.goal_tolerance))
        coll += int(end.collided)
        per_agent = per_agent_success(end, goals, cfg.goal_tolerance)
        flags.append(per_agent)
        gated.append(per_agent & ~bool(end.collided))
        lrs.append(log_reward(end, goals))
    return (sr / n, float(np.mean(np.stack(flags))), float(np.mean(np.stack(gated))),
            coll / n, float(np.mean(lrs)))


def search_sr(maze: Maze, cfg: MazeConfig, rng: np.random.Generator, n: int = 12,
              candidates: int = 128, draws: int = 4) -> tuple[float, float, float]:
    """Best-of-`candidates` open-loop search, scored on `draws` noise draws per candidate.

    Returns the joint SR, the per-agent SR (D-41) and the mean log-reward.
    """
    sr, lrs, flags = 0, [], []
    for _ in range(n):
        state, goals = sample_episode(maze, rng, cfg)
        plans = [goal_directed_plan(maze, state, goals, rng, epsilon=0.0,
                                    horizon=cfg.horizon, cfg=cfg)]
        plans += [goal_directed_plan(maze, state, goals, rng, epsilon=0.2,
                                     horizon=cfg.horizon, cfg=cfg)
                  for _ in range(candidates // 2)]
        plans += [sample_uniform_plan(rng, cfg.n_agents, cfg.horizon)
                  for _ in range(candidates - len(plans))]
        scores = [float(np.mean([log_reward(rollout(maze, state, p, rng, cfg)[0], goals)
                                 for _ in range(draws)])) for p in plans]
        end, _ = rollout(maze, state, plans[int(np.argmax(scores))], rng, cfg)
        sr += int(success(end, goals, cfg.goal_tolerance))
        flags.append(per_agent_success(end, goals, cfg.goal_tolerance))
        lrs.append(log_reward(end, goals))
    return sr / n, float(np.mean(np.stack(flags))), float(np.mean(lrs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=("drift", "sr", "search", "all"))
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--search-episodes", type=int, default=12)
    ap.add_argument("--candidates", type=int, default=128)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--damping", type=float, default=None,
                    help="velocity damping for the sr/search modes; default is D-40's 0.8")
    ap.add_argument("--tag", default=None,
                    help="goes in the record's method name, so that runs under different "
                         "constants never overwrite each other. Default describes the "
                         "committed MazeConfig; pass '' for the pre-D-40 paths.")
    ap.add_argument("--results-root", default="results/_smoke")
    args = ap.parse_args()
    maze, metrics = Maze(), {}
    t0 = time.time()
    committed = MazeConfig()
    damping = committed.damping if args.damping is None else args.damping
    tag = (f"d{damping:g}_{'var' if committed.noise_is_variance else 'sd'}"
           if args.tag is None else args.tag)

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
        # The committed configuration, whatever it is, measured on its own: this is the number
        # D-40 is answerable for, and reading it out of the sweep above by eye is how a wrong
        # cell gets quoted. ESC-005 predicted 1.07 cells for the answered constants.
        default_drift = drift(maze, MazeConfig(n_agents=1, horizon=args.horizon),
                              np.random.default_rng(args.seed))
        metrics["drift_committed_default"] = default_drift
        metrics["drift_committed_damping"] = committed.damping
        metrics["drift_committed_sigma"] = committed.sigma
        print(f"  committed default      sigma {committed.sigma:g}, damping "
              f"{committed.damping:g}: {default_drift:5.2f}")

    if args.mode in ("sr", "all"):
        print(f"SR of one open-loop goal-directed plan, {args.episodes} episodes "
              f"(sigma is the per-step velocity-noise sd). joint/per-agent, D-41")
        for sigma in SIGMAS:
            cells = []
            for n in (1, 2, 4, 8):
                cfg = MazeConfig(n_agents=n, horizon=args.horizon, velocity_noise=sigma,
                                 noise_is_variance=False, damping=damping)
                sr, agent_sr, gated_sr, coll, lr = single_plan_sr(
                    maze, cfg, np.random.default_rng(args.seed + 5), args.episodes)
                metrics[f"sr_sigma{sigma:.4f}_n{n}"] = sr
                metrics[f"per_agent_sr_sigma{sigma:.4f}_n{n}"] = agent_sr
                metrics[f"per_agent_sr_collision_gated_sigma{sigma:.4f}_n{n}"] = gated_sr
                metrics[f"collision_rate_sigma{sigma:.4f}_n{n}"] = coll
                metrics[f"log_reward_sigma{sigma:.4f}_n{n}"] = lr
                cells.append(f"N={n}: {sr:.3f}/{agent_sr:.3f}")
            print(f"  sigma={sigma:6.4f}  " + "  ".join(cells))

    if args.mode in ("search", "all"):
        print(f"SR of a best-of-{args.candidates} search on {args.draws} draws, "
              f"{args.search_episodes} episodes. joint/per-agent, D-41")
        for sigma in SIGMAS:
            cells = []
            for n in (1, 2):
                cfg = MazeConfig(n_agents=n, horizon=args.horizon, velocity_noise=sigma,
                                 noise_is_variance=False, damping=damping)
                sr, agent_sr, lr = search_sr(maze, cfg, np.random.default_rng(args.seed + 7),
                                             args.search_episodes, args.candidates, args.draws)
                metrics[f"search_sr_sigma{sigma:.4f}_n{n}"] = sr
                metrics[f"search_per_agent_sr_sigma{sigma:.4f}_n{n}"] = agent_sr
                metrics[f"search_log_reward_sigma{sigma:.4f}_n{n}"] = lr
                cells.append(f"N={n}: {sr:.3f}/{agent_sr:.3f}")
            print(f"  sigma={sigma:6.4f}  " + "  ".join(cells))

    # The mode, the horizon and the constants go in the method name: `--mode drift --horizon 5`,
    # `--mode all` and a run under different dynamics are different measurements and must not
    # overwrite each other's record. The pre-D-40 records carry no tag, and they are the ones the
    # ESC-005 entry's tables cite; smoke records are never edited or deleted.
    method = f"open_loop_{args.mode}_h{args.horizon}" + (f"_{tag}" if tag else "")
    path = save_result(args.results_root, "maze-noise-diagnostic", "maze2d",
                       method, args.seed, metrics,
                       {"horizon": args.horizon, "episodes": args.episodes,
                        "search_episodes": args.search_episodes,
                        "candidates": args.candidates, "draws": args.draws,
                        "damping": damping, "noise_is_variance": committed.noise_is_variance,
                        "committed_sigma": committed.sigma,
                        "impulse_schedule": list(impulse_schedule(committed)),
                        "note": "ESC-005 evidence; a property of the environment, not a result"},
                       device="cpu", wall_time_s=time.time() - t0)
    print(f"-> {path}")


if __name__ == "__main__":
    main()

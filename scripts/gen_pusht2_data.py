"""Generate PushT-2's end-point shards (M3.1, `tab:twoagent`'s second task group).

One episode is a start state, a goal for the block, one open-loop plan of `(HORIZON, n_pushers)`
5x5 grid indices, and the end state the true simulator reached. Only `(o_0, a_{0:T-1}, o_T, goal)`
is used for training; the trace is not stored.

Mirrors `scripts/gen_maze_data.py`: the same shard layout, the same split-by-index convention so a
shard labels its own episodes without seeing the rest, and the same per-shard cost record.

**Two things this records that the maze generator has no need to.**

`reference_plan` returns a CONTINUOUS plan, `(T, n_pushers, 2)`, while the pre-registered action
space is the 5x5 grid (`envs.pusht.N_ACTIONS`, 25 per pusher). The goal-directed half is therefore
quantised with `grid_index`, and the quantisation is **not** free: the statistics of both the
continuous plan and its quantisation are recorded per shard, so the cost is a number in the record
rather than an assumption. Pixel Push-T's equivalent measurement (build report 051 §6) found the
grid kept 83 % of the demonstrator's success rate there.

The counts and the mixture are **D-76's, not the appendix's** -- see `latentflow/data/pusht2.py`.
"""
from __future__ import annotations

import argparse
import os
import resource
import time
from pathlib import Path

import numpy as np

from latentflow.data.pusht2 import (
    GOAL_DIRECTED_FRACTION,
    N_TRAIN_EPISODES,
    N_VAL_EPISODES,
)
from latentflow.envs.pusht import (
    N_ACTIONS,
    N_PUSHERS,
    PushT2,
    PushTConfig,
    grid_index,
    reference_plan,
)
from latentflow.utils.results import anonymise_path, peak_rss_mb, save_result
from latentflow.utils.seed import make_rng


def quantise(plan: np.ndarray) -> np.ndarray:
    """A continuous `(T, n_pushers, 2)` plan as `(T, n_pushers)` grid indices.

    `grid_index` is the inverse of `grid_action` on the grid's own points and the nearest cell
    otherwise, so this is where the demonstrator loses whatever the 5x5 grid cannot express. The
    loss is measured per shard rather than assumed.
    """
    plan = np.asarray(plan, dtype=float)
    return np.stack([[grid_index(a) for a in row] for row in plan]).astype(np.int16)


def generate(env: PushT2, n_episodes: int, first_index: int, data_seed: int,
             goal_directed_fraction: float, epsilon: float) -> dict:
    cfg = env.cfg
    o0, plans, oT, goals, index, is_train = [], [], [], [], [], []
    n_success = n_success_cont = n_success_directed = 0
    rewards, displacement, quant_gap = [], [], []
    for i in range(n_episodes):
        idx = first_index + i
        rng = make_rng(data_seed, f"pusht2-{cfg.n_pushers}", idx)
        state, goal = env.sample_episode(rng)
        directed = rng.random() < goal_directed_fraction
        if directed:
            cont = reference_plan(env, state, goal, rng, epsilon=epsilon)
            plan = quantise(cont)
            # What the grid cost on THIS episode: the same plan, continuous against quantised, in
            # the true simulator. Measured on the goal-directed half only, because a uniform plan
            # is drawn on the grid already and has no continuous counterpart to lose anything to.
            end_cont, _ = env.rollout(state, np.asarray(cont))
            n_success_cont += int(env.success(end_cont, goal))
        else:
            plan = rng.integers(0, N_ACTIONS, size=(cfg.horizon, cfg.n_pushers)).astype(np.int16)
        end, _ = env.rollout_discrete(state, plan)
        if directed:
            quant_gap.append(float(np.linalg.norm(end.block_pose[:2] - end_cont.block_pose[:2])))
        o0.append(state.observe(rng, cfg.sigma))
        plans.append(plan)
        oT.append(end.observe(rng, cfg.sigma))
        goals.append(np.asarray(goal, dtype=np.float32).reshape(-1))
        index.append(idx)
        is_train.append(idx < N_TRAIN_EPISODES)
        hit = int(env.success(end, goal))
        n_success += hit
        if directed:
            n_success_directed += hit
        rewards.append(env.reward(end, goal))
        displacement.append(float(np.linalg.norm(
            end.block_pose[:2] - state.block_pose[:2])))
    n_directed = len(quant_gap)
    return {
        "o_0": np.stack(o0).astype(np.float32),
        "plans": np.stack(plans),
        "o_T": np.stack(oT).astype(np.float32),
        "goals": np.stack(goals).astype(np.float32),
        "episode_index": np.asarray(index, dtype=np.int64),
        "is_train": np.asarray(is_train, dtype=bool),
        "_stats": {
            "success_rate_of_the_data": n_success / max(n_episodes, 1),
            "mean_reward_of_the_data": float(np.mean(rewards)),
            "median_block_displacement": float(np.median(displacement)),
            "fraction_block_moved": float(np.mean([d > 1e-6 for d in displacement])),
            # The grid's cost, on the goal-directed half alone.
            "n_goal_directed": float(n_directed),
            # The pair the grid's cost is read from: the SAME plans, quantised and not, on the
            # same episodes under the same simulator.
            "success_rate_goal_directed_quantised":
                n_success_directed / max(n_directed, 1) if n_directed else 0.0,
            "success_rate_goal_directed_continuous":
                n_success_cont / max(n_directed, 1) if n_directed else 0.0,
            "median_quantisation_block_gap":
                float(np.median(quant_gap)) if quant_gap else 0.0,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pushers", type=int, default=N_PUSHERS)
    ap.add_argument("--n-episodes", type=int, default=N_TRAIN_EPISODES + N_VAL_EPISODES)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0, help="appended by the array sbatch")
    ap.add_argument("--data-seed", type=int, default=0,
                    help="the data stream's seed; not a run seed (app:common seeds 0-9 are runs)")
    ap.add_argument("--data-root", default=None,
                    help="default $SCRATCH_DIR/data/pusht2, else data/pusht2")
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--goal-directed-fraction", type=float, default=GOAL_DIRECTED_FRACTION)
    ap.add_argument("--epsilon", type=float, default=0.0,
                    help="per-sub-action chance of replacing the reference plan's action with a "
                         "uniform one. D-26 uses 0.1 on Maze2D-N; here the reference plan is "
                         "already quantised onto a 25-cell grid, which is itself a perturbation, "
                         "so the default is 0 and the value is recorded either way")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else (
        Path(os.environ["SCRATCH_DIR"]) / "data/pusht2" if os.environ.get("SCRATCH_DIR")
        else Path("data/pusht2"))
    per_shard = args.n_episodes // args.n_shards
    if per_shard * args.n_shards != args.n_episodes:
        raise SystemExit(f"--n-episodes {args.n_episodes} is not a multiple of "
                         f"--n-shards {args.n_shards}")
    print(f"[pusht2-data] {per_shard} episodes in shard {args.shard} of {args.n_shards} -> {root}")
    if args.dry_run:
        return

    cfg = PushTConfig(n_pushers=args.n_pushers)
    env = PushT2(cfg)
    t0 = time.time()
    cpu0 = resource.getrusage(resource.RUSAGE_SELF).ru_utime
    data = generate(env, per_shard, args.shard * per_shard, args.data_seed,
                    args.goal_directed_fraction, args.epsilon)
    stats = data.pop("_stats")
    wall = time.time() - t0
    cpu = resource.getrusage(resource.RUSAGE_SELF).ru_utime - cpu0
    out = root / f"n_{args.n_pushers}" / f"shard_{args.shard}.npz"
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
    config = {"task": f"pusht2-{args.n_pushers}", "n_pushers": args.n_pushers,
              "horizon": int(cfg.horizon), "n_actions": int(N_ACTIONS),
              "observation_sigma": float(cfg.sigma),
              "goal_directed_fraction": args.goal_directed_fraction,
              "epsilon": args.epsilon, "data_seed": args.data_seed,
              "n_episodes": args.n_episodes, "n_shards": args.n_shards, "shard": args.shard,
              # D-76, and said to be D-76's rather than app:tasks's, so a reader of the record does
              # not take the counts for pre-registered ones.
              "n_train_episodes": N_TRAIN_EPISODES, "n_val_episodes": N_VAL_EPISODES,
              "counts_decided_by": "D-76 (BUILD), mirroring app:tasks's Maze2D-N counts"}
    save_result(args.results_root, "pusht2-data", f"PushT-2-{args.n_pushers}",
                "uniform+reference", args.shard, metrics, config, device="cpu", wall_time_s=wall,
                extra={"shard_path": anonymise_path(out)})
    print(f"[pusht2-data] {per_shard} episodes in {wall:.1f}s "
          f"({metrics['cpu_seconds_per_episode'] * 1e3:.1f} ms CPU each), "
          f"data SR={stats['success_rate_of_the_data']:.3f}, "
          f"block moved in {stats['fraction_block_moved']:.3f}, "
          f"median displacement {stats['median_block_displacement']:.4f} -> {out}")


if __name__ == "__main__":
    main()

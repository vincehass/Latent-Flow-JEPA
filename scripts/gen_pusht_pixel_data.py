#!/usr/bin/env python
"""Pixel Push-T end-point dataset generation (item M4.1, Main-4 and E7).

`app:tasks`: "As PushT-2 with a single pusher and 64x64 RGB observations. Action noise
sigma in {0, 0.1, 0.2, 0.3, 0.5}. End-point-only training sets of {1,5,10,20,50,100,500}
demonstrations." One episode is a start image, one goal, one open-loop plan and the end of that
plan in the true simulator -- no intermediate frames, which is the training signal the paper
claims to work from and which `latentflow.envs.pusht_pixel.Demonstration` has no field for.

    python scripts/gen_pusht_pixel_data.py --action-sigma 0.0 --data-seed 0
    slurm/submit.sh cpu "python scripts/gen_pusht_pixel_data.py --action-sigma 0.5 --shard" 0-5

Three things this script decides, all of them in ESC-017 and none of them stated by `app:tasks`.

1. **It stores both candidate measurements** -- PushT-2's end state (`observe()`, 7+2N floats) and
   the 64x64x3 end image -- so that whichever way ESC-017 item 1 is ruled, no demonstration set is
   regenerated. Generation is the expensive half: MuJoCo contact over 16 sub-actions of 50 steps.
2. **A sigma is its own dataset**, in its own directory. The demonstrations are rolled out under
   the sigma the row is evaluated at (ESC-017 item 3), because a noiseless demonstration set paired
   with a noisy evaluation confounds `tab:robust`'s two halves.
3. **The commanded actions are stored, not the applied ones.** Under noise they are different
   plans, and `PushT2.rollout`'s trace holds both. The command is what the model must condition on:
   at execution a planner commands an action and the environment adds the noise, so the quantity to
   predict is the noise-marginal outcome of a command -- which is exactly what E7's variance head
   is for ("LF-GFN with R-hat against R-hat_var"). Training on the applied action would hand the
   model the realised noise and make the variance head measure nothing.

A shard holds a contiguous block of episode indices, so one (sigma, seed)'s shards are disjoint and
their union is index-ordered, which is what `load_pusht_pixel_dataset` and the prefix rule behind
`tab:robust`'s right half need.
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

from latentflow.data.pusht_pixel import N_VAL_DEMONSTRATIONS, check_plan_discretisation
from latentflow.envs.pusht import HORIZON, PushTConfig, grid_action, grid_index, reference_plan
from latentflow.envs.pusht_pixel import (
    PIXEL_BLOCK_FRICTIONLOSS,
    PIXEL_RESOLUTION,
    PixelPushT,
    PixelPushTConfig,
)
from latentflow.utils.results import anonymise_path, peak_rss_mb, save_result
from latentflow.utils.seed import make_rng

# ESC-017 item 2: BUILD's proposal for the largest demonstration count, which is also how many
# TRAINING episodes a full shard set holds. The left half of `tab:robust` is run at this count.
N_TRAIN_DEMONSTRATIONS = 500
DEFAULT_EPISODES = N_TRAIN_DEMONSTRATIONS + N_VAL_DEMONSTRATIONS


def generate(n_episodes: int, first_index: int, cfg: PixelPushTConfig, data_seed: int) -> dict:
    """`n_episodes` end-point-only demonstrations, indexed from `first_index`.

    One rng per episode, derived from `(data_seed, index)` rather than one stream consumed in
    order, so that a shard's episodes do not depend on how many episodes ran before them: shard 3
    holds the same demonstrations whether or not shards 0-2 were generated, and a regenerated shard
    reproduces itself. `scripts/gen_maze_data.py` takes the same approach for the same reason.
    """
    env = PixelPushT(cfg)
    res = env.resolution
    starts = np.zeros((n_episodes, res, res, 3), dtype=np.uint8)
    ends = np.zeros((n_episodes, res, res, 3), dtype=np.uint8)
    end_state = np.zeros((n_episodes, len(env.base.sample_episode(
        make_rng(data_seed, "pusht-pixel-probe"))[0].observe())), dtype=np.float64)
    plans_c = np.zeros((n_episodes, cfg.base.horizon, 1, 2), dtype=np.float64)
    plans_i = np.zeros((n_episodes, cfg.base.horizon, 1), dtype=np.int64)
    goals = np.zeros((n_episodes, 2), dtype=np.float64)
    success = np.zeros(n_episodes, dtype=bool)
    log_reward = np.zeros(n_episodes, dtype=np.float64)
    clipped = np.zeros(n_episodes, dtype=np.float64)
    gap = np.zeros((n_episodes, cfg.base.horizon), dtype=np.float64)

    for i in range(n_episodes):
        index = first_index + i
        rng = make_rng(data_seed, "pusht-pixel-episode", index)
        state, goal = env.sample_episode(rng)
        plan = np.asarray(reference_plan(env.base, state, goal, rng=rng),
                          dtype=float).reshape(-1, 1, 2)
        if plan.shape[0] != cfg.base.horizon:
            raise SystemExit(
                f"episode {index}: reference_plan returned {plan.shape[0]} sub-actions, not the "
                f"configured horizon {cfg.base.horizon}; a ragged dataset cannot be stacked")
        starts[i] = env.render(state)
        end, trace = env.rollout(state, plan, rng=rng)
        ends[i] = env.render(end)
        end_state[i] = end.observe()
        plans_c[i] = plan
        for t in range(cfg.base.horizon):
            cell = grid_index(plan[t, 0])
            plans_i[i, t, 0] = cell
            # The pre-registered discretisation ("to a 5x5 grid for the GFlowNet") costs the model
            # the distance between the command and its cell. Recorded so the cost is a number in
            # the shard's own record rather than something a reader has to assume is small.
            gap[i, t] = float(np.linalg.norm(plan[t, 0] - grid_action(cell)))
        goals[i] = np.asarray(goal, dtype=float)
        success[i] = bool(env.success(end, goal))
        log_reward[i] = float(env.log_reward(end, goal))
        clipped[i] = float(trace.get("clipped_fraction", 0.0))

    check_plan_discretisation(plans_c, plans_i)
    stats = {
        "success_rate_of_the_data": float(np.mean(success)),
        "log_reward_mean_of_the_data": float(np.mean(log_reward)),
        "clipped_fraction_mean": float(np.mean(clipped)),
        "clipped_fraction_max": float(np.max(clipped)) if n_episodes else 0.0,
        "discretisation_gap_mean": float(np.mean(gap)),
        "discretisation_gap_max": float(np.max(gap)) if n_episodes else 0.0,
    }
    return {
        "start_image": starts, "end_image": ends, "end_state": end_state,
        "plan_continuous": plans_c, "plan_index": plans_i, "goal": goals,
        "success": success, "log_reward": log_reward,
        "episode_index": np.arange(first_index, first_index + n_episodes),
        # The LAST `N_VAL_DEMONSTRATIONS` indices are validation, so the training set is a prefix
        # and `tab:robust`'s right half nests (ESC-017 item 4). Computed from the absolute index,
        # not from the position in this shard, so sharding cannot move the split.
        "is_train": np.arange(first_index, first_index + n_episodes) < N_TRAIN_DEMONSTRATIONS,
        "_stats": stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--action-sigma", type=float, required=True,
                    help="one of app:tasks's {0, 0.1, 0.2, 0.3, 0.5}; its own dataset")
    ap.add_argument("--n-episodes", type=int, default=DEFAULT_EPISODES,
                    help=f"default {DEFAULT_EPISODES} = {N_TRAIN_DEMONSTRATIONS} training "
                         f"+ {N_VAL_DEMONSTRATIONS} validation (ESC-017 items 2 and 4)")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0, help="appended by fir_cpu_array.sbatch")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--data-root", default=None,
                    help="default $SCRATCH_DIR/data/pusht_pixel, else data/pusht_pixel")
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else (
        Path(os.environ["SCRATCH_DIR"]) / "data/pusht_pixel" if os.environ.get("SCRATCH_DIR")
        else Path("data/pusht_pixel"))
    per_shard, rem = divmod(args.n_episodes, args.n_shards)
    if rem:
        raise SystemExit(f"--n-episodes {args.n_episodes} is not a multiple of "
                         f"--n-shards {args.n_shards}")
    first = args.shard * per_shard
    print(f"[pusht-pixel-data] sigma={args.action_sigma:g} seed={args.data_seed}: "
          f"{per_shard} episodes [{first}, {first + per_shard}) in shard {args.shard} of "
          f"{args.n_shards} -> {root}")
    if args.dry_run:
        return

    # The horizon goes into the base config BEFORE PixelPushTConfig validates it, rather than being
    # written in afterwards: `__post_init__` is the only place that checks the single pusher and the
    # resolution, and a value set after it would not be checked at all.
    cfg = PixelPushTConfig(base=PushTConfig(n_pushers=1,
                                           block_frictionloss=PIXEL_BLOCK_FRICTIONLOSS,
                                           horizon=int(args.horizon)),
                           action_sigma=args.action_sigma)
    t0 = time.time()
    cpu0 = resource.getrusage(resource.RUSAGE_SELF).ru_utime
    data = generate(per_shard, first, cfg, args.data_seed)
    stats = data.pop("_stats")
    wall = time.time() - t0
    cpu = resource.getrusage(resource.RUSAGE_SELF).ru_utime - cpu0

    out = (root / f"sigma_{float(args.action_sigma):g}" / f"seed_{int(args.data_seed)}"
           / f"shard_{args.shard}.npz")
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
    config = {
        "task": "pusht_pixel", "action_sigma": args.action_sigma,
        "resolution": PIXEL_RESOLUTION, "block_frictionloss": PIXEL_BLOCK_FRICTIONLOSS,
        "n_pushers": cfg.base.n_pushers, "horizon": int(args.horizon),
        "data_seed": args.data_seed, "n_episodes": args.n_episodes,
        "n_shards": args.n_shards, "shard": args.shard,
        "n_train_demonstrations": N_TRAIN_DEMONSTRATIONS,
        "n_val_demonstrations": N_VAL_DEMONSTRATIONS,
        # What the demonstrator is, and what it is not: `reference_plan` is PushT-2's own scripted
        # pusher, so the data is the task's notion of a solution rather than a second policy. It is
        # NOT an optimality oracle and no reference reward is taken from it.
        "demonstrator": "reference_plan", "stored_actions": "commanded",
        "measurements_stored": ["state", "image"], "measurement_chosen": None,
        "escalation": "ESC-017",
    }
    # The experiment name carries `(sigma, data_seed)` and the seed slot carries the shard, so a
    # record's path mirrors its shard's path on disk. `save_result` lays a record down at
    # `<root>/<experiment>/<task>/<method>/seed_<n>.json` and `<n>` is the only integer in it, so
    # with a bare "pusht-pixel-data" every (sigma, seed) pair of the same shard index resolved to
    # ONE file: generating `tab:robust`'s 5 sigmas x 10 seeds would have left 1 record of 50, the
    # other 49 silently overwritten. Nothing would have failed -- `action_sigma` and `data_seed`
    # are in each record's `config`, so the one survivor looks complete -- and the per-sigma
    # measurements would be gone, including `clipped_fraction_mean`, which RISES with sigma and is
    # the number that says the noise is reaching the actions at all.
    experiment = (f"pusht-pixel-data/sigma_{float(args.action_sigma):g}"
                  f"/seed_{int(args.data_seed)}")
    save_result(args.results_root, experiment, "PixelPushT", "reference_plan",
                args.shard, metrics, config, device="cpu", wall_time_s=wall,
                extra={"shard_path": anonymise_path(out)})
    print(f"[pusht-pixel-data] {per_shard} episodes in {wall:.1f}s "
          f"({metrics['cpu_seconds_per_episode'] * 1e3:.0f} ms CPU each), "
          f"data SR={stats['success_rate_of_the_data']:.3f}, "
          f"clipped={stats['clipped_fraction_mean']:.3f}, "
          f"grid gap={stats['discretisation_gap_mean']:.3f} -> {out}")


if __name__ == "__main__":
    main()

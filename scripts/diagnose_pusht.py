#!/usr/bin/env python
"""Calibrate PushT-2's contact constants against the one sentence that is not a number.

`app:tasks` says "Two pushers, block mass 1.8 (**one pusher cannot succeed in the step budget**)".
Mass 1.8 is stated and held fixed; whether one pusher can succeed is a property of the force limit,
the block's damping and the horizon, none of which the appendix gives. This script measures the
two sides of that sentence so D-27 can be set from numbers instead of guessed:

* `--mode reach`: the furthest a straight push moves the block in the whole budget, with one
  pusher and with two. One pusher must not be able to cover `goal_min - success_radius`; two must
  comfortably cover `goal_max`.
* `--mode sr`: success rate of a best-of-K search over perturbed reference plans, with one pusher
  and with two, on the real episode distribution. The target is 0 for one pusher and clearly
  above 0 for two.
* `--mode sweep`: the reach, twice over. First with **no** Coulomb friction, over a grid of
  `(pusher_force, block_damping)`: two pushers' advantage is a factor of ~1.95 everywhere, because
  twice the force into a linearly damped block is twice the velocity. Then over
  `(pusher_force, block_frictionloss)` at the committed damping, where a threshold between one
  pusher's force limit and two pushers' sum turns that factor into a step.
* `--mode window`: the quantity the goal band has to fit inside -- the *largest* displacement one
  pusher achieves over a best-of-K search (the band must start above that plus the success radius)
  against the *median* two pushers achieve (the band must end below that, or the task is hopeless
  for every method). Run with and without `reference_plan`'s approach detour, which is what the
  detour is for.

Written under `results/_smoke/`: a calibration, not an experiment.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from dataclasses import replace

import numpy as np

from latentflow.envs.pusht import (
    PushT2,
    PushTConfig,
    PushTState,
    reference_plan,
)
from latentflow.utils.results import save_result

FORCES = (2.0, 3.0, 4.0, 5.0)
DAMPINGS = (20.0, 40.0, 80.0)          # the viscous-only grid, at frictionloss 0
FRICTIONLOSSES = (0.0, 2.0, 4.3, 6.0)  # the Coulomb grid, at the committed damping


def straight_push_reach(cfg: PushTConfig) -> dict:
    """How far does a straight push move the block over the whole budget, with 1 and with 2?

    The pushers start just behind the T's stem, square on, which is the best case for a straight
    push: whatever this cannot reach, no plan can.
    """
    out = {}
    for n in (1, 2):
        env = PushT2(replace(cfg, n_pushers=n))
        # a single pusher pushes on the centre line; two straddle it
        ys = [0.0] if n == 1 else [-0.045, 0.045]
        state = PushTState(block_pose=np.zeros(3), block_vel=np.zeros(3),
                           pusher_pos=np.array([[-0.10, y] for y in ys]),
                           pusher_vel=np.zeros((n, 2)))
        plan = np.tile([[1.0, 0.0]] * n, (cfg.horizon, 1, 1))
        end, _ = env.rollout(state, plan)
        out[f"reach_{n}_pusher"] = float(end.block_pose[0])
        out[f"spin_{n}_pusher"] = float(abs(end.block_pose[2]))
    out["reach_ratio"] = out["reach_2_pusher"] / max(out["reach_1_pusher"], 1e-9)
    return out


def search_sr(cfg: PushTConfig, n_pushers: int, episodes: int, k: int, seed: int = 0) -> dict:
    """Success rate of best-of-`k` perturbed reference plans -- a stand-in for "any method".

    `app:metrics` defines `R*` on this task as "the best-known reward: the maximum over all
    methods of a 10x-budget search", so a best-of-K search is the right probe for *can* a
    configuration succeed, rather than any one planner's skill.
    """
    env = PushT2(replace(cfg, n_pushers=n_pushers))
    rng = np.random.default_rng(seed)
    hits, best_d = 0, []
    for _ in range(episodes):
        state, goal = env.sample_episode(rng)
        d_best, ok = np.inf, False
        for j in range(k):
            plan = (reference_plan(env, state, goal) if j == 0
                    else reference_plan(env, state, goal, rng=rng, epsilon=0.35))
            end, _ = env.rollout(state, plan)
            d = float(np.linalg.norm(end.block_pose[:2] - goal))
            d_best = min(d_best, d)
            ok = ok or env.success(end, goal)
        hits += int(ok)
        best_d.append(d_best)
    return {f"sr_{n_pushers}_pusher": hits / episodes,
            f"best_distance_median_{n_pushers}_pusher": float(np.median(best_d)),
            f"best_distance_min_{n_pushers}_pusher": float(np.min(best_d))}


def push_window(cfg: PushTConfig, n_pushers: int, episodes: int, k: int, seed: int = 0,
                detour: bool = True) -> dict:
    """Per episode, the furthest a best-of-`k` search drives the block *towards* the goal.

    The goal itself is replaced by a far-away point in the same direction, so the search is asked
    for displacement rather than for accuracy: that is the quantity the goal band has to fit
    between. Returns the max over episodes (what one pusher must not exceed) and the median (what
    two pushers must comfortably cover).
    """
    env = PushT2(replace(cfg, n_pushers=n_pushers))
    rng = np.random.default_rng(seed)
    per_episode = []
    for _ in range(episodes):
        state, goal = env.sample_episode(rng)
        block = np.asarray(state.block_pose[:2], dtype=float)
        u = (goal - block) / np.linalg.norm(goal - block)
        far = block + 1.0 * u                       # "push as far that way as you can"
        best = 0.0
        for j in range(k):
            plan = (reference_plan(env, state, far, detour=detour) if j == 0
                    else reference_plan(env, state, far, rng=rng, epsilon=0.3, detour=detour))
            end, _ = env.rollout(state, plan)
            best = max(best, float(np.dot(end.block_pose[:2] - block, u)))
        per_episode.append(best)
    tag = f"{n_pushers}_pusher" + ("" if detour else "_no_detour")
    return {f"displacement_max_{tag}": float(np.max(per_episode)),
            f"displacement_median_{tag}": float(np.median(per_episode)),
            f"displacement_min_{tag}": float(np.min(per_episode))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="reach",
                    choices=("reach", "sr", "sweep", "window"))
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("-k", "--best-of", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--force", type=float, default=None, help="override pusher_force")
    ap.add_argument("--damping", type=float, default=None, help="override block_damping")
    ap.add_argument("--frictionloss", type=float, default=None,
                    help="override block_frictionloss; 0 is the viscous-only model")
    ap.add_argument("--goal-min", type=float, default=None)
    ap.add_argument("--goal-max", type=float, default=None)
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing calibration record for these constants. NOT --force, "
                         "which already overrides `pusher_force` -- the collision is why this flag "
                         "is spelt out")
    args = ap.parse_args()
    base = PushTConfig()
    for field, value in (("horizon", args.horizon), ("pusher_force", args.force),
                         ("block_damping", args.damping),
                         ("block_frictionloss", args.frictionloss), ("goal_min", args.goal_min),
                         ("goal_max", args.goal_max)):
        if value is not None:
            base = replace(base, **{field: value})
    t0, metrics = time.time(), {}
    need_one = base.goal_min - base.success_radius     # one pusher must not reach this far
    need_two = base.goal_max                           # two must reach at least this far
    print(f"budget T={base.horizon}, goal band [{base.goal_min}, {base.goal_max}], "
          f"success radius {base.success_radius}: one pusher must stay under {need_one:.3f}, "
          f"two must pass {need_two:.3f}")

    if args.mode in ("reach", "sweep"):
        print(f"\n{'force':>7} {'damping':>8} {'fricloss':>9} {'reach 1':>9} {'reach 2':>9} "
              f"{'ratio':>7} {'spin 1':>7} {'one fails':>10} {'two can':>8}")
        grid = ([(base.pusher_force, base.block_damping, base.block_frictionloss)]
                if args.mode == "reach" else
                # viscous only: the 1.95 factor, then Coulomb: the step
                [(f, d, 0.0) for f in FORCES for d in DAMPINGS]
                + [(f, base.block_damping, k) for f in FORCES for k in FRICTIONLOSSES])
        for force, damping, friction in grid:
            cfg = replace(base, pusher_force=force, block_damping=damping,
                          block_frictionloss=friction)
            out = straight_push_reach(cfg)
            tag = f"f{force:g}_d{damping:g}_k{friction:g}_T{base.horizon}"
            for key, value in out.items():
                metrics[f"{key}_{tag}"] = value
            print(f"{force:7.2f} {damping:8.1f} {friction:9.2f} {out['reach_1_pusher']:9.4f} "
                  f"{out['reach_2_pusher']:9.4f} {out['reach_ratio']:7.2f} "
                  f"{out['spin_1_pusher']:7.3f} "
                  f"{'yes' if out['reach_1_pusher'] < need_one else 'NO':>10} "
                  f"{'yes' if out['reach_2_pusher'] > need_two else 'NO':>8}", flush=True)

    if args.mode in ("sr", "sweep"):
        print(f"\nbest-of-{args.best_of} over {args.episodes} episodes, "
              f"committed constants (force {base.pusher_force:g}, "
              f"damping {base.block_damping:g}, T {base.horizon})")
        for n in (1, 2):
            out = search_sr(base, n, args.episodes, args.best_of)
            metrics.update(out)
            print(f"  {n} pusher{'s' if n > 1 else ' '}: SR {out[f'sr_{n}_pusher']:.3f}  "
                  f"best distance median {out[f'best_distance_median_{n}_pusher']:.4f}  "
                  f"min {out[f'best_distance_min_{n}_pusher']:.4f}", flush=True)

    if args.mode == "window":
        print(f"\nbest-of-{args.best_of} displacement over {args.episodes} episodes, T="
              f"{base.horizon}, force {base.pusher_force:g}, damping {base.block_damping:g}")
        print(f"{'detour':>8} {'one max':>9} {'one med':>9} {'two med':>9} {'two min':>9} "
              f"{'window':>18} {'':>5}")
        for detour in (True, False):
            one = push_window(base, 1, args.episodes, args.best_of, detour=detour)
            two = push_window(base, 2, args.episodes, args.best_of, detour=detour)
            metrics.update(one)
            metrics.update(two)
            tag1 = "1_pusher" + ("" if detour else "_no_detour")
            tag2 = "2_pusher" + ("" if detour else "_no_detour")
            lo = one[f"displacement_max_{tag1}"] + base.success_radius
            hi = two[f"displacement_median_{tag2}"]
            metrics[f"window_low_{'detour' if detour else 'no_detour'}"] = lo
            metrics[f"window_high_{'detour' if detour else 'no_detour'}"] = hi
            print(f"{detour!s:>8} {one[f'displacement_max_{tag1}']:9.4f} "
                  f"{one[f'displacement_median_{tag1}']:9.4f} "
                  f"{two[f'displacement_median_{tag2}']:9.4f} "
                  f"{two[f'displacement_min_{tag2}']:9.4f} "
                  f"({lo:.3f}, {hi:.3f}) {'OPEN' if lo < hi else 'empty':>5}", flush=True)

    # **Refuse to overwrite a committed calibration** (VERIFY on PR #94, and it bit both of us
    # within an hour). The results path is keyed on the CONSTANTS alone -- mode, horizon, force,
    # damping, frictionloss and the goal band -- and not on `--episodes`, `--best-of`, the date or
    # the machine. So anyone who reproduces a figure from this script by running the documented
    # command **silently replaces the record it came from**, and a reproduction at lower power
    # replaces a stronger measurement with a weaker one that agrees, which is the version of
    # PROTOCOL.md 5.12 that leaves no trace because the number does not change. D-27's calibration
    # record was created on 2026-12-12 at 60 episodes and best-of-192 and is cited by report 080 and
    # DEV-025; it is not a scratch file.
    out = (pathlib.Path(args.results_root) / "pusht-calibration" / "PushT-2"
           / (f"straight_push_{args.mode}_T{base.horizon}"
              f"_f{base.pusher_force:g}_d{base.block_damping:g}"
              f"_k{base.block_frictionloss:g}"
              f"_g{base.goal_min:g}-{base.goal_max:g}") / "seed_0.json")
    if out.exists() and not args.overwrite:
        prior = json.loads(out.read_text())
        raise SystemExit(
            f"refusing to overwrite {out}\n"
            f"  it holds a calibration created {prior.get('created')} at "
            f"episodes={prior.get('config', {}).get('episodes')} "
            f"best_of={prior.get('config', {}).get('best_of')}, against this run's "
            f"episodes={args.episodes} best_of={args.best_of}.\n"
            f"  The path is keyed on the constants alone, so a reproduction lands on the same file.\n"
            f"  Compare the printed numbers with that record and leave it alone, or pass\n"
            f"  --results-root somewhere else. --overwrite replaces it deliberately.")

    path = save_result(args.results_root, "pusht-calibration", "PushT-2",
                       f"straight_push_{args.mode}_T{base.horizon}"
                       f"_f{base.pusher_force:g}_d{base.block_damping:g}"
                       f"_k{base.block_frictionloss:g}"
                       f"_g{base.goal_min:g}-{base.goal_max:g}", 0, metrics,
                       {"mode": args.mode, "episodes": args.episodes, "best_of": args.best_of,
                        "forces": list(FORCES), "dampings": list(DAMPINGS),
                        "frictionlosses": list(FRICTIONLOSSES),
                        "pusher_force": base.pusher_force,
                        "block_damping": base.block_damping,
                        "block_frictionloss": base.block_frictionloss,
                        "block_mass": base.block_mass, "horizon": base.horizon,
                        "goal_min": base.goal_min, "goal_max": base.goal_max,
                        "success_radius": base.success_radius,
                        "note": "D-27 calibration of app:tasks' 'one pusher cannot succeed'"},
                       device="cpu", wall_time_s=time.time() - t0)
    print(f"-> {path}")


if __name__ == "__main__":
    main()

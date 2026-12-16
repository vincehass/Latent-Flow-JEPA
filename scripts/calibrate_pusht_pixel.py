#!/usr/bin/env python
"""Recalibrate pixel Push-T's block friction so one pusher can succeed (ESC-015, instruction 019 §4).

`app:tasks` specifies pixel Push-T as "As PushT-2 with a single pusher". PushT-2's own calibration
(D-27) exists to make the appendix's other sentence true -- "one pusher cannot succeed in the step
budget" -- and it does that with Coulomb friction: `block_frictionloss = 4.3` against a single
pusher's `pusher_force = 4.0`. Inherited unchanged, those two sentences contradict each other on a
task that has exactly one pusher: every cell of `tab:robust` would be 0.00 for every method and the
table would measure nothing about observations or noise, which is what it exists to measure.

Vincent answered ESC-015 on 2026-12-16 by keeping one pusher and 64x64 RGB and recalibrating the
friction. This script is that calibration, and it is deliberately the **same procedure as D-27**,
one knob at a time:

* `block_frictionloss` over {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5}, and nothing else. Mass 1.8,
  `pusher_force` 4.0, horizon 16, the goal annulus [0.13, 0.17], the success radius 0.05 and both
  damping terms are held at PushT-2's values, so the two tasks differ in exactly one number and
  `tab:robust` stays a statement about observations rather than about a second environment.
* At each value, 60 episodes of a best-of-96 search over perturbed reference plans -- `app:metrics`
  defines `R*` here as "the maximum over all methods of a 10x-budget search", so a best-of-K search
  is the right probe for *can this configuration be solved* rather than any one planner's skill --
  plus the scripted `reference_plan` demonstrator alone on 20 episodes at sigma 0, which is what
  `tab:robust`'s right half draws its demonstrations from and so has to be able to succeed too.
* The chosen value is the **largest** friction whose one-pusher best-of-96 SR reaches 0.5: closest
  to PushT-2's physics, while leaving enough room above the floor for planners to differ. If no
  value reaches 0.5 the script says so and reports the best one rather than widening the grid.

Rollouts go through `PixelPushT`, not through `PushT2` with one pusher: it is the environment the
task will actually run, its `action_sigma` is 0 here, and `rollout` renders nothing, so the pixels
cost nothing to leave in the loop. The plans come from `env.base` because `reference_plan` reads a
`PushTConfig`.

    python scripts/calibrate_pusht_pixel.py
    python scripts/calibrate_pusht_pixel.py --episodes 10 --best-of 16   # a smoke pass

Written under `results/_smoke/pusht-calibration/PixelPushT/`: a calibration, not an experiment.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np

from latentflow.envs.pusht import PushTConfig, reference_plan
from latentflow.envs.pusht_pixel import PixelPushT, PixelPushTConfig, single_pusher_can_move_block
from latentflow.utils.results import save_result

# ORCHESTRATOR instruction 019 §4, verbatim. Not a search range to be widened: if nothing here
# reaches the floor, that is the finding.
FRICTIONLOSSES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
SR_FLOOR = 0.5
EPISODES = 60
BEST_OF = 96
DEMO_EPISODES = 20
SEARCH_EPSILON = 0.35       # as `scripts/diagnose_pusht.py::search_sr`, so the two are comparable

# What D-27 fixed and this calibration does not touch. Asserted below rather than trusted, because
# a change to `PushTConfig`'s defaults would otherwise move pixel Push-T silently.
HELD_FIXED = {"block_mass": 1.8, "pusher_force": 4.0, "horizon": 16,
              "goal_min": 0.13, "goal_max": 0.17, "success_radius": 0.05}


def pixel_env(frictionloss: float, horizon: int | None = None) -> PixelPushT:
    """Pixel Push-T at one friction value, every other constant at PushT-2's."""
    base = PushTConfig(n_pushers=1, block_frictionloss=float(frictionloss))
    if horizon is not None:
        base = replace(base, horizon=int(horizon))
    return PixelPushT(PixelPushTConfig(base=base, action_sigma=0.0))


def check_held_fixed(cfg: PushTConfig) -> None:
    """Refuse to calibrate if anything but the friction has moved away from D-27."""
    wrong = {k: (getattr(cfg, k), v) for k, v in HELD_FIXED.items() if getattr(cfg, k) != v}
    if wrong:
        raise SystemExit(
            f"instruction 019 §4 holds every D-27 constant but the friction fixed, and these have "
            f"moved (got, expected): {wrong}. Fix the config or amend D-27 before recalibrating; "
            f"a friction chosen against other constants says nothing about the task that will run.")


def search_sr(env: PixelPushT, episodes: int, k: int, seed: int = 0) -> dict:
    """Success rate of a best-of-`k` search over perturbed reference plans, one pusher.

    Plan 0 is the unperturbed demonstrator and the rest are epsilon-perturbed, exactly as
    `scripts/diagnose_pusht.py::search_sr` does it for PushT-2, so the two calibrations' numbers
    can be read side by side.
    """
    rng = np.random.default_rng(seed)
    hits, best_d, first_hits = 0, [], 0
    for _ in range(episodes):
        state, goal = env.sample_episode(rng)
        d_best, ok = np.inf, False
        for j in range(k):
            plan = (reference_plan(env.base, state, goal) if j == 0
                    else reference_plan(env.base, state, goal, rng=rng, epsilon=SEARCH_EPSILON))
            end, _ = env.rollout(state, plan)
            d_best = min(d_best, float(np.linalg.norm(end.block_pose[:2] - goal)))
            hit = env.success(end, goal)
            first_hits += int(hit and j == 0)
            ok = ok or hit
        hits += int(ok)
        best_d.append(d_best)
    return {"sr_1_pusher": hits / episodes,
            "sr_1_pusher_plan0": first_hits / episodes,
            "best_distance_median_1_pusher": float(np.median(best_d)),
            "best_distance_min_1_pusher": float(np.min(best_d)),
            "best_distance_max_1_pusher": float(np.max(best_d)),
            "episodes": int(episodes), "best_of": int(k)}


def demonstrator_sr(env: PixelPushT, episodes: int, seed: int = 1000) -> dict:
    """The scripted `reference_plan` alone, no search, at sigma 0.

    `tab:robust`'s right half trains on {1..500} end-point-only demonstrations, and
    `make_demonstrations` draws them from this plan. A friction at which the search succeeds but
    the demonstrator never does would leave that half of the table with nothing to learn from, so
    it is measured here rather than discovered later. A different seed from the search, so the two
    numbers are not the same episodes twice.
    """
    rng = np.random.default_rng(seed)
    hits, dists = 0, []
    for _ in range(episodes):
        state, goal = env.sample_episode(rng)
        end, _ = env.rollout(state, reference_plan(env.base, state, goal))
        hits += int(env.success(end, goal))
        dists.append(float(np.linalg.norm(end.block_pose[:2] - goal)))
    return {"demo_sr": hits / episodes, "demo_distance_median": float(np.median(dists)),
            "demo_distance_min": float(np.min(dists)), "demo_episodes": int(episodes)}


def measure(frictionloss: float, episodes: int, best_of: int, demo_episodes: int,
            seed: int = 0) -> dict:
    """Everything measured at one friction value."""
    env = pixel_env(frictionloss)
    check_held_fixed(env.base.cfg)
    out = {"block_frictionloss": float(frictionloss)}
    out.update(search_sr(env, episodes, best_of, seed=seed))
    out.update(demonstrator_sr(env, demo_episodes))
    moved = single_pusher_can_move_block(env)
    out["straight_push_displacement"] = moved["block_displacement"]
    out["straight_push_moved"] = float(moved["moved"])
    return out


def choose(rows: list[dict], floor: float = SR_FLOOR) -> tuple[dict, bool]:
    """The largest friction reaching the floor; otherwise the best SR there is.

    Returns `(row, reached_floor)`. The second value is what the build report has to print: a
    chosen value that did not reach the floor is a finding about the grid, not a calibration.
    """
    eligible = [r for r in rows if r["sr_1_pusher"] >= floor]
    if eligible:
        return max(eligible, key=lambda r: r["block_frictionloss"]), True
    return max(rows, key=lambda r: (r["sr_1_pusher"], -r["block_frictionloss"])), False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("-k", "--best-of", type=int, default=BEST_OF)
    ap.add_argument("--demo-episodes", type=int, default=DEMO_EPISODES)
    ap.add_argument("--frictionloss", type=float, nargs="*", default=None,
                    help="override the grid. For a smoke pass only: the grid is instruction "
                         "019 §4's and the chosen value has to come from it.")
    ap.add_argument("--results-root", default="results/_smoke")
    args = ap.parse_args()

    grid = tuple(args.frictionloss) if args.frictionloss else FRICTIONLOSSES
    off_grid = sorted(set(grid) - set(FRICTIONLOSSES))
    t0 = time.time()
    print(f"pixel Push-T friction calibration: {len(grid)} values x {args.episodes} episodes x "
          f"best-of-{args.best_of}, plus {args.demo_episodes} demonstrator episodes at sigma 0")
    print(f"{'friction':>9} {'SR best-of':>11} {'SR plan0':>9} {'demo SR':>8} "
          f"{'d median':>9} {'d min':>8} {'push':>8}  floor {SR_FLOOR:g}")
    rows = []
    for friction in grid:
        row = measure(friction, args.episodes, args.best_of, args.demo_episodes)
        rows.append(row)
        print(f"{friction:9.2f} {row['sr_1_pusher']:11.3f} {row['sr_1_pusher_plan0']:9.3f} "
              f"{row['demo_sr']:8.3f} {row['best_distance_median_1_pusher']:9.4f} "
              f"{row['best_distance_min_1_pusher']:8.4f} "
              f"{row['straight_push_displacement']:8.4f}  "
              f"{'reaches' if row['sr_1_pusher'] >= SR_FLOOR else 'under'}", flush=True)
        save_result(args.results_root, "pusht-calibration", "PixelPushT",
                    f"one_pusher_bestof{args.best_of}_k{friction:g}", 0, row,
                    {"block_frictionloss": float(friction), "episodes": args.episodes,
                     "best_of": args.best_of, "demo_episodes": args.demo_episodes,
                     "search_epsilon": SEARCH_EPSILON, "action_sigma": 0.0,
                     **HELD_FIXED,
                     "note": "ESC-015 / instruction 019 §4 recalibration of pixel Push-T friction"},
                    device="cpu", wall_time_s=time.time() - t0)

    chosen, reached = choose(rows)
    print(f"\nchosen block_frictionloss = {chosen['block_frictionloss']:g} "
          f"(one-pusher best-of-{args.best_of} SR {chosen['sr_1_pusher']:.3f}, "
          f"demonstrator SR {chosen['demo_sr']:.3f})")
    if not reached:
        print(f"*** NO value in the grid reaches SR {SR_FLOOR:g}. The value above is the highest SR "
              f"in the grid and instruction 019 §4 says to report that rather than widen the grid.")
    if off_grid:
        print(f"*** grid overridden with off-grid values {off_grid}: a smoke pass, not the "
              f"calibration. Do not read a chosen value out of this run.")

    summary = {"chosen_block_frictionloss": chosen["block_frictionloss"],
               "chosen_sr_1_pusher": chosen["sr_1_pusher"],
               "chosen_demo_sr": chosen["demo_sr"],
               "reached_floor": float(reached), "sr_floor": SR_FLOOR,
               "n_values_reaching_floor": float(sum(r["sr_1_pusher"] >= SR_FLOOR for r in rows)),
               **{f"sr_1_pusher_k{r['block_frictionloss']:g}": r["sr_1_pusher"] for r in rows},
               **{f"demo_sr_k{r['block_frictionloss']:g}": r["demo_sr"] for r in rows}}
    path = save_result(args.results_root, "pusht-calibration", "PixelPushT",
                       f"chosen_bestof{args.best_of}", 0, summary,
                       {"grid": list(grid), "episodes": args.episodes, "best_of": args.best_of,
                        "demo_episodes": args.demo_episodes, "sr_floor": SR_FLOOR,
                        "off_grid_values": off_grid, **HELD_FIXED,
                        "note": "ESC-015 / instruction 019 §4: the chosen value and the whole grid"},
                       device="cpu", wall_time_s=time.time() - t0,
                       extra={"rows": rows})
    print(f"-> {path}")
    print(json.dumps({"chosen": chosen["block_frictionloss"], "reached_floor": reached}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

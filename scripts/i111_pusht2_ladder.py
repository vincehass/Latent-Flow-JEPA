#!/usr/bin/env python3
"""Instruction 111's ladder on PushT-2: every row of section 2, measured here.

**Why a standalone script and not a `scripts/run.py` flag.** Instruction 058 section 3 stands --
"do not add a field, a flag or an arm" -- and none of these rows is an arm: they are the planner's
floor and ceiling, fixed on the true model before any learned model is scored (RULES R5) and read
from the simulator rather than from a checkpoint. Nothing here trains anything.

The rows, all with the TRUE simulator scoring and BLIND uniform proposals:

| row | protocol | imagined sub-steps an episode |
|---|---|---|
| `random_128` | open loop, best of 128 | 2,048 |
| `random_1000` | open loop, best of 1000 | 16,000 |
| `cem_open_loop` | open loop, section 3's CEM over the whole horizon | 6,144 |
| `floor` | closed loop, scorer carrying no information (R2) | 27,648 |
| `ceiling` | closed loop, true simulator from the exact state (R3) | 27,648 |
| `ceiling_noisy_obs` | closed loop, true dynamics from a noisy observation | 27,648 |

`cem_open_loop` is the load-bearing one: CEM with a perfect model and no replanning is what
instruction 111 section 2 measured at 0.000, and that is what accounts for LF-CEM's sixty records
at zero without any appeal to the model.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latentflow.envs.pusht import N_ACTIONS, PushT2, PushTConfig
from latentflow.eval.pusht2 import (
    evaluate_pusht2,
    evaluate_pusht2_closed_loop,
    make_pusht2_episodes,
    pusht2_metrics,
)
from latentflow.eval.pusht2_ladder import (
    CLOSED_LOOP,
    imagined_substeps,
    noisy_state_scorer,
    receding_cem_act_fn,
    true_state_scorer,
    uninformative_scorer,
)
from latentflow.planners.cem import CEMConfig, CEMPlanner
from latentflow.stats.aggregate import ALPHA, N_BOOT, paired_difference_ci
from latentflow.utils.results import save_result
from latentflow.utils.seed import derive_seed, make_rng

ROWS = ("random_128", "random_1000", "cem_open_loop", "floor", "ceiling", "ceiling_noisy_obs")


def _best_of_random(env, n_plans: int, eval_seed: int):
    """Open loop, blind uniform proposals, the true simulator picking the best of `n_plans`."""
    def plan_fn(ep):
        rng = make_rng(eval_seed, "i111-random", ep.index, int(n_plans))
        plans = rng.integers(0, N_ACTIONS, size=(int(n_plans), env.cfg.horizon, env.cfg.n_pushers))
        scores = [float(env.log_reward(env.rollout_discrete(ep.state, p)[0], ep.goal))
                  for p in plans]
        return plans[int(np.argmax(scores))]
    return plan_fn, int(n_plans) * int(env.cfg.horizon)


def _cem_open_loop(env, eval_seed: int):
    """Section 3's CEM, once, over the whole horizon: the row that clears LF-CEM's sixty zeros."""
    s = CLOSED_LOOP
    cfg = CEMConfig(horizon=int(env.cfg.horizon), n_agents=int(env.cfg.n_pushers),
                    space="categorical",
                    action_sizes=tuple([int(s.n_actions)] * int(env.cfg.n_pushers)),
                    population=int(s.candidates), iterations=int(s.iterations),
                    elite_fraction=s.elite_fraction, smoothing=float(s.smoothing),
                    variance_floor=float(s.variance_floor), execution="best_elite")

    def plan_fn(ep):
        gen = torch.Generator().manual_seed(
            derive_seed(int(eval_seed), "i111-cem-open", int(ep.index)))

        def log_reward_fn(plans):
            out = [float(env.log_reward(env.rollout_discrete(ep.state, p)[0], ep.goal))
                   for p in plans.cpu().numpy()]
            return torch.as_tensor(out, dtype=torch.float64)
        return CEMPlanner(cfg).plan(log_reward_fn, device=None, generator=gen)["plan"].numpy()
    return plan_fn, int(s.iterations) * int(s.candidates) * int(env.cfg.horizon)


def run_row(row: str, env, episodes, eval_seed: int) -> dict:
    t0 = time.time()
    spent: list[int] = []
    if row == "random_128":
        plan_fn, predicted = _best_of_random(env, 128, eval_seed)
        outcome = evaluate_pusht2(episodes, plan_fn, env)
    elif row == "random_1000":
        plan_fn, predicted = _best_of_random(env, 1000, eval_seed)
        outcome = evaluate_pusht2(episodes, plan_fn, env)
    elif row == "cem_open_loop":
        plan_fn, predicted = _cem_open_loop(env, eval_seed)
        outcome = evaluate_pusht2(episodes, plan_fn, env)
    else:
        scorer = {"floor": uninformative_scorer(eval_seed),
                  "ceiling": true_state_scorer(env),
                  "ceiling_noisy_obs": noisy_state_scorer(env)}[row]
        act = receding_cem_act_fn(scorer, env.cfg.n_pushers, plan_seed=eval_seed, budget=spent)
        outcome = evaluate_pusht2_closed_loop(episodes, act, env, execute=CLOSED_LOOP.execute)
        predicted = imagined_substeps(int(env.cfg.horizon))
    wall = time.time() - t0
    out = {"row": row, "eval_seed": int(eval_seed), "wall_time_s": float(wall),
           "imagined_substeps_predicted": int(predicted),
           "closed_loop": row in ("floor", "ceiling", "ceiling_noisy_obs"),
           "per_episode_success": [bool(b) for b in outcome["success"]],
           "per_episode_log_reward": [float(v) for v in outcome["log_reward"]],
           **pusht2_metrics(outcome)}
    if spent:
        out["imagined_substeps_measured_per_episode"] = int(sum(spent) / len(episodes))
    if "n_replans" in outcome:
        out["n_replans"] = int(np.mean(outcome["n_replans"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--rows", nargs="+", default=list(ROWS), choices=list(ROWS))
    ap.add_argument("--experiment", default="i111_pusht2_ladder")
    ap.add_argument("--results-root", default="results")
    args = ap.parse_args()

    env = PushT2(PushTConfig())
    t_all = time.time()
    rows: list[dict] = []
    for eval_seed in args.eval_seeds:
        episodes = make_pusht2_episodes(env, int(eval_seed), n_episodes=int(args.episodes))
        for row in args.rows:
            got = run_row(row, env, episodes, int(eval_seed))
            rows.append(got)
            print(f"  {row:18s} seed {eval_seed}  SR {got['success_rate']:.4f}  "
                  f"noop {got['success_rate_noop']:.4f}  {got['wall_time_s']:7.1f}s", flush=True)

    # The pass rule's shape, on the rungs themselves: ceiling against floor, paired on episode.
    paired = {}
    for eval_seed in args.eval_seeds:
        by = {r["row"]: r for r in rows if r["eval_seed"] == eval_seed}
        if {"ceiling", "floor"} <= set(by):
            a = np.asarray(by["ceiling"]["per_episode_success"], dtype=float)
            b = np.asarray(by["floor"]["per_episode_success"], dtype=float)
            point, lo, hi = paired_difference_ci(a, b, n_boot=N_BOOT, alpha=ALPHA, seed=0)
            paired[f"ceiling_minus_floor_seed_{eval_seed}"] = {
                "point": float(point), "lo": float(lo), "hi": float(hi),
                "n_episodes": len(a)}

    wall = time.time() - t_all
    metrics = {f"success_rate__{r['row']}__seed{r['eval_seed']}": r["success_rate"] for r in rows}
    metrics["n_rows"] = len(rows)
    metrics["n_episodes"] = int(args.episodes)
    path = save_result(
        Path(args.results_root), args.experiment, "PushT-2", "planner_ladder", 0,
        metrics=metrics,
        config={"settings": CLOSED_LOOP.__dict__, "eval_seeds": list(args.eval_seeds),
                "episodes": int(args.episodes), "rows": list(args.rows),
                "horizon": int(env.cfg.horizon), "n_pushers": int(env.cfg.n_pushers),
                "success_radius": float(env.cfg.success_radius), "sigma": float(env.cfg.sigma)},
        device="cpu", wall_time_s=float(wall),
        extra={"rows": rows, "paired": paired,
               "claims": {
                   "this_is_the_planner_not_a_method":
                       "Every row is scored by the true simulator or by nothing. No learned model "
                       "has been run under this planner, and 0.650 is the perfect-model figure: it "
                       "does not show that ours, or any baseline, rises above zero (section 7).",
                   "the_ceiling_is_the_true_dynamics_and_the_true_state":
                       "not 'what a perfect world model achieves' -- a world model reads "
                       "state.observe(rng, sigma), which is the ceiling_noisy_obs row "
                       "(VERIFY report 159 section 3)."}})
    print(f"\nwrote {path}\ntotal {wall:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

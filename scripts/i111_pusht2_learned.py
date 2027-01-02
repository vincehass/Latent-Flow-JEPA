#!/usr/bin/env python3
"""Instruction 111 section 5: one arm, scored under BOTH planners, with the cost measured.

**It drives `scripts/run.py` rather than reimplementing it**, the same way instruction 107's
instrument did: the open-loop column must be the committed path exactly, or column 1 is not the
evidence RULES R7 says it is. Two committed callables are wrapped on the way past --
`goal_conditioned_log_reward`, which is where the trained model becomes reachable, and
`evaluate_pusht2`, which is where the episodes and the environment do -- and both are called
through to. Nothing is recomputed and no flag is added (instruction 058 section 3).

Then the SAME model, the SAME episodes and the SAME environment are scored again under instruction
111 section 3's frozen receding-horizon planner, so the two columns differ in the planner and in
nothing else.

**Cost is measured here, never projected from the oracle's** (section 5). The ceiling pays 64
separate simulator rollouts an iteration; this pays one batched forward. The record carries both the
wall clock and the imagined sub-steps, which is the unit RULES R8 compares across methods.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latentflow.eval.pusht2 import evaluate_pusht2_closed_loop, pusht2_metrics
from latentflow.eval.pusht2_ladder import (
    CLOSED_LOOP,
    imagined_substeps,
    model_scorer,
    receding_cem_act_fn,
    true_state_scorer,
    uninformative_scorer,
)
from latentflow.stats.aggregate import ALPHA, N_BOOT, paired_difference_ci
from latentflow.utils.results import save_result

CAPTURED: dict = {}


def _install_recorders():
    """Wrap the two committed callables the closed-loop column needs, and call both through."""
    import latentflow.eval.pusht2 as ev_mod
    import latentflow.planners.interface as iface

    real_glr = iface.goal_conditioned_log_reward
    real_eval = ev_mod.evaluate_pusht2

    def glr(model, slots, x_dim, **kw):
        out = real_glr(model, slots, x_dim, **kw)
        CAPTURED["model"] = model
        CAPTURED["goal_log_r"] = out
        CAPTURED["slots"] = tuple(int(s) for s in slots)
        return out

    def ev(episodes, plan_fn, env):
        CAPTURED["episodes"] = episodes
        CAPTURED["env"] = env
        t0 = time.time()
        out = real_eval(episodes, plan_fn, env)
        CAPTURED["open_loop_seconds"] = time.time() - t0
        CAPTURED["open_loop"] = out
        return out

    iface.goal_conditioned_log_reward = glr
    ev_mod.evaluate_pusht2 = ev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", default="lf_shoot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--experiment", default="i111_pusht2_learned")
    ap.add_argument("--run-experiment", default="i111_pusht2_openloop")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--wm-steps", type=int, default=None)
    ap.add_argument("--no-ceiling", action="store_true",
                    help="skip the arm's own ceiling row; it is the expensive one")
    ap.add_argument("--selected",
                    default="results/main3_tune/PushT-2/world_model/selected.json")
    args = ap.parse_args()

    _install_recorders()
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "i111_run", Path(__file__).resolve().parent / "run.py")
    run_mod = importlib.util.module_from_spec(spec)
    sys.modules["i111_run"] = run_mod
    spec.loader.exec_module(run_mod)

    # **The selected configuration, read from the file that holds it, never retyped.** A final run
    # does not consult `selected.json` itself -- `--wm-selected` is read only on the planner-sweep
    # path -- so the five overrides are passed positionally, which is how every final run in this
    # project is launched. `config_hash_of_winner` goes in the record so the row says which
    # selection it came from.
    import json
    sel_path = Path(args.selected)
    sel = json.loads(sel_path.read_text())
    overrides = list(sel["overrides"])

    argv = ["run.py", "--experiment", args.run_experiment, "--task", "pusht2",
            "--method", args.method, "--seed", str(args.seed),
            "--results-root", args.results_root,
            "--episodes", str(args.episodes)]
    if args.wm_steps is not None:
        argv += ["--wm-steps", str(args.wm_steps)]
    if args.smoke:
        argv += ["--smoke"]
    argv += overrides
    t_run = time.time()
    old_argv = sys.argv
    sys.argv = argv
    try:
        run_mod.main()
    finally:
        sys.argv = old_argv
    run_seconds = time.time() - t_run
    for need in ("model", "goal_log_r", "episodes", "env", "open_loop"):
        if need not in CAPTURED:
            raise SystemExit(f"the run path never reached `{need}`; nothing to score closed-loop")

    model, env = CAPTURED["model"], CAPTURED["env"]
    episodes = CAPTURED["episodes"]
    open_loop = pusht2_metrics(CAPTURED["open_loop"], suffix="__open_loop")

    # The same model, the same episodes, the same environment, under section 3's frozen planner.
    spent: list[int] = []
    t0 = time.time()
    act = receding_cem_act_fn(model_scorer(model, CAPTURED["goal_log_r"]),
                              int(env.cfg.n_pushers), plan_seed=int(args.seed), budget=spent)
    closed = evaluate_pusht2_closed_loop(episodes, act, env, execute=CLOSED_LOOP.execute)
    closed_seconds = time.time() - t0

    # And the floor, under the identical protocol, so the arm is read against it (RULES R2).
    t0 = time.time()
    floor = evaluate_pusht2_closed_loop(
        episodes,
        receding_cem_act_fn(uninformative_scorer(int(episodes[0].eval_seed)),
                            int(env.cfg.n_pushers), plan_seed=int(args.seed)),
        env, execute=CLOSED_LOOP.execute)
    floor_seconds = time.time() - t0

    # **And the ceiling, on the arm's OWN episodes.** Instruction 111 section 4 measured the ladder
    # on `make_pusht2_episodes(env, 0, 30)` and `(env, 1, 30)`, while a committed final run scores
    # `cfg["eval_seed"]` = 12345 (`scripts/run.py:1658`). Those are different episode sets, so
    # section 6's "exceeds the floor at every seed, paired on episode" cannot be read off section
    # 4's numbers -- the pairing needs both arms on one set. This is the same fault instruction 112
    # section 5 had to correct for the gene task, where a bar measured on one construction would
    # have failed an arm that beat every comparator on its own. So each arm recomputes both rungs.
    ceiling = None
    ceiling_seconds = 0.0
    if not args.no_ceiling:
        t0 = time.time()
        ceiling = evaluate_pusht2_closed_loop(
            episodes,
            receding_cem_act_fn(true_state_scorer(env), int(env.cfg.n_pushers),
                                plan_seed=int(args.seed)),
            env, execute=CLOSED_LOOP.execute)
        ceiling_seconds = time.time() - t0

    a = np.asarray(closed["success"], dtype=float)
    b = np.asarray(floor["success"], dtype=float)
    point, lo, hi = paired_difference_ci(a, b, n_boot=N_BOOT, alpha=ALPHA, seed=0)

    metrics = {
        **open_loop,
        **pusht2_metrics(closed, suffix="__closed_loop"),
        **pusht2_metrics(floor, suffix="__closed_loop_floor"),
        **(pusht2_metrics(ceiling, suffix="__closed_loop_ceiling") if ceiling is not None else {}),
        "closed_loop_minus_floor": float(point),
        "closed_loop_minus_floor_lo": float(lo),
        "closed_loop_minus_floor_hi": float(hi),
        "open_loop_seconds": float(CAPTURED["open_loop_seconds"]),
        "closed_loop_seconds": float(closed_seconds),
        "closed_loop_floor_seconds": float(floor_seconds),
        "run_seconds": float(run_seconds),
        "ceiling_seconds": float(ceiling_seconds),
        "imagined_substeps_per_episode": int(sum(spent) / len(episodes)),
        "imagined_substeps_predicted": imagined_substeps(int(env.cfg.horizon)),
        "seconds_per_episode_closed_loop": float(closed_seconds / len(episodes)),
        "n_episodes": len(episodes),
    }
    path = save_result(
        Path(args.results_root), args.experiment, "PushT-2", args.method, int(args.seed),
        metrics=metrics,
        config={"settings": CLOSED_LOOP.__dict__, "method": args.method,
                "episodes": int(args.episodes), "scored_slots": CAPTURED["slots"],
                "selected": str(args.selected),
                "selected_config_hash": sel.get("config_hash_of_winner"),
                "selected_config_index": sel.get("selected_config_index"),
                "selected_overrides": overrides,
                "open_loop_experiment": args.run_experiment},
        device=str(next(model.parameters()).device), wall_time_s=float(time.time() - t_run),
        extra={"per_episode": {
                   "closed_loop_success": [bool(x) for x in closed["success"]],
                   "floor_success": [bool(x) for x in floor["success"]],
                   "open_loop_success": [bool(x) for x in CAPTURED["open_loop"]["success"]],
                   "ceiling_success": ([bool(x) for x in ceiling["success"]]
                                       if ceiling is not None else None)},
               "claims": {
                   "the_closed_loop_column_is_the_shared_world_model":
                       "Under section 3's frozen planner the only thing that differs between our "
                       "five variants is the world model, and wm_cache_plan.py --task pusht2 "
                       "--final reports one cache key per seed shared by all five. Every key our "
                       "sweep tunes is a planner key, and this protocol replaces the planner. So "
                       "this column takes one value per seed across all five of our arms.",
                   "one_arm_one_seed":
                       "This is one method at one seed on 30 episodes, run to price the column and "
                       "to exercise the path. It is not a table row."}})
    print(f"\nopen loop   SR {metrics['success_rate__open_loop']:.4f}")
    print(f"closed loop SR {metrics['success_rate__closed_loop']:.4f}  "
          f"({closed_seconds:.1f}s, {closed_seconds / len(episodes):.2f}s an episode)")
    print(f"floor       SR {metrics['success_rate__closed_loop_floor']:.4f}")
    if ceiling is not None:
        print(f"ceiling     SR {metrics['success_rate__closed_loop_ceiling']:.4f}  "
              f"({ceiling_seconds:.1f}s, {ceiling_seconds / len(episodes):.2f}s an episode)")
    print(f"paired closed-loop minus floor {point:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

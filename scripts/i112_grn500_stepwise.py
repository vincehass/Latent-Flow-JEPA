#!/usr/bin/env python
"""Instruction 112: score one GRN-500 arm under the stepwise planner, beside its own controls.

A standalone script and not a `run.py` flag, because instruction 058 section 3 forbids adding a
field, a flag or an arm. It drives `scripts/run.py` unmodified -- the same call every committed
GRN-500 record came from -- wraps two seams that call straight through and consume no randomness,
and then scores three further columns on **the episodes that run produced**, never on a
reconstruction of them.

**The three columns, and why all three are recomputed here rather than cited.**

* the **arm**: instruction 112 section 3's stepwise planner, scoring all `n_genes + 1` actions at
  each of the five steps with the learned model (`latentflow/eval/grn_stepwise.py`);
* the **constant-policy control**, R10's degenerate policy and section 5's bar: the five best
  non-no-op actions from a 501-action scan on the **true** simulator at one episode, applied
  blindly to every episode with no state consulted;
* the **uniform floor**, the lower bracket, drawn from the published control's own stream.

Section 5 and R10 both require the control to be recomputed on the arm's own construction, target
and split. That is not a formality: the same control reads 0.5977 at `eval_seed` 12345 with no
split and 0.6536 on the validation construction, and the five winning genes of the two share none,
because they are target-specific. A number carried across constructions can fail an arm that beat
every comparator on its own.

**This script therefore reads the construction off the run rather than assuming it.** Instruction
112 section 5 and F-31 both say the arms run on the validation construction; `scripts/run.py`
gives a run with no tuning record `episode_seed = cfg["eval_seed"]` and `target_split = None`
(lines 2021-2032). Whichever of those this invocation produces, the controls are built from the
captured `episodes`, `graph` and `target` objects, so they cannot disagree with the arm even if
the prose does.

Usage:
    python scripts/i112_grn500_stepwise.py --seed 100 --episodes 100 [--smoke] [key=value ...]
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from latentflow.envs.grn import action_to_gene, integrate, profile
from latentflow.eval.episodes import evaluate_grn, expression_metrics, grn_metrics
from latentflow.eval.grn_stepwise import (
    constant_policy_plan_fn,
    model_action_scorer,
    stepwise_plan_fn,
    uniform_plan_fn,
)
from latentflow.stats.aggregate import stratified_bootstrap_ci
from latentflow.utils.results import result_path, save_result
from latentflow.utils.seed import make_rng

CAPTURED: dict = {"eval": None, "plan": None, "pool": None, "openloop": None}

# The scan's own stream. Distinct from the evaluator's "exec" draw and from the planner's
# "-commit" draw, so the genes are not chosen under the noise the control is later scored under.
SCAN_TAG = "i112-constant-scan"


def _install_recorders(run_mod):
    """Capture the model and the evaluation's objects. Change nothing else.

    Three wrappers, each returning exactly what it received and consuming no randomness:

    1. `make_plan_fn` is handed the trained model, the config and `x*`, none of which `main()`
       returns. The reward is rebuilt from these below through `model_log_reward`, the identical
       callable `run.py` builds at line 632 and every planner on this task ranks with.
    2. `evaluate_grn` is handed the episodes, the graph and the target -- the construction itself,
       which is what the three columns here must be built on rather than beside. Only the FIRST
       call is kept: this script calls it three more times itself, for the three columns.
    3. `load_or_build` returns the cell pool, which `identify_target_construction` needs to
       rebuild a candidate target and which no other seam exposes.
    """
    real_make = run_mod.make_plan_fn
    real_eval = run_mod.evaluate_grn
    real_load = run_mod.load_or_build

    def load_or_build(*a, **kw):
        out = real_load(*a, **kw)
        CAPTURED["pool"] = out[1]
        return out

    def make_plan_fn(method, model, cfg, x_star, *args, **kwargs):
        CAPTURED["plan"] = {"method": method, "model": model, "cfg": cfg, "x_star": x_star}
        return real_make(method, model, cfg, x_star, *args, **kwargs)

    def evaluate_grn_(episodes, plan_fn, graph, target, **kwargs):
        first = CAPTURED["eval"] is None
        if first:
            CAPTURED["eval"] = {"episodes": episodes, "graph": graph, "target": target,
                                "micro_steps": kwargs.get("micro_steps"),
                                "n_cells": kwargs.get("n_cells")}
        out = real_eval(episodes, plan_fn, graph, target, **kwargs)
        if first:
            # The run's OWN open-loop column, kept so that this script's record carries it and
            # the report does not have to cite an uncommitted `run.py` record for it. See the
            # report's section on instruction 107's tripwire for why that record is not committed.
            CAPTURED["openloop"] = out
        return out

    run_mod.load_or_build = load_or_build
    run_mod.make_plan_fn = make_plan_fn
    run_mod.evaluate_grn = evaluate_grn_


def scan_constant_plan(graph, episode, x_star, n_keep, micro_steps, n_cells, dt=None):
    """F-31's construction: the `n_keep` best non-no-op actions from a 501-action true scan.

    One step from `episode`'s start population for each of the `n_genes + 1` actions, ranked by
    the resulting distance to `x*`, the no-op dropped, the best `n_keep` taken in rank order. The
    genes are chosen with the TRUE simulator, so this is an oracle-informed control in exactly the
    sense the random-plan control is -- its point is not that a constant policy is good, it is
    that the oracle's advantage is reproducible with no state and no planning.

    Returns `(plan, scan)`. `scan` carries the whole ranking, including the no-op's rank, which is
    the quantity F-31's mechanism rests on (doing nothing ranked 9 of 501 there).
    """
    from latentflow.envs.grn import DT
    dt = DT if dt is None else dt
    x0 = np.asarray(episode.start_cells, dtype=float)
    n_genes = int(graph.n_genes)
    x_star = np.asarray(x_star)
    distances = np.empty(n_genes + 1, dtype=np.float64)
    for action in range(n_genes + 1):
        knocked = np.zeros(n_genes, dtype=bool)
        gene = action_to_gene(action)
        if gene is not None:
            knocked[gene] = True
        rng = make_rng(int(episode.eval_seed), SCAN_TAG, int(episode.index), int(action))
        cells, _ = integrate(x0, graph, int(micro_steps), rng, knocked, dt)
        distances[action] = float(np.linalg.norm(profile(cells) - x_star))
    order = np.argsort(distances, kind="stable")
    ranked = [int(a) for a in order if int(a) != 0]
    plan = np.asarray(ranked[:int(n_keep)], dtype=np.int64).reshape(-1, 1)
    scan = {
        "selection_episode": int(episode.index),
        "n_actions": n_genes + 1,
        "noop_distance": float(distances[0]),
        "noop_rank": int(np.sum(distances < distances[0]) + 1),
        "best_distance": float(distances[order[0]]),
        "plan": [int(a) for a in plan.reshape(-1)],
        "stream": f'make_rng(eval_seed, "{SCAN_TAG}", episode.index, action)',
    }
    return plan, scan


def identify_target_construction(graph, pool, target, eval_seed, validation_seed, horizon,
                                 n_cells, micro_steps, split_file) -> dict:
    """Which construction the captured target actually is, settled by rebuilding both.

    Instruction 112 section 5 and F-31 both state that the arms run on the **validation
    construction** (`validation_seed` 54321 with the configured compositional split). `run.py`
    gives a run with no tuning record `episode_seed = cfg["eval_seed"]` and `target_split = None`
    (lines 2021-2032). Those cannot both be true of the same run, and a report that names the
    wrong one invites the exact cross-construction comparison R10 forbids.

    Reading `config.task.split_file` does NOT answer it: that key governs the **data** split and
    is set in the task config for every GRN-500 run, including the ones `run.py` hands
    `target_split = None`. So this rebuilds the candidate targets and compares `x*` to the
    captured one. The answer is a measurement, not a reading of the prose or of a config key.
    """
    from latentflow.envs.grn_split import CompositionalSplit
    from latentflow.eval.episodes import make_grn_target

    split = CompositionalSplit.load(split_file) if split_file else None
    captured = np.asarray(target.x_star, dtype=np.float64)
    candidates = {
        "eval_seed_no_split": (eval_seed, None),
        "eval_seed_with_split": (eval_seed, split),
        "validation_seed_with_split": (validation_seed, split),
        "validation_seed_no_split": (validation_seed, None),
    }
    out: dict = {"captured_x_star_norm": float(np.linalg.norm(captured)), "distances": {}}
    for label, (seed_, split_) in candidates.items():
        if split_ is None and split_file and label.endswith("with_split"):
            continue
        try:
            rebuilt = make_grn_target(graph, pool, seed_, horizon=horizon, n_cells=n_cells,
                                      micro_steps=micro_steps, split=split_)
        except Exception as exc:                                  # noqa: BLE001
            out["distances"][label] = f"could not rebuild: {exc}"
            continue
        out["distances"][label] = float(
            np.linalg.norm(np.asarray(rebuilt.x_star, dtype=np.float64) - captured))
    exact = [k for k, v in out["distances"].items() if isinstance(v, float) and v == 0.0]
    out["match"] = exact[0] if len(exact) == 1 else None
    out["n_exact_matches"] = len(exact)
    out["note"] = ("the target is whichever rebuild reproduces x* exactly. More than one match "
                   "would mean the labels do not distinguish the constructions and nothing is "
                   "concluded from this field.")
    return out


def passes_section_5(arm: dict, bar: float) -> bool:
    """Instruction 112 section 5's rule, in one place a test can reach.

    "An arm passes if its **median** lands below the constant-policy control measured on that
    arm's own construction, **with its interval excluding it**." Both halves are required: a point
    estimate below the bar whose interval straddles it does not pass. The floor is the lower
    bracket and is deliberately absent from this function -- beating it is necessary and decides
    nothing, since a fixed five-gene list beats it by 0.64 (F-31).
    """
    return bool(arm["median_of_ratios"] < bar and arm["median_ci_high"] < bar)


def column(name, outcome, seed=0) -> dict:
    """One column's reported quantities, with the statistic that decides it named beside it.

    Two ratios live in this project and they are not the same number. `grn_metrics` reports
    `distance_ratio_to_start`, a **ratio of means** over the episodes. Section 5's rule is about a
    **median**, which is the median of the **per-episode** ratios. Both are reported, the
    per-episode one carries the interval, and the rule reads the median (PROTOCOL item 27: the
    qualifier belongs beside the number in the artefact).
    """
    metrics = grn_metrics(outcome)
    # Instruction 114's expression-space metrics, reported beside our own ratio and never instead
    # of it: `distance_ratio_to_start` is comparable across our runs and MAE / delta correlation /
    # top-k DE overlap are comparable with published work, so dropping either loses one of those.
    # They are computable here only because that branch put `o_0` and `x_star` in the outcome.
    field = expression_metrics(outcome) if "o_0" in outcome and "x_star" in outcome else None
    per_episode = (np.asarray(outcome["distance"], dtype=np.float64)
                   / np.asarray(outcome["distance_start"], dtype=np.float64))
    med, lo, hi = stratified_bootstrap_ci(per_episode, statistic=np.median, seed=seed)
    return {
        "column": name,
        "n_episodes": int(per_episode.size),
        "ratio_of_means": float(metrics["distance_ratio_to_start"]),
        "median_of_ratios": float(med),
        "median_ci_low": float(lo),
        "median_ci_high": float(hi),
        "n_below_one": int(np.sum(per_episode < 1.0)),
        "per_episode_ratio": [float(v) for v in per_episode],
        "distance_mean": float(metrics["distance_mean"]),
        "distance_start_mean": float(metrics["distance_start_mean"]),
        "log_reward_mean": float(metrics["log_reward_mean"]),
        "expression_metrics": field,
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, required=True, help="the run seed, and the graph's")
    ap.add_argument("--method", default="lf_shoot")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--experiment", default="i112_grn500_stepwise")
    ap.add_argument("--run-experiment", default=None,
                    help="where run.py's own record goes; defaults to <experiment>_openloop")
    ap.add_argument("--constant-genes", type=int, default=5,
                    help="F-31 took five; the horizon is five, so five is one per step")
    ap.add_argument("--selection-episode", type=int, default=0,
                    help="F-31 scanned episode 0 alone and the list transferred to the other 19")
    ap.add_argument("--wm-steps", type=int, default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="results/_smoke/, which D-88 excludes from aggregation whatever produced "
                         "it; for checking the instrument, never for a conclusion")
    ap.add_argument("--skip-scan", action="store_true",
                    help="smoke only: skip the 501-action true scan and take the first genes by "
                         "index. The control is then NOT the control and the record says so.")
    ap.add_argument("overrides", nargs="*", help="passed through to scripts/run.py")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_all = time.time()

    def stage(msg):
        print(f"[i112 +{time.time() - t_all:7.1f}s] {msg}", flush=True)

    run_experiment = args.run_experiment or f"{args.experiment}_openloop"
    run_mod = importlib.import_module("run")
    _install_recorders(run_mod)

    run_argv = ["run.py", "--experiment", run_experiment, "--task", "grn500",
                "--method", args.method, "--seed", str(args.seed),
                "--episodes", str(args.episodes)]
    if args.smoke:
        run_argv.append("--smoke")
    if args.wm_steps is not None:
        run_argv += ["--wm-steps", str(args.wm_steps)]
    if args.results_root:
        run_argv += ["--results-root", args.results_root]
    run_argv += list(args.overrides)

    stage("the run itself, unmodified: " + " ".join(run_argv[1:]))
    saved_argv, sys.argv = sys.argv, run_argv
    t_run = time.time()
    try:
        rc = run_mod.main()
    finally:
        sys.argv = saved_argv
    run_wall = time.time() - t_run
    if rc not in (0, None):
        raise SystemExit(f"the run exited {rc}; nothing measured")
    missing = [k for k in ("eval", "plan", "pool", "openloop") if CAPTURED[k] is None]
    if missing:
        raise SystemExit(
            f"the run completed but the seams captured nothing for {missing}. This file knows "
            "three seams -- `make_plan_fn`, `evaluate_grn` and `load_or_build`, all attributes "
            "of scripts/run.py -- and if any has been renamed this stops rather than reporting "
            "a measurement of nothing.")

    ev, cap = CAPTURED["eval"], CAPTURED["plan"]
    episodes, graph, target = ev["episodes"], ev["graph"], ev["target"]
    micro_steps, n_cells = ev["micro_steps"], ev["n_cells"]
    model, cfg, x_star = cap["model"], cap["cfg"], cap["x_star"]
    horizon = int(cfg["task"]["horizon"]) if "horizon" in cfg.get("task", {}) else 5

    root = Path(args.results_root) if args.results_root else ROOT / "results"
    if args.smoke:
        root = root / "_smoke"
    rec_path = result_path(root, run_experiment, "GRN-500", args.method, args.seed)
    record = json.loads(rec_path.read_text())
    eval_seed = int(episodes[0].eval_seed)
    split_file = str(record["config"].get("task", {}).get("split_file") or "")
    stage(f"run done in {run_wall:.1f}s; phase 1 "
          f"{record['metrics'].get('wm_train_seconds', float('nan')):.1f}s. "
          f"episodes built from seed {eval_seed}, config task.split_file {split_file!r} "
          f"(the DATA split, not the target's), "
          f"{len(episodes)} episodes, horizon {horizon}, {graph.n_genes} genes")

    # Which construction this actually is, settled by rebuilding the candidates rather than by
    # reading section 5's prose or the config's split_file key. R10 turns on the answer.
    construction = identify_target_construction(
        graph, CAPTURED["pool"], target, eval_seed,
        int(record["config"]["protocol"]["validation_seed"]), horizon, n_cells, micro_steps,
        str(ROOT / split_file) if split_file else "")
    stage(f"target construction identified as {construction['match']!r} "
          f"({construction['n_exact_matches']} exact match(es)); "
          f"distances {construction['distances']}")

    # ----------------------------------------------------------------- the arm
    from latentflow.planners.interface import model_log_reward, per_gene_reward
    device = next(model.parameters()).device
    log_r = model_log_reward(model, x_star, per_gene=per_gene_reward(cfg), device=device)
    scorer = model_action_scorer(model, log_r, device=device)
    trace: list = []
    stage(f"the arm: {graph.n_genes + 1} actions scored at each of {horizon} steps, "
          f"{len(episodes)} episodes")
    t = time.time()
    arm_outcome = evaluate_grn(episodes, stepwise_plan_fn(graph, scorer, horizon=horizon,
                                                          micro_steps=micro_steps, trace=trace),
                               graph, target, micro_steps=micro_steps, n_cells=n_cells)
    arm_wall = time.time() - t
    arm = column("stepwise_model", arm_outcome)
    stage(f"arm: median_of_ratios {arm['median_of_ratios']:.4f} "
          f"[{arm['median_ci_low']:.4f}, {arm['median_ci_high']:.4f}], "
          f"{arm['n_below_one']}/{arm['n_episodes']} below 1.0, in {arm_wall:.1f}s")

    # ------------------------------------------- the constant-policy control (section 5's bar)
    sel = episodes[int(args.selection_episode)]
    if args.skip_scan:
        const_plan = np.arange(1, int(args.constant_genes) + 1, dtype=np.int64).reshape(-1, 1)
        scan = {"SKIPPED": "--skip-scan: the first genes by index, NOT the control"}
        scan_wall = 0.0
    else:
        stage(f"the control's selection scan: {graph.n_genes + 1} true integrations at "
              f"episode {sel.index}")
        t = time.time()
        const_plan, scan = scan_constant_plan(graph, sel, x_star, args.constant_genes,
                                              micro_steps, n_cells)
        scan_wall = time.time() - t
        stage(f"scan done in {scan_wall:.1f}s; genes {scan['plan']}, "
              f"no-op ranks {scan['noop_rank']} of {scan['n_actions']}")
    t = time.time()
    const_outcome = evaluate_grn(episodes, constant_policy_plan_fn(const_plan), graph, target,
                                 micro_steps=micro_steps, n_cells=n_cells)
    const_wall = time.time() - t
    const = column("constant_policy", const_outcome)
    # Out of sample: the selection episode dropped, which is the check that says the list
    # transfers rather than memorises (F-31: 0.5975 over 19 against 0.5977 over 20).
    keep = [i for i in range(len(episodes)) if i != int(args.selection_episode)]
    oos = np.asarray(const["per_episode_ratio"], dtype=np.float64)[keep]
    oos_med, oos_lo, oos_hi = stratified_bootstrap_ci(oos, statistic=np.median, seed=0)
    const["out_of_sample"] = {"n": int(oos.size), "median_of_ratios": float(oos_med),
                              "median_ci_low": float(oos_lo), "median_ci_high": float(oos_hi),
                              "n_below_one": int(np.sum(oos < 1.0))}
    stage(f"control: median_of_ratios {const['median_of_ratios']:.4f} "
          f"[{const['median_ci_low']:.4f}, {const['median_ci_high']:.4f}], "
          f"{const['n_below_one']}/{const['n_episodes']} below 1.0, in {const_wall:.1f}s")

    # --------------------------------------------------------------- the uniform floor
    stage("the floor: one uniform plan an episode, from the published control's own stream")
    t = time.time()
    floor_outcome = evaluate_grn(episodes, uniform_plan_fn(eval_seed, int(graph.n_genes),
                                                           horizon=horizon),
                                 graph, target, micro_steps=micro_steps, n_cells=n_cells)
    floor_wall = time.time() - t
    floor = column("uniform_floor", floor_outcome)
    stage(f"floor: median_of_ratios {floor['median_of_ratios']:.4f} "
          f"[{floor['median_ci_low']:.4f}, {floor['median_ci_high']:.4f}], "
          f"{floor['n_below_one']}/{floor['n_episodes']} below 1.0, in {floor_wall:.1f}s")

    # The run's own open-loop column, from the evaluation `run.py` performed itself. Same
    # episodes, same model, same target: the arm's numbers and this one are paired on episode.
    open_loop = column("open_loop_shooting", CAPTURED["openloop"])
    stage(f"open loop (run.py's own): median_of_ratios {open_loop['median_of_ratios']:.4f} "
          f"[{open_loop['median_ci_low']:.4f}, {open_loop['median_ci_high']:.4f}], "
          f"{open_loop['n_below_one']}/{open_loop['n_episodes']} below 1.0")

    # ------------------------------------------------------------------- the pass rule
    # Section 5, written before anything was scored: an arm passes if its median lands below the
    # constant-policy control measured on that arm's own construction, with its interval
    # excluding it. The floor is the lower bracket and is NOT the bar.
    bar = float(const["median_of_ratios"])
    passes = passes_section_5(arm, bar)
    beats_floor = bool(arm["median_of_ratios"] < float(floor["median_of_ratios"])
                       and arm["median_ci_high"] < float(floor["median_of_ratios"]))
    stage(f"PASS RULE: arm {arm['median_of_ratios']:.4f} "
          f"(CI high {arm['median_ci_high']:.4f}) against the bar {bar:.4f} -> "
          f"{'PASS' if passes else 'FAIL'}; beats the floor: {beats_floor}")

    noop_ranks = [int(r["noop_rank"]) for r in trace] if trace else []
    extra = {
        "construction": {
            "eval_seed": eval_seed, "split_file": split_file, "n_episodes": len(episodes),
            "horizon": horizon, "n_genes": int(graph.n_genes),
            "graph_data_seed": int(args.seed),
            "target_identified_as": construction["match"],
            "target_rebuild_distances": construction["distances"],
            "note": ("read off the run, not assumed. Instruction 112 section 5 and F-31 both say "
                     "the arms run on the validation construction; scripts/run.py gives a run "
                     "with no tuning record eval_seed and split None (lines 2021-2032). The "
                     "three columns are built on the captured episodes, so they agree with the "
                     "arm whichever this is."),
        },
        "columns": {"arm": arm, "constant_policy": const, "uniform_floor": floor,
                    "open_loop": open_loop},
        "pass_rule": {
            "text": ("instruction 112 section 5: an arm passes if its median lands below the "
                     "constant-policy control measured on that arm's own construction, with its "
                     "interval excluding it. The floor is the lower bracket, not the bar."),
            "statistic": "median of per-episode distance/distance_start ratios",
            "bar": bar, "bar_source": "constant_policy, recomputed on these episodes",
            "arm_median": float(arm["median_of_ratios"]),
            "arm_ci_high": float(arm["median_ci_high"]),
            "passes": passes, "beats_floor_only": beats_floor,
        },
        "constant_policy_scan": scan,
        "stepwise_trace_summary": {
            "n_steps_recorded": len(trace),
            "noop_rank_median": float(np.median(noop_ranks)) if noop_ranks else None,
            "noop_rank_min": int(min(noop_ranks)) if noop_ranks else None,
            "noop_rank_max": int(max(noop_ranks)) if noop_ranks else None,
            "n_steps_the_model_chose_the_noop": int(sum(1 for r in trace
                                                        if int(r["action"]) == 0)),
            "note": ("the rank the MODEL gives the no-op among all 501, which is not the true "
                     "rank: F-31 measured the true one at 9 of 501 on its own construction."),
        },
        "walls": {"run_s": run_wall, "arm_s": arm_wall,
                  "constant_scan_s": scan_wall, "constant_eval_s": const_wall,
                  "floor_s": floor_wall,
                  "note": ("reported apart, never as one total: a total cannot say which half "
                           "moved. The arm's per-episode rate is the deployable one; the scan is "
                           "paid once for the whole column.")},
        "source_run_record": str(rec_path.relative_to(ROOT)),
        "claims": [
            ("The arm, the control and the floor are scored on the SAME episode objects the run "
             "produced, so the three are paired on episode by construction."),
            ("The control's genes are chosen with the TRUE simulator. It is a control, not a "
             "competitor, in exactly the sense the random-plan control is (R10)."),
            (f"Seed {args.seed} is the graph every configuration was tuned on, so a failure "
             "here is the strongest negative evidence available and a success here is not the "
             "result (D-93)."),
        ],
    }
    metrics = {
        "n_episodes": len(episodes),
        "arm_median_of_ratios": float(arm["median_of_ratios"]),
        "arm_median_ci_low": float(arm["median_ci_low"]),
        "arm_median_ci_high": float(arm["median_ci_high"]),
        "arm_ratio_of_means": float(arm["ratio_of_means"]),
        "constant_policy_median_of_ratios": float(const["median_of_ratios"]),
        "constant_policy_ratio_of_means": float(const["ratio_of_means"]),
        "uniform_floor_median_of_ratios": float(floor["median_of_ratios"]),
        "uniform_floor_ratio_of_means": float(floor["ratio_of_means"]),
        "open_loop_median_of_ratios": float(open_loop["median_of_ratios"]),
        "open_loop_ratio_of_means": float(open_loop["ratio_of_means"]),
        "passes_section_5": float(passes),
        "arm_seconds_per_episode": arm_wall / max(1, len(episodes)),
        "wm_train_seconds": float(record["metrics"].get("wm_train_seconds", float("nan"))),
    }
    path = save_result(root, args.experiment, "GRN-500", args.method, args.seed,
                       metrics=metrics, config=record["config"], device=str(device),
                       wall_time_s=time.time() - t_all, extra=extra)
    stage(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

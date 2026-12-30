"""Instruction 107: does the model rank plans the way the world does? (GRN-500, LF-Shoot.)

**Standalone by design.** Instruction 058 §3 forbids adding a field, a flag or an arm, so this
measures from outside `scripts/run.py` rather than extending it. It wraps three seams with
recorders that call straight through and consume no randomness, so the run that happens here is
the run that would have happened anyway, and the record it writes is an ordinary record.

What it measures, per evaluation episode (instruction 107 §1):

* **rho_obs** -- Spearman between the model's 32 candidate scores and the true outcome, computed
  per episode and aggregated over episodes, because a single rho over 32 candidates is one draw.
* **top-1 regret** -- the chosen candidate's true outcome minus the best of the 32. Reported
  against BOTH normalisers, each named: a fraction of the episode's starting distance (§1's
  words) and a fraction of the spread of the 32 (what `rank_fidelity` already calls
  `top1_regret_fraction_of_spread`). They are different denominators and neither is the other.
* **fraction beaten** -- of the 32, how many the chosen candidate beats in truth. 0.5 under a
  model with no information.
* **rho_xx** -- the two-execution agreement, from which §2's ceiling is sqrt(rho_xx).

**Nothing here aggregates on its own.** The trimmed mean and the bootstrap come from
`latentflow.stats.aggregate`, and the ceiling arithmetic and the three readings come from
`latentflow.eval.rank_ceiling`, both committed and tested elsewhere. This file measures and
records; it decides nothing it has written itself.

**Why the rollouts are parallel.** A true rollout of one plan costs about 9 s (measured: the
committed LF-Shoot records' `eval_seconds` over 100 episodes), so one seed's 3,200 rollouts are
roughly 8 core-hours. Each rollout's generator is derived from
`(eval_seed, label, episode_index, candidate)` alone, so which worker runs it, and in what order,
cannot change any number -- that is what makes the pool safe rather than merely faster.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from latentflow.envs.grn import sample_uniform_plan
from latentflow.eval.rank_ceiling import (
    ceiling_report,
    decide_case,
    fraction_beaten,
)
from latentflow.eval.rank_fidelity import spearman
from latentflow.stats.aggregate import (
    ALPHA,
    N_BOOT,
    iqm,
    paired_difference_ci,
    ratio_ci,
    stratified_bootstrap_ci,
)
from latentflow.utils.results import result_path, save_result
from latentflow.utils.seed import make_rng

# The two execution labels. Distinct from `_oracle_plan_fn`'s "oracle-exec" and from the
# evaluator's own draw, so neither pass reuses the noise the record's executed plan was scored
# under: §2 wants two INDEPENDENT true orderings, and a pass that shared a draw with the record
# would not be one.
EXEC_LABELS = ("i107-exec-a", "i107-exec-b")

CAPTURED: dict = {"per_episode": {}, "eval": None, "last_plan": None}


# --------------------------------------------------------------------------- the three seams
def _install_recorders(run_mod):
    """Record the candidates, the scores and the evaluation's own objects. Change nothing else.

    Three wrappers, each of which calls through and returns exactly what it received:

    1. `ShootingPlanner.plan` already returns `candidates` and `scores` and `shoot_plan_fn`
       discards them (`latentflow/planners/interface.py`), so they are stashed on the way past.
    2. `shoot_plan_fn`'s returned `plan_fn` knows the episode, which `plan` does not, so the
       episode's index is attached here. Only the FIRST call per index is kept: the timing
       harness calls `plan_fn(episodes[0])` a thousand more times afterwards, and those are the
       same episode re-planned, not new data.
    3. `evaluate_grn` is handed the episodes, the graph and the target, which are what the true
       rollouts below need and which `main()` does not return.
    """
    from latentflow.planners.shoot import ShootingPlanner

    real_plan = ShootingPlanner.plan
    real_shoot_fn = run_mod.shoot_plan_fn
    real_eval = run_mod.evaluate_grn

    def plan(self, log_reward_fn, device=None, generator=None):
        out = real_plan(self, log_reward_fn, device=device, generator=generator)
        CAPTURED["last_plan"] = {
            "candidates": out["candidates"].detach().cpu().numpy().copy(),
            "scores": out["scores"].detach().cpu().numpy().astype(np.float64).copy(),
        }
        return out

    def shoot_plan_fn(*args, **kwargs):
        inner = real_shoot_fn(*args, **kwargs)

        def plan_fn(episode):
            chosen = inner(episode)
            idx = int(getattr(episode, "index", -1))
            if idx not in CAPTURED["per_episode"] and CAPTURED["last_plan"] is not None:
                CAPTURED["per_episode"][idx] = {**CAPTURED["last_plan"],
                                                "executed": np.asarray(chosen).copy()}
            return chosen

        return plan_fn

    def evaluate_grn(episodes, plan_fn, graph, target, **kwargs):
        CAPTURED["eval"] = {"episodes": episodes, "graph": graph, "target": target,
                            "micro_steps": kwargs.get("micro_steps"),
                            "n_cells": kwargs.get("n_cells")}
        return real_eval(episodes, plan_fn, graph, target, **kwargs)

    ShootingPlanner.plan = plan
    run_mod.shoot_plan_fn = shoot_plan_fn
    run_mod.evaluate_grn = evaluate_grn


# ------------------------------------------------------------------- the true rollouts
_W: dict = {}


def _worker_init(graph, x_star, eval_seed, micro_steps, n_cells):
    _W.update(graph=graph, x_star=np.asarray(x_star), eval_seed=int(eval_seed),
              micro_steps=int(micro_steps), n_cells=int(n_cells))


def _roll_one_episode(payload):
    """Every candidate of one episode, under each execution label. Pure in its arguments.

    The outcome is the distance `_oracle_plan_fn` computes -- `profile(cells)` against `x*` --
    and the true log reward is exactly `-distance ** 2`
    (`latentflow/envs/grn.py::log_reward`), so nothing is modelled here.
    """
    from latentflow.envs.grn import profile, rollout_plan
    from latentflow.utils.seed import make_rng

    index, x0, candidates, j0 = payload
    out = {}
    for label in EXEC_LABELS:
        d = np.empty(len(candidates), dtype=np.float64)
        for j, plan in enumerate(candidates, start=int(j0)):
            cells, _ = rollout_plan(_W["graph"], plan,
                                    make_rng(_W["eval_seed"], label, int(index), int(j)),
                                    x0=x0, micro_steps=_W["micro_steps"],
                                    n_cells=_W["n_cells"])
            d[j - int(j0)] = float(np.linalg.norm(profile(cells) - _W["x_star"]))
        out[label] = d
    return int(index), out


def roll_out_tasks(tasks, ev, eval_seed, workers, stage, what):
    """The pool, run over whatever task list it is given. Shared by the candidates and the control.

    Each rollout's generator is derived from `(eval_seed, label, episode_index, execution_index)`
    alone, so worker order cannot move a number and the two task lists are independent of each
    other even though they share a pool construction.
    """
    n_roll = sum(len(t[2]) for t in tasks) * len(EXEC_LABELS)
    stage(f"{what}: {len(tasks)} episodes x {len(EXEC_LABELS)} passes = {n_roll} rollouts "
          f"on {workers} workers")
    t0 = time.time()
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_worker_init,
                  initargs=(ev["graph"], ev["target"].x_star, eval_seed,
                            ev["micro_steps"], ev["n_cells"])) as pool:
        results = dict(pool.imap_unordered(_roll_one_episode, tasks, chunksize=1))
    wall = time.time() - t0
    stage(f"{what} done in {wall:.1f}s ({wall / max(n_roll, 1):.3f}s per rollout)")
    return results, wall, n_roll


def roll_out_candidates(captured, eval_seed, workers, stage):
    ev = captured["eval"]
    episodes = {int(ep.index): ep for ep in ev["episodes"]}
    tasks = [(idx, episodes[idx].start_cells, captured["per_episode"][idx]["candidates"], 0)
             for idx in sorted(captured["per_episode"]) if idx in episodes]
    return roll_out_tasks(tasks, ev, eval_seed, workers, stage, "true rollouts")


# ------------------------------------------------------------------- the per-episode quantities
def episode_quantities(scores, executed, distances, start_distance):
    """§1's three quantities for one episode, plus §2's agreement. No aggregation here."""
    scores = np.asarray(scores, dtype=np.float64)
    chosen = int(np.argmax(scores))
    per_pass, true_log_r = {}, {}
    for label, d in distances.items():
        true_log_r[label] = -(d ** 2)
        per_pass[label] = float(spearman(scores, true_log_r[label]))
    labels = list(distances)
    out = {
        "n_candidates": len(scores),
        "chosen": chosen,
        "rho_obs_per_pass": per_pass,
        "rho_obs": float(np.mean(list(per_pass.values()))),
        "rho_xx": float(spearman(true_log_r[labels[0]], true_log_r[labels[1]]))
        if len(labels) == 2 else None,
    }
    # Top-1 regret, both normalisers, each named. §1 asks for the starting-distance one; the
    # spread one is what `rank_fidelity` already reports and they are not interchangeable.
    for label, d in distances.items():
        best = float(d.min())
        regret = float(d[chosen]) - best
        spread = float(d.max()) - best
        rank = int(np.sum(d < d[chosen]))
        out[f"top1_{label}"] = {
            "regret_distance": regret,
            "regret_fraction_of_start_distance": regret / float(start_distance),
            "regret_fraction_of_spread": (regret / spread) if spread > 0 else 0.0,
            "true_rank": rank,
            "fraction_beaten": fraction_beaten(rank, len(d)),
        }
    return out


def misaligned_episodes(per_episode: dict) -> list[int]:
    """Episodes where the highest-scoring candidate is not the plan the run executed.

    The capture's one real failure mode. `shoot_plan_fn` returns `out["plan"]`, which is
    `candidates[argmax(scores)]`, so the two agree by construction **in a run whose seams this
    file wrapped correctly**. If a seam is wrapped wrongly -- the stash read one call late, say --
    the scores of one episode would be paired with the outcomes of another and every correlation
    below would be a correlation between unrelated things, which is exactly the kind of fault that
    produces a plausible number rather than an error.
    """
    bad = []
    for idx, cap in sorted(per_episode.items()):
        chosen = int(np.argmax(np.asarray(cap["scores"])))
        if not np.array_equal(np.asarray(cap["candidates"][chosen]),
                              np.asarray(cap["executed"])):
            bad.append(int(idx))
    return bad


def aggregate_over(values, seed=0):
    point, lo, hi = stratified_bootstrap_ci(values, statistic=iqm, n_boot=N_BOOT,
                                            alpha=ALPHA, seed=seed)
    return {"trimmed_mean": point, "ci_low": lo, "ci_high": hi, "n": len(values),
            "statistic": "iqm (25% trimmed mean), bootstrap over episodes",
            "n_boot": N_BOOT, "alpha": ALPHA}


# ------------------------------------------------------- the amendment's two free checks
TIGHT = ("distance_ratio_to_start", "tail_decoder")
LOOSE = ("val_end_point", "train_end_point", "val_end_point_relative", "tail_end_point",
         "tail_info_nce", "tail_vc", "tail_total", "tail_grad_norm")


def _fingerprint(record: dict) -> dict:
    m = record.get("metrics") or {}
    tail = ((record.get("extra") or {}).get("wm_history_tail") or [])
    last = tail[-1] if tail else {}
    out = {k: m.get(k) for k in ("distance_ratio_to_start", "val_end_point", "train_end_point",
                                "val_end_point_relative")}
    for k in ("decoder", "end_point", "info_nce", "vc", "total", "grad_norm"):
        out[f"tail_{k}"] = last.get(k)
    out["tail_step"] = last.get("step")
    return out


def substitution_check(record: dict, reference_glob: str) -> dict:
    """Instruction 107 §6.1, as VERIFY's report 145 §1-§2 repaired it.

    The three fields §6.1 first named (`val_decoder_r2_rollout`, `val_decoder_r2`,
    `val_effective_rank`) are in **no** `lf_shoot` record, so this reads the fingerprint those
    records do carry and says so. The bar goes on the quantities that discriminate -- across the
    ten committed seeds `distance_ratio_to_start` spans 1.06x and the tail `decoder` 1.09x -- and
    the quantities that span 3.7x to 40x are reported beside it **without** a bar, because a
    retrained seed landing inside a 40x spread would have demonstrated nothing.
    """
    refs = {}
    for f in sorted(Path(ROOT).glob(reference_glob)):
        r = json.loads(Path(f).read_text())
        refs[int(r["seed"])] = _fingerprint(r)
    if not refs:
        raise SystemExit(f"no reference records matched {reference_glob}: nothing to check against")
    here = _fingerprint(record)
    spread, verdict = {}, {}
    for q in TIGHT + LOOSE:
        vals = [v[q] for v in refs.values() if v.get(q) is not None]
        if not vals:
            spread[q] = None
            continue
        lo, hi = float(min(vals)), float(max(vals))
        spread[q] = {"min": lo, "max": hi, "median": float(np.median(vals)),
                     "max_over_min": (hi / lo) if lo else None, "n_seeds": len(vals)}
        if q in TIGHT and here.get(q) is not None:
            verdict[q] = bool(lo <= float(here[q]) <= hi)
    return {
        "here": here,
        "reference_seed_spread": spread,
        "ruled_on": list(TIGHT),
        "reported_without_a_bar": list(LOOSE),
        "inside_the_seed_spread": verdict,
        "passed": bool(verdict) and all(verdict.values()),
        "fields_the_instruction_first_named_and_no_record_carries": [
            "val_decoder_r2_rollout", "val_decoder_r2", "val_effective_rank"],
        "what_a_failure_would_mean": (
            "not a broken measurement: it would mean this recipe does not reproduce at a fixed "
            "seed on this machine, which is itself worth reporting and is reported instead of a "
            "substitution"),
    }


def control_plan_tasks(captured, eval_seed: int, n_genes: int, horizon: int,
                       n_candidates: int):
    """One uniform random plan per episode, drawn from `run.py`'s own control stream.

    **Instruction 108 §2.** The published control is `scripts/run.py::_oracle_plan_fn` with k = 1,
    and `scripts/random_plan_control.py` drives it from `make_rng(eval_seed, "oracle-plans",
    episode.index)`. The same stream is used here, so the plan drawn at episode *i* is the plan
    that function draws at episode *i* -- this is that control on this graph, not an imitation of
    it. What differs is the graph, and that is the point: the control, the ranking and the ceiling
    now share one model, one set of episodes and one environment.

    The execution index is `n_candidates` rather than 0, so the control's rollout stream is one no
    candidate used while staying under the same two execution labels. Candidates already draw
    independent execution noise from each other, so there is no common-random-number pairing to
    preserve between the control and the planner's chosen plan, and pretending otherwise by reusing
    candidate 0's stream would only make a collision possible without buying any pairing.
    """
    ev = captured["eval"]
    tasks = []
    for ep in ev["episodes"]:
        idx = int(ep.index)
        if idx not in captured["per_episode"]:
            continue
        rng = make_rng(eval_seed, "oracle-plans", idx)
        plan = sample_uniform_plan(rng, n_genes, horizon)
        tasks.append((idx, ep.start_cells, [plan], int(n_candidates)))
    return tasks


def live_control(per_episode: dict, planner_distances: dict, control_distances: dict,
                 starts: dict, seed: int = 0) -> dict:
    """The planner's executed plan against one uniform plan, same model, same episodes.

    Two statistics, each named, because they are not interchangeable and the project has been
    bitten by the difference: `mean(d) / mean(d_start)` is what the committed records carry
    (`latentflow/eval/episodes.py:207`, a **ratio of means**) and `median(d / d_start)` is what
    VERIFY's report 145 §4 calibrated on. Both intervals come from the project's own helpers --
    `ratio_ci` for the first, which resamples episodes and recomputes the ratio, and
    `stratified_bootstrap_ci` for the second -- and no bootstrap is written here (rule 3).

    The paired contrast is per episode, on `d / d_start`, which is the only form in which the two
    arms are paired at all: the ratio of means is a single number over the episode set and pairs
    nothing.
    """
    idxs = sorted(set(planner_distances) & set(control_distances) & set(per_episode))
    out = {"n_episodes": len(idxs), "episode_indices": idxs,
           "plan_stream": 'make_rng(eval_seed, "oracle-plans", episode_index)',
           "n_control_plans_per_episode": 1}
    for label in EXEC_LABELS:
        ds = np.array([starts[i] for i in idxs], dtype=float)
        planner = np.array([planner_distances[i][label][per_episode[i]["chosen"]] for i in idxs])
        control = np.array([control_distances[i][label][0] for i in idxs])
        arms = {}
        for name, d in (("planner", planner), ("random_plan", control)):
            point, lo, hi = ratio_ci(d, ds, n_boot=N_BOOT, alpha=ALPHA, seed=seed)
            med, mlo, mhi = stratified_bootstrap_ci(d / ds, statistic=np.median,
                                                    n_boot=N_BOOT, alpha=ALPHA, seed=seed)
            arms[name] = {
                "ratio_of_means": {"point": point, "ci_low": lo, "ci_high": hi,
                                   "statistic": "mean(d)/mean(d_start), bootstrap over episodes"},
                "median_of_ratios": {"point": med, "ci_low": mlo, "ci_high": mhi,
                                     "statistic": "median(d/d_start), bootstrap over episodes"},
                "mean_distance": float(d.mean()),
            }
        pt, lo, hi = paired_difference_ci(planner / ds, control / ds, statistic=np.mean,
                                          n_boot=N_BOOT, alpha=ALPHA, seed=seed)
        out[label] = {
            "arms": arms,
            "paired_difference_of_per_episode_ratios": {
                "point": pt, "ci_low": lo, "ci_high": hi,
                "sign": "negative means the planner ends closer to the target than one uniform plan",
            },
            "episodes_where_the_random_plan_is_better": int(np.sum(control < planner)),
        }
    out["comparable_with_the_published_control"] = False
    out["why_not"] = (
        "instruction 108 §2: the published random-plan number is ten LF-Shoot models over 100 "
        "episodes on graphs 0-9. This is one model on one graph over 50 episodes. It is a control "
        "FOR this measurement and never a confirmation of that one.")
    return out


def control_on_the_same_episodes(globs: dict, n_episodes: int, seed: int = 0) -> dict:
    """§6.2's addition: every control figure beside this measurement, on the SAME episodes.

    `episodes.py:136-140` builds episode *i* from `make_rng(eval_seed, "grn-episode", i)`, the
    index alone, so the first fifty are bit-identical to the first fifty of the hundred -- the
    same episodes, not a sample of them.

    The statistic is the one the records carry, `mean(d) / mean(d_start)`
    (`latentflow/eval/episodes.py:207`), a **ratio of means**. VERIFY's report 145 §4 calibrated
    the prefix shift on `median(d / d_start)` instead, a different statistic; both are computed
    here, each named, because the shift differs between them and the comparison it is weighed
    against is quoted on the first.
    """
    out = {}
    for arm, pattern in globs.items():
        per_seed = {}
        for f in sorted(Path(ROOT).glob(pattern)):
            r = json.loads(Path(f).read_text())
            per = (r.get("extra") or {}).get("per_episode") or {}
            d = np.asarray(per["distance"], dtype=float)
            ds = np.asarray(per["distance_start"], dtype=float)
            per_seed[int(r["seed"])] = {
                "n_committed": int(r["metrics"]["n_episodes"]),
                "ratio_of_means_all": float(d.mean() / ds.mean()),
                "ratio_of_means_prefix": float(d[:n_episodes].mean() / ds[:n_episodes].mean()),
                "median_of_ratios_all": float(np.median(d / ds)),
                "median_of_ratios_prefix": float(np.median((d / ds)[:n_episodes])),
                "committed_metric": float(r["metrics"]["distance_ratio_to_start"]),
            }
        seeds = sorted(per_seed)
        agg = {}
        for stat in ("ratio_of_means", "median_of_ratios"):
            for scope in ("all", "prefix"):
                vals = [per_seed[s][f"{stat}_{scope}"] for s in seeds]
                agg[f"{stat}_{scope}"] = aggregate_over(vals, seed=seed)
        out[arm] = {"per_seed": per_seed, "seeds": seeds, "aggregate_over_seeds": agg,
                    "n_episodes_in_prefix": int(n_episodes)}
    return out


# ---------------------------------------------------------------------------------- driver
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, required=True, help="the run seed (data seed too)")
    ap.add_argument("--episodes", type=int, default=50, help="instruction 107 section 3")
    ap.add_argument("--experiment", default="i107_rank_fidelity")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wm-steps", type=int, default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="results/_smoke/, which D-88 excludes from aggregation whatever "
                         "produced it; for checking the instrument, never for a conclusion")
    ap.add_argument("--reference-glob", default="results/main1/GRN-500/lf_shoot/seed_*.json")
    ap.add_argument("--control-glob",
                    default="results/grn500-random-plan-control/GRN-500/random_plan/seed_*.json")
    ap.add_argument("overrides", nargs="*", help="passed through to scripts/run.py")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_all = time.time()

    def stage(msg):
        print(f"[i107 +{time.time() - t_all:7.1f}s] {msg}", flush=True)

    run_mod = importlib.import_module("run")
    _install_recorders(run_mod)

    run_argv = ["run.py", "--experiment", args.experiment, "--task", "grn500",
                "--method", "lf_shoot", "--seed", str(args.seed),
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
    if CAPTURED["eval"] is None or not CAPTURED["per_episode"]:
        raise SystemExit(
            "the run completed but no candidates were captured. LF-Shoot is the only method "
            "whose planner this file knows how to read, and the seams it wraps are "
            "`ShootingPlanner.plan`, `shoot_plan_fn` and `evaluate_grn`; if any has been "
            "renamed, this stops rather than reporting a measurement of nothing.")

    root = Path(args.results_root) if args.results_root else ROOT / "results"
    if args.smoke:
        root = root / "_smoke"
    rec_path = result_path(root, args.experiment, "GRN-500", "lf_shoot", args.seed)
    record = json.loads(rec_path.read_text())
    eval_seed = int(record["config"]["eval_seed"])
    # The retraining wall and the rollout wall are reported apart, never as one total
    # (instruction 107 section 6.3): a total cannot say which half moved.
    train_wall = float(record["metrics"].get("wm_train_seconds", float("nan")))
    stage(f"run done in {run_wall:.1f}s, of which phase 1 was {train_wall:.1f}s; "
          f"{len(CAPTURED['per_episode'])} episodes captured")

    distances, roll_wall, n_roll = roll_out_candidates(CAPTURED, eval_seed, args.workers, stage)

    # The alignment check: the candidate the model scores highest must be the plan the run
    # actually executed. If it is not, the capture is off by an episode and every number below
    # would be a correlation between one episode's scores and another's outcomes.
    starts = {int(ep.index): float(np.linalg.norm(ep.o_0 - np.asarray(
        CAPTURED["eval"]["target"].x_star))) for ep in CAPTURED["eval"]["episodes"]}
    captured = {i: c for i, c in CAPTURED["per_episode"].items() if i in distances}
    misaligned = misaligned_episodes(captured)
    per_episode = {idx: episode_quantities(cap["scores"], cap["executed"], distances[idx],
                                           starts[idx])
                   for idx, cap in sorted(captured.items())}
    if misaligned:
        raise SystemExit(
            f"the highest-scoring candidate is not the executed plan at episodes {misaligned}: "
            f"the capture is not aligned with the run and no number here would mean anything.")
    stage(f"alignment: the argmax candidate is the executed plan at all {len(per_episode)} episodes")

    # Instruction 108 §2: the random-plan control, run HERE, on the same fifty episodes, under
    # the same model and the same environment. This is what makes §6.2's approximation exact and
    # what removes §6.1's caveat: there is no second run to attribute anything to.
    ev = CAPTURED["eval"]
    any_idx = min(captured)
    cand0 = np.asarray(captured[any_idx]["candidates"][0])
    n_cand = len(captured[any_idx]["candidates"])
    ctrl_tasks = control_plan_tasks(CAPTURED, eval_seed, int(ev["graph"].n_genes),
                                    int(cand0.shape[0]), n_cand)
    control_distances, ctrl_wall, n_ctrl = roll_out_tasks(
        ctrl_tasks, ev, eval_seed, args.workers, stage, "control rollouts")
    live = live_control(per_episode, distances, control_distances, starts)

    idxs = sorted(per_episode)
    rho_obs = [per_episode[i]["rho_obs"] for i in idxs]
    rho_xx = [per_episode[i]["rho_xx"] for i in idxs]
    agg = {
        "rho_obs_mean_of_passes": aggregate_over(rho_obs),
        "rho_xx": aggregate_over(rho_xx),
    }
    for label in EXEC_LABELS:
        agg[f"rho_obs_{label}"] = aggregate_over(
            [per_episode[i]["rho_obs_per_pass"][label] for i in idxs])
        for q in ("regret_fraction_of_start_distance", "regret_fraction_of_spread",
                  "fraction_beaten"):
            agg[f"{q}_{label}"] = aggregate_over([per_episode[i][f"top1_{label}"][q] for i in idxs])

    ceiling = ceiling_report(agg["rho_obs_mean_of_passes"]["trimmed_mean"],
                             agg["rho_xx"]["trimmed_mean"])
    # The ceiling's interval is the square root of rho_xx's, which is exact because the square
    # root is monotone on a percentile interval -- it is not a second bootstrap.
    ceiling["ci_from_rho_xx_interval"] = {
        "low": float(np.sqrt(max(agg["rho_xx"]["ci_low"], 0.0))),
        "high": float(np.sqrt(max(agg["rho_xx"]["ci_high"], 0.0))),
        "how": "sqrt of the rho_xx percentile interval, a monotone transform, not a new bootstrap",
    }
    case = decide_case(agg["rho_obs_mean_of_passes"]["ci_low"],
                       agg["rho_obs_mean_of_passes"]["ci_high"],
                       ceiling["ceiling_sqrt_rho_xx"])

    metrics = {
        "n_episodes": len(idxs),
        "n_candidates": int(per_episode[idxs[0]]["n_candidates"]),
        "n_execution_passes": len(EXEC_LABELS),
        "n_true_rollouts": int(n_roll),
        "rho_obs": agg["rho_obs_mean_of_passes"]["trimmed_mean"],
        "rho_obs_ci_low": agg["rho_obs_mean_of_passes"]["ci_low"],
        "rho_obs_ci_high": agg["rho_obs_mean_of_passes"]["ci_high"],
        "rho_xx": agg["rho_xx"]["trimmed_mean"],
        "rho_xx_ci_low": agg["rho_xx"]["ci_low"],
        "rho_xx_ci_high": agg["rho_xx"]["ci_high"],
        "ceiling_sqrt_rho_xx": ceiling["ceiling_sqrt_rho_xx"],
        "ratio_of_available_ordering": ceiling["ratio_of_available_ordering"],
        "wm_train_seconds": train_wall,
        "rollout_seconds": roll_wall,
        "control_rollout_seconds": ctrl_wall,
        "n_control_rollouts": int(n_ctrl),
        "run_seconds": run_wall,
        "seconds_per_rollout": roll_wall / max(n_roll, 1),
    }
    extra = {
        "aggregates": agg,
        "ceiling": ceiling,
        "case": case,
        "per_episode": {str(i): per_episode[i] for i in idxs},
        "execution": {"eval_seed": eval_seed, "labels": list(EXEC_LABELS),
                      "generator": "make_rng(eval_seed, label, episode_index, candidate)",
                      "n_passes": len(EXEC_LABELS)},
        "walls": {"phase1_retraining_s": train_wall, "true_rollouts_s": roll_wall,
                  "control_rollouts_s": ctrl_wall, "whole_run_s": run_wall,
                  "reported_apart_because": "instruction 107 section 6.3"},
        "source_run_record": str(rec_path.relative_to(ROOT)),
        "substitution_check": substitution_check(record, args.reference_glob),
        "live_control": live,
        "control_on_the_same_episodes": control_on_the_same_episodes(
            {"lf_shoot": args.reference_glob, "random_plan": args.control_glob},
            args.episodes),
        "claims": {
            "licenses_method_claim": False,
            "attributed_to_the_control_run": False,
            "one_environment_only": True,
            "a_success_here_is_not_the_result": True,
            "note": ("instruction 107 section 6.1: the model is RETRAINED, so no sentence may "
                     "attribute this number to the run that produced the published random-plan "
                     "control. Same recipe at the same seed, not the same model. Instruction 108 "
                     "section 2 supplies the control that CAN be attributed to this model, and "
                     "adds two limits that travel with the number: this is ONE environment, and "
                     "seed 100 is the graph every configuration was tuned on (D-37), so a failure "
                     "here is the strongest negative evidence available and a success here is not "
                     "the result. The asymmetry's own premise is unmeasured: selection pressure "
                     "at seed 100 was applied on D-53's criterion and ranking fidelity was never "
                     "part of it."),
        },
    }
    out = save_result(root, args.experiment, "GRN-500", "lf_shoot", args.seed, metrics,
                      record["config"], record["device"], time.time() - t_all, extra=extra)
    stage(f"wrote {out.relative_to(ROOT)}")
    a = live[EXEC_LABELS[0]]
    stage("live control, pass a: planner "
          f"{a['arms']['planner']['ratio_of_means']['point']:.6f} vs random "
          f"{a['arms']['random_plan']['ratio_of_means']['point']:.6f} (ratio of means); paired "
          f"{a['paired_difference_of_per_episode_ratios']['point']:+.6f} "
          f"[{a['paired_difference_of_per_episode_ratios']['ci_low']:+.6f}, "
          f"{a['paired_difference_of_per_episode_ratios']['ci_high']:+.6f}]")
    stage(f"rho_obs {metrics['rho_obs']:.4f} [{metrics['rho_obs_ci_low']:.4f}, "
          f"{metrics['rho_obs_ci_high']:.4f}] | rho_xx {metrics['rho_xx']:.4f} | "
          f"ceiling {metrics['ceiling_sqrt_rho_xx']:.4f} | case {case['case']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

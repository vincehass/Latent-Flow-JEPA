#!/usr/bin/env python
"""Measure a method's per-step GPU cost on a short run, and project the full budget from it.

Why this exists. Gate G1 (Sun 20 Dec) needs a GPU-hour figure for all nine `tab:grn` method
rows. The plan was one full-budget seed-0 pilot per method (`slurm/submit_g1_pilots.sh`), and
the first of them, job 10189796, was submitted 2026-12-12T10:42 and had not started 27 hours
later: it sat at rank 18,582 of 28,353 pending jobs, with no start-time estimate. An 8-hour
request lands in Fir's 12-hour GPU tier, where our fairshare buys very little backfill; the one
GPU job of ours that has ever run asked for ten minutes and waited 2h38m. Nine 8-hour pilots
will not return before G1, so the end-to-end route cannot produce the number in time.

A short run can. Phase 1 is `world_model.steps` identical optimiser steps and phase 2 is
`planner.steps` identical ones, so seconds-per-step measured over a few hundred steps, times the
configured step count, is a projection resting on one assumption -- that the per-step cost does
not drift -- rather than on a guess. This script makes that projection, and it makes it the way
the GRN cost pilot already did (`projected_cpu_h_per_seed` in
`results/_smoke/pilot-grn-cost/...`): committed code, arithmetic on measured seconds, written
into a results record. Nothing here is typed into a report by hand.

What it is NOT: a substitute for the pilot's own numbers. It measures cost, not quality. Job
10189796 is deliberately left queued, and when it runs its measured wall time is the check on
this projection. The record says `is_projection: true` in so many words.

Second job, same run. VERIFY report 019 note 2 asks whether phase 1 is bit-exact on CUDA -- it
is on CPU and is not on MPS (~1e-7 relative). That decides whether the world-model cache's 1e-5
integrity tolerance could be zero on Fir, and it needs two trainings of the same seed on the
same GPU, which is exactly what this script already has to run. `--repeat-for-determinism`
trains twice into two separate cache directories and compares the two checkpoints
tensor-by-tensor.

    python scripts/probe_gpu_cost.py --method lf_gfn --wm-steps 500 --tb-steps 100 \
        --episodes 5 --repeat-for-determinism

Written under `results/_smoke/`: a projection is not an experiment, and must never be
aggregated.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from latentflow.utils.config import load_config
from latentflow.utils.results import anonymise_path, save_result

ROOT = Path(__file__).resolve().parents[1]


def full_budget(method: str, task: str) -> dict:
    """The configured full budget, read from the same layers `scripts/run.py` resolves.

    Read rather than passed in: a projection against a hard-coded 20,000 would quietly go stale
    the day the config changes, and the number it produced would still look right.
    """
    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/methods/{method}.yaml",
                      ROOT / f"configs/tasks/{task}.yaml", overrides=["seed=0"])
    return {
        # `train.steps`, not `world_model.steps`: phase 1's step count belongs to the optimiser
        # block, and the `world_model` block holds the architecture.
        "world_model_steps": int(cfg["train"]["steps"]),
        # A planner with no training phase -- every external baseline, and the shooting planners
        # -- has no `planner.steps`. Phase 2 is then setup, not training, and does not scale.
        "planner_steps": int(cfg.get("planner", {}).get("steps", 0) or 0),
        "eval_episodes": int(cfg["protocol"]["episodes_per_seed"]),
        "seeds": len(cfg["protocol"]["eval_seeds"]),
    }


def one_run(method: str, task: str, seed: int, wm_steps: int, tb_steps: int, episodes: int,
            results_root: Path, cache_dir: Path, data_root: str | None,
            overrides: list[str]) -> dict:
    """Run `scripts/run.py` once at a reduced budget and return the record it wrote."""
    cmd = [sys.executable, "scripts/run.py", "--experiment", "g1-probe", "--task", task,
           "--method", method, "--seed", str(seed), "--smoke",
           "--wm-steps", str(wm_steps), "--tb-steps", str(tb_steps),
           "--episodes", str(episodes), "--results-root", str(results_root),
           "--wm-cache", str(cache_dir), *overrides]
    if data_root:
        cmd += ["--data-root", data_root]
    print(f"[probe] {anonymise_path(' '.join(cmd))}", flush=True)
    out = subprocess.run(cmd, cwd=ROOT, text=True, check=False)
    if out.returncode != 0:
        raise SystemExit(f"the probe run failed with exit code {out.returncode}")
    # `--smoke` nests the record under `_smoke/`; the task row name is the task's own.
    hits = sorted(results_root.rglob("seed_*.json"))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one record under {results_root}, found {len(hits)}")
    return json.loads(hits[0].read_text())


def compare_checkpoints(a: Path, b: Path) -> dict:
    """Tensor-by-tensor comparison of two world-model checkpoints trained from the same seed."""
    files = [sorted(d.rglob("*.pt")) for d in (a, b)]
    for d, f in zip((a, b), files, strict=True):
        if len(f) != 1:
            raise SystemExit(f"expected one checkpoint under {anonymise_path(d)}, found {len(f)}")
    sa = torch.load(files[0][0], map_location="cpu", weights_only=False)["state_dict"]
    sb = torch.load(files[1][0], map_location="cpu", weights_only=False)["state_dict"]
    if sa.keys() != sb.keys():
        raise SystemExit("the two checkpoints hold different parameters")
    identical, worst_abs, worst_rel, worst_name = 0, 0.0, 0.0, ""
    for k in sa:
        x, y = sa[k].double(), sb[k].double()
        if torch.equal(sa[k], sb[k]):
            identical += 1
            continue
        abs_d = float((x - y).abs().max())
        rel_d = abs_d / max(1e-30, float(x.abs().max()))
        if abs_d > worst_abs:
            worst_abs, worst_rel, worst_name = abs_d, rel_d, k
    return {"n_tensors": len(sa), "n_bit_identical": identical,
            "bit_exact": identical == len(sa), "max_abs_diff": worst_abs,
            "max_rel_diff": worst_rel, "worst_tensor": worst_name}


def project(rec: dict, budget: dict, tb_steps: int, shared_world_model: bool) -> dict:
    """Scale the measured per-unit costs up to the configured budget.

    The run's wall time splits into three parts that scale with the budget -- phase 1 by steps,
    phase 2 by steps, evaluation by episodes -- and a remainder that does not: importing torch,
    loading 35,000 plans, building the target. The remainder is carried across unscaled rather
    than dropped, because on a short run it is most of the wall time and dropping it would make
    the projection look better than the thing it predicts.
    """
    m = rec["metrics"]
    measured = {"wm_seconds": float(m["wm_train_seconds"]), "wm_steps": int(m["wm_steps"]),
                "phase2_seconds": float(m["phase2_seconds"]),
                "eval_seconds": float(m["eval_seconds"]),
                "episodes": int(m["n_episodes"]),
                "plan_seconds_median": float(m["plan_seconds_median"])}
    # `tb_steps` is what this probe asked for, not something read back out of the record: the
    # phase-2 metrics a method reports differ by method, and a planner that does not train
    # reports no step count at all.
    overhead = float(rec["wall_time_s"]) - (measured["wm_seconds"] + measured["phase2_seconds"]
                                            + measured["eval_seconds"])
    per_wm_step = measured["wm_seconds"] / max(1, measured["wm_steps"])
    scales = bool(budget["planner_steps"]) and bool(tb_steps)
    per_tb_step = measured["phase2_seconds"] / tb_steps if scales else 0.0
    per_episode = measured["eval_seconds"] / max(1, measured["episodes"])

    phase1 = per_wm_step * budget["world_model_steps"]
    # A planner that does not train pays its phase-2 cost once whatever the budget, so the
    # measured seconds carry across unscaled rather than being multiplied by a step count of 0.
    phase2 = per_tb_step * budget["planner_steps"] if scales else measured["phase2_seconds"]
    evaluation = per_episode * budget["eval_episodes"]
    total = overhead + phase1 + phase2 + evaluation
    # Instruction 013: the five LF methods share one world model per (task, seed), so a seed pays
    # phase 1 once however many LF rows read it. The per-row figure below is what one row costs
    # when it does NOT train phase 1 itself.
    without_phase1 = overhead + phase2 + evaluation
    return {
        "measured": measured, "tb_steps_run": tb_steps,
        "phase2_scales_with_the_budget": scales,
        "fixed_overhead_seconds": overhead,
        "seconds_per_world_model_step": per_wm_step,
        "seconds_per_planner_step": per_tb_step,
        "seconds_per_eval_episode": per_episode,
        "projected_phase1_seconds": phase1,
        "projected_phase2_seconds": phase2,
        "projected_eval_seconds": evaluation,
        "projected_seconds_per_seed": total,
        "projected_gpu_h_per_seed": total / 3600.0,
        "projected_gpu_h_all_seeds": total * budget["seeds"] / 3600.0,
        "projected_gpu_h_per_seed_without_phase1": without_phase1 / 3600.0,
        "projected_gpu_h_all_seeds_without_phase1": without_phase1 * budget["seeds"] / 3600.0,
        "shared_world_model_assumed": shared_world_model,
        "is_projection": True,
        "projection_basis": (
            f"per-step cost measured over {measured['wm_steps']} phase-1 and {tb_steps} phase-2 "
            f"steps and {measured['episodes']} episodes, scaled to the configured "
            f"{budget['world_model_steps']}/{budget['planner_steps']} steps and "
            f"{budget['eval_episodes']} episodes. Assumes the per-step cost does not drift with "
            f"the step count. Excludes queue time. Job 10189796 is the end-to-end check."),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True)
    ap.add_argument("--task", default="grn500")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wm-steps", type=int, default=500)
    ap.add_argument("--tb-steps", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--experiment", default="g1-gpu-cost-probe",
                    help="the experiment name the record is filed under. It has to differ per GPU "
                         "type: `result_path` is (experiment, task, method, seed) and carries no "
                         "device, so a second platform's probe lands on the first's record and "
                         "overwrites it. That is not hypothetical -- the first LUMI probe "
                         "overwrote the H100's record, which D-1 keeps as the cross-check for the "
                         "GCD numbers. The LUMI template passes `lumi-gpu-cost-probe`.")
    ap.add_argument("--workspace", default=None,
                    help="where the two inner runs write. Default: a temporary directory, "
                         "deliberately NOT under --results-root -- the inner runs write a "
                         "world-model checkpoint each, and a 500-gene checkpoint has no business "
                         "in a committed results tree. Only the projection record is kept.")
    ap.add_argument("--repeat-for-determinism", action="store_true",
                    help="train phase 1 twice and compare the checkpoints (VERIFY 019 note 2)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    t0 = time.time()
    budget = full_budget(args.method, args.task)
    scratch = Path(args.workspace or tempfile.mkdtemp(prefix=f"lf-probe-{args.method}-"))
    first, second = scratch / "run_a", scratch / "run_b"
    rec = one_run(args.method, args.task, args.seed, args.wm_steps, args.tb_steps,
                  args.episodes, first / "results", first / "wm_cache", args.data_root,
                  args.overrides)
    determinism = None
    if args.repeat_for_determinism:
        rec_b = one_run(args.method, args.task, args.seed, args.wm_steps, args.tb_steps,
                        args.episodes, second / "results", second / "wm_cache", args.data_root,
                        args.overrides)
        determinism = compare_checkpoints(first / "wm_cache", second / "wm_cache")
        # A second, independent reading of the same question: the end-point losses phase 1
        # measures are a scalar summary of every weight, so if they agree to the last bit the
        # training did too, and if they do not the checkpoint comparison says by how much.
        determinism["train_end_point_relative_a"] = rec["metrics"]["train_end_point_relative"]
        determinism["train_end_point_relative_b"] = rec_b["metrics"]["train_end_point_relative"]
        determinism["end_point_bit_identical"] = (
            rec["metrics"]["train_end_point_relative"]
            == rec_b["metrics"]["train_end_point_relative"])

    projection = project(rec, budget, args.tb_steps, shared_world_model=True)
    metrics = {k: v for k, v in projection.items() if isinstance(v, (int, float, bool))}
    extra = {"budget": budget, "projection": projection,
             "determinism": determinism, "probe_record_device": rec["device"],
             "probe_git_sha": rec["git_sha"], "probe_git_dirty": rec["git_dirty"]}
    path = save_result(args.results_root, args.experiment, args.task, args.method,
                       args.seed, metrics, rec["config"], rec["device"],
                       wall_time_s=time.time() - t0, extra=extra)
    print(json.dumps({"record": anonymise_path(path), **metrics,
                      "determinism": determinism}, indent=2, default=float))


if __name__ == "__main__":
    main()

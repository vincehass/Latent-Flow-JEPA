#!/usr/bin/env python
"""Project an experiment's GPU-hours from measured probe records and the real run counts.

Instruction 017 section 3, last bullet: "Write the projected GPU-h for every remaining experiment
into `docs/BUDGET.md`, at the measured LUMI rate."

Nothing here is a new measurement and nothing here is typed in. The per-step and per-episode rates
come from the cost-probe records under `results/_smoke/<experiment>/<task>/<method>/seed_0.json`,
one per method; the run counts come from `scripts/wm_cache_plan.py` and `latentflow/utils/tuning.py`
the same way `slurm/submit.sh` sizes its arrays; the budget shape -- 20,000 phase-1 steps, 2,000
planner steps, 100 test episodes, and half of each for a tuning run with 50 validation episodes --
comes from `configs/base.yaml`. This script exists so that `docs/BUDGET.md` quotes arithmetic a
reader can re-run instead of arithmetic BUILD did once in its head.

    python scripts/budget_plan.py --probe-experiment lumi-gpu-cost-probe --task grn500
    python scripts/budget_plan.py --probe-experiment g1-gpu-cost-probe --task grn500   # the H100

**A rate is per (method, task, platform).** The LUMI probes measure GRN-500 only, so this script
refuses a task it has no probe for rather than reusing GRN-500's: a Maze2D episode is a 2-D point
mass and a GRN-500 episode is a 500-gene Langevin integration, and the eval term is most of a run.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.utils.config import load_config
from latentflow.utils.tuning import sample_configs, sampler_seed

LF_METHODS = ("lf_gfn", "lf_gfn_product", "lf_joint", "lf_cem", "lf_shoot")
BASELINES = ("hwm", "sigreg_wm", "pldm", "latdiff")


def rates(probe_experiment: str, task: str, method: str, results_root: Path) -> dict:
    """The measured rate for one method, straight out of its probe record."""
    path = results_root / probe_experiment / task / method / "seed_0.json"
    if not path.is_file():
        raise SystemExit(
            f"no probe record for {method} on {task} at {path}. A rate is per (method, task, "
            f"platform) and this script will not substitute another method's or another task's: "
            f"run slurm/lumi_gpu_probe.sbatch with METHOD={method}.")
    record = json.loads(path.read_text())
    if record.get("git_dirty"):
        raise SystemExit(f"{path} has git_dirty: true. Re-run the probe from a clean tree; a "
                         f"budget that the whole GPU plan rests on should not carry the caveat.")
    m = record["metrics"]
    return {"method": method, "git_sha": record["git_sha"], "device": record.get("device"),
            "s_wm": float(m["seconds_per_world_model_step"]),
            "s_tb": float(m["seconds_per_planner_step"]),
            "s_ep": float(m["seconds_per_eval_episode"]),
            "overhead": float(m["fixed_overhead_seconds"])}


def run_hours(r: dict, *, wm_steps: int, tb_steps: int, episodes: int) -> float:
    """One run's GPU-hours at this method's measured rate. `wm_steps=0` is a cache hit."""
    seconds = (wm_steps * r["s_wm"] + tb_steps * r["s_tb"]
               + episodes * r["s_ep"] + r["overhead"])
    return seconds / 3600.0


def n_configs(task: str, method: str) -> int:
    """How many DISTINCT tuning configurations this method has (DEV-008, PAPER_TODO 29).

    `app:common` asks for 20 and a method whose grid holds fewer points has fewer -- LF-Shoot has
    one. Read the same way `scripts/tuning_plan.py` and `slurm/submit.sh` read it, so a budget and
    an array cannot disagree about how many runs a sweep is.
    """
    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{task}.yaml",
                      ROOT / f"configs/methods/{method}.yaml")
    space = cfg.get("search_space", {}) or {}
    n = int(cfg["protocol"]["tuning_configs"])
    return len(sample_configs(space, n, sampler_seed(method, task)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe-experiment", default="lumi-gpu-cost-probe")
    ap.add_argument("--task", default="grn500")
    ap.add_argument("--results-root", default=str(ROOT / "results" / "_smoke"))
    ap.add_argument("--seeds", type=int, default=None, help="default: the protocol's 10")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    # The planner's step count lives in the method layer, not in base.yaml, so the budget shape is
    # read with a method on top -- LF-GFN, the method the 2,000 was budgeted for (D-21).
    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{args.task}.yaml",
                      ROOT / "configs/methods/lf_gfn.yaml")
    proto = cfg["protocol"]
    seeds = args.seeds or len(proto["eval_seeds"])
    full = {"wm_steps": int(cfg["train"]["steps"]),
            "tb_steps": int(cfg["planner"]["steps"]),
            "episodes": int(proto["episodes_per_seed"])}
    frac = float(proto["tuning_budget_fraction"])
    tune = {"wm_steps": int(full["wm_steps"] * frac), "tb_steps": int(full["tb_steps"] * frac),
            "episodes": int(proto["validation_episodes"])}

    root = Path(args.results_root)
    R = {m: rates(args.probe_experiment, args.task, m, root)
         for m in (*LF_METHODS, *BASELINES)}

    # ---- final runs: 5 LF methods share ONE world model per seed (D-42/DEV-008); each baseline
    # trains its own. One LF run per seed pays phase 1 and the other four are cache hits; which
    # method pays is arbitrary, so the first LF method is charged it.
    lf_full = run_hours(R[LF_METHODS[0]], **full)
    lf_cached = [run_hours(R[m], **{**full, "wm_steps": 0}) for m in LF_METHODS[1:]]
    per_seed_lf = lf_full + sum(lf_cached)
    final_lf = seeds * per_seed_lf
    final_base = seeds * sum(run_hours(R[m], **full) for m in BASELINES)

    # ---- tuning: the world-model block is swept ONCE with --phase1-only (DEV-008), then each
    # method's own sweep varies its planner with that model frozen, so LF sweeps are cache hits
    # and the baselines train their own at half budget.
    wm_sweep_n = n_configs(args.task, "world_model")
    wm_sweep = wm_sweep_n * run_hours(R[LF_METHODS[0]],
                                      **{**tune, "tb_steps": 0, "episodes": 0})
    tune_lf, tune_base, counts = 0.0, 0.0, {}
    for m in LF_METHODS:
        counts[m] = n_configs(args.task, m)
        tune_lf += counts[m] * run_hours(R[m], **{**tune, "wm_steps": 0})
    for m in BASELINES:
        counts[m] = n_configs(args.task, m)
        tune_base += counts[m] * run_hours(R[m], **tune)

    out = {
        "probe_experiment": args.probe_experiment, "task": args.task, "seeds": seeds,
        "device": R[LF_METHODS[0]]["device"],
        "budget_full": full, "budget_tuning": tune,
        "per_method_gpu_h": {m: {"own_world_model": round(run_hours(R[m], **full), 5),
                                 "cached_world_model":
                                     round(run_hours(R[m], **{**full, "wm_steps": 0}), 5),
                                 "one_tuning_config": round(
                                     run_hours(R[m], **({**tune, "wm_steps": 0}
                                                        if m in LF_METHODS else tune)), 5),
                                 "n_tuning_configs": counts[m]} for m in (*LF_METHODS, *BASELINES)},
        "final_runs": {"n_runs": seeds * (len(LF_METHODS) + len(BASELINES)),
                       "n_world_models": seeds + seeds * len(BASELINES),
                       "lf_gpu_h": round(final_lf, 4), "baseline_gpu_h": round(final_base, 4),
                       "gpu_h": round(final_lf + final_base, 4)},
        "tuning_runs": {"world_model_sweep_configs": wm_sweep_n,
                        "n_runs": wm_sweep_n + sum(counts.values()),
                        "world_model_sweep_gpu_h": round(wm_sweep, 4),
                        "lf_planner_gpu_h": round(tune_lf, 4),
                        "baseline_gpu_h": round(tune_base, 4),
                        "gpu_h": round(wm_sweep + tune_lf + tune_base, 4)},
    }
    out["total_gpu_h"] = round(out["final_runs"]["gpu_h"] + out["tuning_runs"]["gpu_h"], 4)

    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    print(f"[budget] {args.task} on {out['device']}, probe `{args.probe_experiment}`, "
          f"{seeds} seeds")
    print(f"[budget] full run  = {full['wm_steps']} phase-1 + {full['tb_steps']} phase-2 steps "
          f"+ {full['episodes']} episodes")
    print(f"[budget] tuning run = {tune['wm_steps']} + {tune['tb_steps']} steps "
          f"+ {tune['episodes']} validation episodes")
    print(f"[budget] final runs: {out['final_runs']['n_runs']} runs, "
          f"{out['final_runs']['n_world_models']} world models -> "
          f"{out['final_runs']['gpu_h']} GPU-h "
          f"(LF {out['final_runs']['lf_gpu_h']}, baselines {out['final_runs']['baseline_gpu_h']})")
    print(f"[budget] tuning: {out['tuning_runs']['n_runs']} runs "
          f"({wm_sweep_n} world-model + {sum(counts.values())} per-method) -> "
          f"{out['tuning_runs']['gpu_h']} GPU-h")
    print(f"[budget] TOTAL {out['total_gpu_h']} GPU-h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

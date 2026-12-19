"""E9's sweep: CEM mean against best elite on mirror-symmetric PushT-2 (M3.3, P7).

`app:design` for E9: mirror-symmetric PushT-2; LF-CEM executing (i) the final mean and (ii) the
best elite, at populations {32, 128, 512}; LF-GFN for reference. Metrics: SR, and the distance of
the CEM mean from the symmetry point.

Same plan as `scripts/run_e5_maze.py` and `scripts/run_e6_scaling.py`, and for the same reason:
**this script runs nothing of its own.** Each point is an ordinary
`scripts/run.py --task pusht2 --method lf_cem` run with `task.symmetric`, `method.execute` and
`method.population` overridden -- all three real settings their configs declare, because
`latentflow/utils/config.py` refuses an override for a key no config owns.

**P7's decision rule is paired**, so the two executions must be run at the same seed and the same
population. `p7_cem_mean_vs_best_elite` takes `(sr_best_elite, sr_mean)` and bootstraps the paired
difference, so a sweep that ran them at different seeds would feed a paired test unpaired data and
the CI would be wrong in a direction nobody could see. The aggregator pairs by seed and refuses a
seed present in one arm and not the other.

**And it carries `prop:cem`'s premise with the result.** The proposition assumes the objective is
mirror-symmetric. CEM optimises the frozen world model's reward, not the simulator's; the true
reward on these episodes is symmetric to about 5e-7, but whether the learned one is, is a property
of training. `scripts/run.py` records `model_symmetry_gap_rel` on every symmetric run, and this
aggregator puts it beside the verdict -- because a null P7 with a symmetric model is a result about
`prop:cem`, and a null P7 with an asymmetric model is a result about the world model.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TASK_LABEL = "PushT-2"
POPULATIONS = (32, 128, 512)       # `app:design`
EXECUTIONS = ("best_elite", "mean")
REFERENCE = ("lf_gfn", "lf_gfn")   # (method, arm): LF-GFN "for reference", no execution axis
# The premise. Below this, the model's mirror asymmetry is small against the spread of the reward
# CEM ranks by, and `prop:cem` applies; above it, a null result is about the model. Not a
# pre-registered threshold and not used to decide anything -- it is printed beside the verdict so
# a reader is told which of the two readings is available. ORCHESTRATOR's to set or drop.
PREMISE_NOTE_AT = 0.1


def arm_label(execution: str, population: int) -> str:
    return f"cem_{execution}_pop{int(population)}"


def overrides(execution: str | None, population: int | None) -> list[str]:
    out = ["task.symmetric=true"]
    if execution is not None:
        out.append(f"method.execute={execution}")
    if population is not None:
        out.append(f"method.population={int(population)}")
    return out


def command(method: str, arm: str, execution: str | None, population: int | None, seed: int,
            experiment: str, *, smoke: bool = False, data_root: str | None = None,
            results_root: str | None = None) -> list[str]:
    cmd = [sys.executable, "scripts/run.py", "--experiment", f"{experiment}/{arm}",
           "--task", "pusht2", "--method", method, "--seed", str(seed)]
    if smoke:
        cmd.append("--smoke")
    if data_root:
        cmd += ["--data-root", str(data_root)]
    if results_root:
        cmd += ["--results-root", str(results_root)]
    return [*cmd, *overrides(execution, population)]


def arms() -> list[tuple[str, str, str | None, int | None]]:
    """`(method, arm, execution, population)` for every point of the sweep, reference included."""
    out = [("lf_cem", arm_label(e, p), e, p) for p in POPULATIONS for e in EXECUTIONS]
    out.append((REFERENCE[0], REFERENCE[1], None, None))
    return out


def plan(experiment: str, seeds, *, smoke: bool = False, data_root: str | None = None,
         results_root: str | None = None) -> list[list[str]]:
    return [command(m, a, e, p, s, experiment, smoke=smoke, data_root=data_root,
                    results_root=results_root)
            for m, a, e, p in arms() for s in seeds]


def aggregate(results_root: Path, experiment: str) -> dict:
    """SR and symmetry distance per arm, paired by seed, plus `prop:cem`'s premise."""
    by_arm: dict[str, dict] = {}
    for method, arm, _e, _p in arms():
        d = Path(results_root, experiment, arm, TASK_LABEL, method)
        rows = {}
        for path in sorted(d.glob("seed_*.json")):
            rec = json.loads(path.read_text())
            m = rec["metrics"]
            if rec["extra"].get("cell", {}).get("episode_set") != "mirror-symmetric (E9)":
                raise SystemExit(
                    f"{path} was scored on the STANDARD PushT-2 episodes, not E9's symmetric "
                    f"ones: `task.symmetric` did not reach the run. P7 would then be a comparison "
                    f"on a task with no symmetry for the CEM mean to sit at.")
            seed = int(path.stem.split("_")[1])
            rows[seed] = {
                "success_rate": float(m["success_rate"]),
                "mean_log_reward": float(m["mean_log_reward"]),
                "cem_mean_symmetry_distance": m.get("cem_mean_symmetry_distance"),
                "model_symmetry_gap_rel": m.get("model_symmetry_gap_rel"),
            }
        if rows:
            by_arm[arm] = rows
    if not by_arm:
        raise SystemExit(f"no records under {Path(results_root, experiment)}; run the plan first "
                         f"(`--print-plan` writes the commands)")

    out: dict = {"arms": by_arm, "populations": list(POPULATIONS), "p7_by_population": {}}
    for pop in POPULATIONS:
        a, b = arm_label("best_elite", pop), arm_label("mean", pop)
        if a not in by_arm or b not in by_arm:
            continue
        shared = sorted(set(by_arm[a]) & set(by_arm[b]))
        unpaired = sorted((set(by_arm[a]) | set(by_arm[b])) - set(shared))
        if unpaired:
            raise SystemExit(
                f"population {pop}: seeds {unpaired} ran in one execution arm and not the other. "
                f"P7's rule is a PAIRED difference, so feeding it these would compare different "
                f"seed sets under a test that assumes the same ones.")
        if not shared:
            continue
        from latentflow.stats.predictions import p7_cem_mean_vs_best_elite
        verdict = p7_cem_mean_vs_best_elite([by_arm[a][s]["success_rate"] for s in shared],
                                            [by_arm[b][s]["success_rate"] for s in shared])
        gaps = [by_arm[a][s]["model_symmetry_gap_rel"] for s in shared
                if by_arm[a][s]["model_symmetry_gap_rel"] is not None]
        verdict["n_seeds"] = len(shared)
        # `prop:cem`'s premise travels WITH the verdict, never separately: a null here means one
        # thing if the model's reward was symmetric and another if it was not.
        verdict["model_symmetry_gap_rel"] = (sum(gaps) / len(gaps)) if gaps else None
        verdict["premise_holds"] = (None if not gaps
                                    else bool(verdict["model_symmetry_gap_rel"] < PREMISE_NOTE_AT))
        out["p7_by_population"][str(pop)] = verdict
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--experiment", default="e9")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--aggregate", metavar="OUT.json")
    ap.add_argument("--print-plan", action="store_true")
    ap.add_argument("--run", action="store_true",
                    help="execute the plan here, in series. For a smoke; this script does not "
                         "submit.")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    seeds = range(2 if args.smoke else args.seeds)
    if args.aggregate:
        data = aggregate(Path(args.results_root), args.experiment)
        Path(args.aggregate).parent.mkdir(parents=True, exist_ok=True)
        Path(args.aggregate).write_text(json.dumps(data, indent=2, sort_keys=True))
        print(f"[e9] wrote {args.aggregate}: {len(data['arms'])} arms")
        for pop, v in sorted(data["p7_by_population"].items(), key=lambda kv: int(kv[0])):
            premise = ("premise holds" if v["premise_holds"]
                       else "PREMISE DOES NOT HOLD" if v["premise_holds"] is False
                       else "premise not measured")
            print(f"[e9]   pop {pop}: P7 supported={v['supported']} "
                  f"(SR difference {v['sr_difference']:+.4f}, CI {v['ci']}), "
                  f"{v['n_seeds']} seeds, model symmetry gap "
                  f"{v['model_symmetry_gap_rel']!s:.6} -- {premise}")
        return 0

    cmds = plan(args.experiment, seeds, smoke=args.smoke, data_root=args.data_root,
                results_root=args.results_root)
    if args.print_plan or not args.run:
        for c in cmds:
            print(" ".join(c))
        print(f"[e9] {len(cmds)} runs = {len(arms())} arms x {len(seeds)} seeds.", file=sys.stderr)
        return 0
    for i, c in enumerate(cmds, 1):
        print(f"[e9] {i}/{len(cmds)}: {' '.join(c)}", flush=True)
        out = subprocess.run(c, cwd=ROOT, check=False)
        if out.returncode != 0:
            print(f"[e9] run {i} failed with {out.returncode}; stopping so P7 is not read from a "
                  f"partial sweep", file=sys.stderr)
            return out.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

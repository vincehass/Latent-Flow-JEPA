"""E5's Maze2D-2 panel: the beta sweep on a task with a world model (M3.2).

`docs/EXPERIMENTS.md` E5 sweeps `beta in {1,2,4,8,16}` plus a linear `1 -> 16` anneal on three
tasks. `scripts/run_e5_coordination.py` is the coordination game, which needs neither a world model
nor a cluster. This is Maze2D-2, which needs both, and which was blocked on ESC-019 until the
Maze2D-N run path and its NashConv existed (build reports 052 and 053).

**This script runs nothing of its own.** Each point of the sweep is an ordinary
`scripts/run.py --task maze2d --method lf_gfn_product --nashconv` run with `planner.beta.start` and
`planner.beta.end` overridden; a second training loop here would be a second implementation of
phase 2, which `prompts/BUILD.md` forbids for exactly the reason that matters here -- the sweep must
measure beta and nothing else. What this script does is emit those commands and aggregate the
records they write.

**The panel's NashConv is a LOWER BOUND and the figure must say so.** The coordination game's is
exact: `CoordinationGame.exact_nashconv` enumerates all `2^2 = 4` plans. Maze2D-2's cannot be --
`5^50` joint plans per episode -- so `latentflow/eval/metrics.py::nashconv` takes a restricted max
over 200 sampled candidates per agent, which, as its own docstring says, "is a lower bound on the
true NashConv in the candidate dimension". Two panels of one figure therefore hold two different
kinds of quantity, and a reader cannot tell from a line. So the spec carries `estimator` and
`scripts/fig_e5.py` marks a sampled panel; that mark is deliberately NOT the hollow one the
float32-resolution flag draws, because "estimated by sampling" and "at the arithmetic's resolution"
are two reasons and one marker for both is how they come apart (VERIFY 054 note 1).

It matters for P4's verdict and not only for the picture. `prop:softnash`(c) predicts NashConv
**below** the bound, and a lower bound lying below a ceiling is weaker evidence than a measurement
lying below it -- consistent with the true value being above. `docs/PAPER_TODO.md` carries that; the
decision rule in `latentflow/stats/predictions.py` is pre-registered and is NOT changed here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TASK_LABEL = "Maze2D-2"            # `latentflow.utils.results.task_label`, which the records use
METHOD = "lf_gfn_product"          # E5 is LF-GFN-(x) alone; the sweep is over beta, not method
BETAS = (1.0, 2.0, 4.0, 8.0, 16.0)
ANNEALED = "annealed"
N_AGENTS = 2                       # `tab:twoagent`'s column, and E5's row in docs/EXPERIMENTS.md
HORIZON = 50                       # latentflow.envs.maze2d.HORIZON
N_ACTIONS = 5                      # latentflow.envs.maze2d.N_ACTIONS
PANEL = "Maze2D-2"
# `latentflow/eval/metrics.py`'s own constants, repeated into the record so a reader of the figure
# data sees what the max was taken over without opening the source.
N_OPPONENTS, N_CANDIDATES = 64, 200


def beta_label(beta: float | str) -> str:
    """The sub-experiment directory, spelled exactly as `run_e5_coordination.py` spells it.

    `save_result` uses `experiment` verbatim, so two runs that differ only in a `planner.beta`
    override would collide on one path and the second would overwrite the first.
    """
    if beta == ANNEALED:
        return ANNEALED
    return f"beta_{int(beta) if float(beta).is_integer() else beta}"


def overrides(beta: float | str) -> list[str]:
    """The beta this point is measured at, as `scripts/run.py` positional overrides.

    A fixed point sets `start` and `end` to the SAME value: that is what makes it comparable to the
    bound at that beta rather than to a schedule that passed through it. The annealed point is the
    protocol's own schedule and overrides nothing, so a typo there would be measuring a default
    rather than the anneal -- `tests/test_e5_maze.py` pins that it stays empty.
    """
    if beta == ANNEALED:
        return []
    return [f"planner.beta.start={beta}", f"planner.beta.end={beta}"]


def command(beta: float | str, seed: int, experiment: str, *, smoke: bool = False,
            data_root: str | None = None, results_root: str | None = None) -> list[str]:
    """One point of the sweep, as a `scripts/run.py` command line.

    `data_root` and `results_root` are passed through rather than left to the environment: on a
    cluster both are explicit paths, and a smoke has to be able to write somewhere that is not
    `results/`, since a smoke record under a real experiment path is one `scripts/aggregate.py`
    would pick up.
    """
    cmd = [sys.executable, "scripts/run.py",
           "--experiment", f"{experiment}/{beta_label(beta)}",
           "--task", "maze2d", "--method", METHOD, "--seed", str(seed), "--nashconv"]
    if smoke:
        cmd.append("--smoke")
    if data_root:
        cmd += ["--data-root", str(data_root)]
    if results_root:
        cmd += ["--results-root", str(results_root)]
    return [*cmd, *overrides(beta)]


def plan(experiment: str, seeds: range, *, smoke: bool = False, data_root: str | None = None,
         results_root: str | None = None) -> list[list[str]]:
    return [command(b, s, experiment, smoke=smoke, data_root=data_root,
                    results_root=results_root)
            for b in (*BETAS, ANNEALED) for s in seeds]


def aggregate(results_root: Path, experiment: str) -> dict:
    """The JSON `scripts/fig_e5.py --data` reads, built only from records that exist.

    A beta with no records is left out rather than filled, as in the coordination panel: a sweep
    drawn from four betas is a partial experiment and says so, where one silently interpolated to
    five is a claim.
    """
    by_beta: dict[str, list[float]] = {}
    annealed: list[float] = []
    for beta in (*BETAS, ANNEALED):
        d = Path(results_root, experiment, beta_label(beta), TASK_LABEL, METHOD)
        vals = []
        for p in sorted(d.glob("seed_*.json")):
            rec = json.loads(p.read_text())
            m = rec["metrics"]
            if "nashconv" not in m:
                raise SystemExit(
                    f"{p} has no `nashconv`: it was run without --nashconv, so it is a Maze2D-2 "
                    f"run and not a point of E5. Re-run that seed with the flag rather than "
                    f"dropping it, or the panel is drawn from a different set of seeds per beta.")
            # The beta the record was actually trained at, not the one the directory claims. A
            # mistyped override would otherwise file a default-beta run under `beta_4` and the
            # panel would read it as a measurement at 4.
            got = rec["config"].get("planner", {}).get("beta", {})
            if beta != ANNEALED:
                for end, want in (("start", float(beta)), ("end", float(beta))):
                    if float(got.get(end, -1)) != want:
                        raise SystemExit(
                            f"{p} is filed under {beta_label(beta)} but its config says "
                            f"beta.{end}={got.get(end)!r}. The override did not reach the planner; "
                            f"a panel drawn from this would put a different beta on the axis.")
            vals.append(float(m["nashconv"]))
        if not vals:
            continue
        if beta == ANNEALED:
            annealed = vals
        else:
            by_beta[str(int(beta))] = vals
    if not by_beta:
        raise SystemExit(f"no records under {Path(results_root, experiment)}; run the plan first "
                         f"(`--print-plan` writes the commands)")
    spec = {
        "horizon": HORIZON,
        "action_sizes": [N_ACTIONS] * N_AGENTS,
        "nashconv_by_beta": by_beta,
        # Why the figure marks this panel. See the module docstring: a restricted max over sampled
        # candidates is a lower bound, and the coordination panel beside it is exact.
        "estimator": {"kind": "sampled", "n_opponents": N_OPPONENTS,
                      "n_candidates": N_CANDIDATES,
                      "note": "restricted max over sampled candidates: a lower bound"},
    }
    if annealed:
        spec["nashconv_annealed"] = annealed
    return {"tasks": {PANEL: spec}}


def merge(*data: dict) -> dict:
    """Combine panels from several aggregates into one figure input.

    E5 is one figure with one panel per task, and the three panels are produced by different
    scripts because they are different measurements. A panel that appears twice is refused rather
    than silently overwritten: two aggregates claiming the same task is a sign that one of them
    read the wrong directory.
    """
    tasks: dict[str, dict] = {}
    synthetic = False
    for d in data:
        for name, spec in (d.get("tasks") or {}).items():
            if name in tasks:
                raise SystemExit(f"two aggregates both supply the panel {name!r}")
            tasks[name] = spec
        synthetic = synthetic or bool(d.get("synthetic"))
    out: dict = {"tasks": tasks}
    if synthetic:
        out["synthetic"] = True
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--data-root", default=None,
                    help="passed to each run; default lets scripts/run.py resolve it")
    ap.add_argument("--experiment", default="e5/maze2d")
    ap.add_argument("--seeds", type=int, default=10, help="seeds 0..n-1 (the protocol's ten)")
    ap.add_argument("--aggregate", metavar="OUT.json",
                    help="write the figure data from the records already on disk and stop")
    ap.add_argument("--merge-with", metavar="IN.json", action="append", default=[],
                    help="another aggregate (e.g. the coordination panel's) to merge in")
    ap.add_argument("--print-plan", action="store_true",
                    help="print the scripts/run.py commands this sweep is, and stop")
    ap.add_argument("--run", action="store_true",
                    help="execute the plan here, in series. For a smoke; the real sweep is a "
                         "cluster submission and this script does not submit.")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    seeds = range(2 if args.smoke else args.seeds)
    if args.aggregate:
        data = aggregate(Path(args.results_root), args.experiment)
        if args.merge_with:
            data = merge(data, *(json.loads(Path(p).read_text()) for p in args.merge_with))
        Path(args.aggregate).parent.mkdir(parents=True, exist_ok=True)
        Path(args.aggregate).write_text(json.dumps(data, indent=2, sort_keys=True))
        print(f"[e5-maze] wrote {args.aggregate}: panels {sorted(data['tasks'])}")
        for name, spec in sorted(data["tasks"].items()):
            got = sorted(spec["nashconv_by_beta"], key=float)
            print(f"[e5-maze]   {name}: betas {got}, "
                  f"{len(next(iter(spec['nashconv_by_beta'].values())))} seeds each, "
                  f"estimator {spec.get('estimator', {}).get('kind', 'exact')}")
        return 0

    cmds = plan(args.experiment, seeds, smoke=args.smoke, data_root=args.data_root,
                results_root=args.results_root)
    if args.print_plan or not args.run:
        for c in cmds:
            print(" ".join(c))
        print(f"[e5-maze] {len(cmds)} runs = {len(BETAS) + 1} betas x {len(seeds)} seeds. "
              f"Pass --run to execute them here (a smoke), or submit them.", file=sys.stderr)
        return 0
    for i, c in enumerate(cmds, 1):
        print(f"[e5-maze] {i}/{len(cmds)}: {' '.join(c)}", flush=True)
        out = subprocess.run(c, cwd=ROOT, check=False)
        if out.returncode != 0:
            print(f"[e5-maze] run {i} failed with {out.returncode}; stopping so the panel is not "
                  f"aggregated from a partial sweep", file=sys.stderr)
            return out.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

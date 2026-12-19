"""E6's scaling in N: planning cost and success against the number of agents (M3.3).

`docs/EXPERIMENTS.md` E6: Maze2D-N with `N in {1,2,3,4,6,8}`; LF-GFN, LF-GFN-(x) and LF-CEM at
population `128N` and at a fixed 128; per seed a least-squares fit `C(N) = c0 + c1 N`, with a
bootstrap CI of `c1`. P5 predicts LF-GFN's slope CI and LF-CEM's do not overlap, LF-GFN's the lower.

Built on the same plan as `scripts/run_e5_maze.py`, for the same reason: **this script runs nothing
of its own**. Each point is an ordinary `scripts/run.py --task maze2d` run with `task.n_agents` and,
for the two CEM arms, `method.population` overridden. The figure is `scripts/fig_e6.py`, which takes
the JSON `--aggregate` writes here.

Three things this has to get right that the beta sweep did not.

**Four arms, two of which are the same method.** LF-CEM at `128N` and at a fixed 128 are both
`lf_cem`, and `save_result` uses `experiment` verbatim, so the population has to be in the
experiment path or the second arm overwrites the first -- silently, since both are valid runs of a
real method. `arm_label` spells it once.

**`128N` is the only arm whose budget moves with N**, and that is the whole point of the comparison:
`prop:cost` is about a planner whose cost grows with the agent count against one that does not. A
fixed-128 CEM at N = 8 is a *different* claim, which is why `app:design` asks for both. The
aggregator checks each record's own `method.population` against `128 * N` and refuses a mismatch,
because an override that silently did not apply would turn the `128N` arm into a second copy of the
fixed arm -- and the two curves would then differ only by noise.

**Both success rates, not one.** `scripts/fig_e6.py` draws the per-agent rate and the joint one
on its right panel and requires both. D-41/DEV-007 is why: the pre-registered SR is a joint event
over agents, so it is `per_agent^N` and reads 0.000 by N = 4 while each agent is still succeeding
most of the time. A curve of the joint rate alone would show every method collapsing to the floor
and nothing about how they differ -- which is exactly the shape E6 exists to make readable.

**The cost is the planning call, not the run.** `C(N)` in `prop:cost` is the cost of planning, and a
run's wall time is dominated by phase 1, which the methods share. `plan_seconds_median` is what
`scripts/run.py` records from `time_planning_calls`, measured after the evaluation and over the
protocol's own number of timed calls.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

N_VALUES = (1, 2, 3, 4, 6, 8)      # `app:design`, and latentflow.envs.maze2d.N_AGENTS
BASE_POPULATION = 128              # configs/methods/lf_cem.yaml

# (figure label, run.py --method, extra overrides as a function of N). The labels are
# `scripts/fig_e6.py`'s own, spelled here once; `tests/test_e6_scaling.py` pins them against the
# figure's self-test so the two cannot drift.
ARMS: tuple[tuple[str, str, str], ...] = (
    ("LF-GFN", "lf_gfn", "lf_gfn"),
    ("LF-GFN-$\\otimes$", "lf_gfn_product", "lf_gfn_product"),
    ("LF-CEM (pop $128N$)", "lf_cem", "lf_cem_pop128n"),
    ("LF-CEM (pop 128)", "lf_cem", "lf_cem_pop128"),
)
# P5's pair. The other two arms are drawn and not tested, as the figure's docstring says.
SLOPE_PAIR = ("LF-GFN", "LF-CEM (pop $128N$)")


def population(arm: str, n_agents: int) -> int | None:
    """The CEM population this arm runs at, or None for an arm that is not CEM.

    `128N` is the arm `prop:cost` is about: a planner whose budget grows with the agent count. The
    fixed arm is the control, and `app:design` asks for both so that a cost difference cannot be
    read as "CEM is slow" when it is "CEM was given more work".
    """
    if arm == "lf_cem_pop128n":
        return BASE_POPULATION * int(n_agents)
    if arm == "lf_cem_pop128":
        return BASE_POPULATION
    return None


def overrides(arm: str, n_agents: int) -> list[str]:
    out = [f"task.n_agents={int(n_agents)}"]
    pop = population(arm, n_agents)
    if pop is not None:
        out.append(f"method.population={pop}")
    return out


def command(arm: str, method: str, n_agents: int, seed: int, experiment: str, *,
            smoke: bool = False, data_root: str | None = None,
            results_root: str | None = None) -> list[str]:
    """One point of the sweep, as a `scripts/run.py` command line.

    `data_root` and `results_root` are passed through rather than left to the environment. On a
    cluster both are explicit paths, and a smoke has to be able to write somewhere that is not
    `results/` -- a smoke record under a real experiment path is one `scripts/aggregate.py` would
    pick up, and `prompts/BUILD.md` says smoke runs go under `results/_smoke/` and are never
    aggregated.
    """
    cmd = [sys.executable, "scripts/run.py",
           "--experiment", f"{experiment}/{arm}",
           "--task", "maze2d", "--method", method, "--seed", str(seed)]
    if smoke:
        cmd.append("--smoke")
    if data_root:
        cmd += ["--data-root", str(data_root)]
    if results_root:
        cmd += ["--results-root", str(results_root)]
    return [*cmd, *overrides(arm, n_agents)]


def plan(experiment: str, seeds, n_values=N_VALUES, *, smoke: bool = False,
         data_root: str | None = None, results_root: str | None = None) -> list[list[str]]:
    return [command(arm, method, n, s, experiment, smoke=smoke, data_root=data_root,
                    results_root=results_root)
            for _label, method, arm in ARMS for n in n_values for s in seeds]


def aggregate(results_root: Path, experiment: str, n_values=N_VALUES) -> dict:
    """The JSON `scripts/fig_e6.py --data` reads, built only from records that exist.

    An N with no records is left out of that arm rather than filled: `cost_slope_ci` fits within a
    seed, and a point invented at one N would put a fitted line through a number nobody measured.
    """
    methods: dict[str, dict] = {}
    for label, method, arm in ARMS:
        cost_by_n: dict[str, list[float]] = {}
        sr_by_n: dict[str, list[float]] = {}
        sr_agent_by_n: dict[str, list[float]] = {}
        for n in n_values:
            d = Path(results_root, experiment, arm, f"Maze2D-{int(n)}", method)
            costs, srs, agent_srs = [], [], []
            for p in sorted(d.glob("seed_*.json")):
                rec = json.loads(p.read_text())
                m = rec["metrics"]
                for key in ("plan_seconds_median", "success_rate", "success_rate_agent"):
                    if key not in m:
                        raise SystemExit(f"{p} has no `{key}`; it is not a point of E6")
                # The record's own agent count, not the directory's. `task_label` builds the
                # directory FROM the config, so these cannot disagree -- but the override is what
                # this arm varies, and a check that can never fire is cheaper than a wrong curve.
                got_n = int(rec["config"]["task"]["n_agents"])
                if got_n != int(n):
                    raise SystemExit(
                        f"{p} is filed under Maze2D-{n} and its config says n_agents={got_n}")
                want_pop = population(arm, n)
                if want_pop is not None:
                    got_pop = int(rec["config"].get("method", {}).get("population", -1))
                    if got_pop != want_pop:
                        raise SystemExit(
                            f"{p} is the {arm} arm at N={n}, which runs at population "
                            f"{want_pop}, and its config says {got_pop}. The override did not "
                            f"reach the planner: the two CEM arms would then differ only by "
                            f"noise and P5's comparison would be between a method and itself.")
                costs.append(float(m["plan_seconds_median"]))
                srs.append(float(m["success_rate"]))
                agent_srs.append(float(m["success_rate_agent"]))
            if costs:
                cost_by_n[str(int(n))] = costs
                sr_by_n[str(int(n))] = srs
                sr_agent_by_n[str(int(n))] = agent_srs
        if cost_by_n:
            methods[label] = {"cost_by_n": cost_by_n, "sr_by_n": sr_by_n,
                              "sr_agent_by_n": sr_agent_by_n}
    if not methods:
        raise SystemExit(f"no records under {Path(results_root, experiment)}; run the plan first "
                         f"(`--print-plan` writes the commands)")
    out: dict = {"methods": methods, "slope_pair": list(SLOPE_PAIR)}
    missing = [m for m in SLOPE_PAIR if m not in methods]
    if missing:
        # Named rather than dropped: P5 is the prediction this experiment exists for, and a
        # figure drawn without one of its two arms is a partial experiment that must say so.
        out["slope_pair_incomplete"] = missing
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--data-root", default=None,
                    help="passed to each run; default lets scripts/run.py resolve it")
    ap.add_argument("--experiment", default="e6")
    ap.add_argument("--seeds", type=int, default=10, help="seeds 0..n-1 (the protocol's ten)")
    ap.add_argument("--n", type=int, nargs="*", default=list(N_VALUES),
                    help="the agent counts to run or aggregate (default: app:design's six)")
    ap.add_argument("--aggregate", metavar="OUT.json",
                    help="write the figure data from the records already on disk and stop")
    ap.add_argument("--print-plan", action="store_true")
    ap.add_argument("--run", action="store_true",
                    help="execute the plan here, in series. For a smoke; the real sweep is a "
                         "cluster submission and this script does not submit.")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    bad = [n for n in args.n if n not in N_VALUES]
    if bad:
        raise SystemExit(f"N {bad} is not one of app:design's {list(N_VALUES)}; E6's curve is read "
                         f"against those six points and adding a seventh is E-5.")
    seeds = range(2 if args.smoke else args.seeds)
    if args.aggregate:
        data = aggregate(Path(args.results_root), args.experiment, tuple(args.n))
        Path(args.aggregate).parent.mkdir(parents=True, exist_ok=True)
        Path(args.aggregate).write_text(json.dumps(data, indent=2, sort_keys=True))
        print(f"[e6] wrote {args.aggregate}: {len(data['methods'])} arms")
        for label, spec in data["methods"].items():
            print(f"[e6]   {label}: N {sorted(spec['cost_by_n'], key=float)}, "
                  f"{len(next(iter(spec['cost_by_n'].values())))} seeds each")
        if data.get("slope_pair_incomplete"):
            print(f"[e6] P5's pair is incomplete: {data['slope_pair_incomplete']}", file=sys.stderr)
        return 0

    cmds = plan(args.experiment, seeds, tuple(args.n), smoke=args.smoke,
                data_root=args.data_root, results_root=args.results_root)
    if args.print_plan or not args.run:
        for c in cmds:
            print(" ".join(c))
        print(f"[e6] {len(cmds)} runs = {len(ARMS)} arms x {len(args.n)} agent counts x "
              f"{len(seeds)} seeds. Pass --run to execute them here (a smoke), or submit them.",
              file=sys.stderr)
        return 0
    for i, c in enumerate(cmds, 1):
        print(f"[e6] {i}/{len(cmds)}: {' '.join(c)}", flush=True)
        out = subprocess.run(c, cwd=ROOT, check=False)
        if out.returncode != 0:
            print(f"[e6] run {i} failed with {out.returncode}; stopping so the curve is not "
                  f"fitted through a partial sweep", file=sys.stderr)
            return out.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

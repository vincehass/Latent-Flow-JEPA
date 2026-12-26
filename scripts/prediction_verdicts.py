#!/usr/bin/env python
"""P1--P7: the pre-registered predictions, evaluated against VERIFY-passed results (item M4.4b).

    python scripts/prediction_verdicts.py              # the verdict table
    python scripts/prediction_verdicts.py --json out.json

`tab:predictions` in the appendix **states** the seven predictions and their decision rules; it is
hand-written and pre-registered and this script does not generate it. What this generates is the
other half -- *whether each rule is met* -- which `app:common` asks for ("each pre-registered
prediction is evaluated by its decision rule") and which instruction 017 §5 wants one row of in
`docs/PAPER_APPROVALS.md`.

**The rules are not reimplemented here and neither are the statistics.** Each verdict comes from
`latentflow/stats/predictions.py`, which is the only place a decision rule is written, and every
number it is given comes through `scripts/make_tables.py`'s own gates -- the same four a table cell
must clear:

1. `results/<experiment>/summary.json` holds that (task, method, metric);
2. the cell has all ten seeds 0--9;
3. its per-seed values come from **one** commit;
4. a passing VERIFY report for that item names that commit.

A prediction whose inputs do not all clear those gates is **`\\TBD`, not unsupported**. That
distinction is the point of the whole script: an unsupported prediction is a finding about the
method and a missing one is a finding about the schedule, and reporting the second as the first
would be the single most misleading thing this repository could print.

**What this script cannot do, and says so.** P4 and P5 do not read a (task, method, metric) cell:
P4 needs NashConv per beta against a computed bound, and P5 needs each method's fitted slope with
its CI. Those come from E5's and E6's own figures rather than from `summary.json`, so they are
declared `unwired` with the item that owns them -- the same convention `make_tables.py` uses for a
column no runner fills -- rather than silently reported as `\\TBD`, which would read as "the
experiment has not run".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_tables import cell_value, load_summary, passing_commits, recompute, verify_ledger

from latentflow.stats.predictions import RULES, verdict_table
from latentflow.utils.seed import EVAL_SEEDS

# Which cells each rule's arguments come from. A tuple is (experiment, item, task, method, metric),
# and the key is the rule's own parameter name, so a signature change shows up here as a missing
# argument rather than as a wrong number.
#
# `None` means the inputs are not cells. See the module docstring: P4 and P5 are figure-level
# statistics, and pretending otherwise would be worse than declaring it.
# Why a prediction's inputs are not cells, said once per prediction rather than generically: "E1 is
# a figure-level statistic" would be wrong about E1, whose probe AUROCs are simply not written by
# any runner yet. The owning item is named so the line reads like `METRIC_SOURCES`' pending entries.
UNWIRED = {
    "P3": "M4.3 (E1's probe AUROCs are written by scripts/run.py under --singles-root as "
          "probe_hub_{z_int,z_s}_auroc and probe_parents_{z_int,z_s}_auroc, but P3's rule names "
          "\"probe-AUROC\" in the singular and E1 has two AUROC targets; which one the rule reads "
          "is open in D-79 and is VERIFY's to settle, so no verdict is served from either)",
    "P4": "M3.2 (E5's NashConv per beta against the computed bound -- scripts/fig_e5.py's "
          "statistic, keyed by beta rather than by (task, method, metric))",
    "P5": "M3.3 (E6's fitted slope c1 of cost against N with its CI -- scripts/fig_e6.py's "
          "statistic, one (point, lo, hi) per method)",
}

INPUTS: dict[str, dict | None] = {
    "P1": {
        "sr_lf_gfn": ("main1", "M2.2", "GRN-500", "lf_gfn", "success_rate"),
        "sr_lf_cem": ("main1", "M2.2", "GRN-500", "lf_cem", "success_rate"),
    },
    "P2": {
        "cipe_no_partition": ("main2", "M2.3", "GRN-500", "lf_no_partition", "cipe"),
        "cipe_lf": ("main2", "M2.3", "GRN-500", "lf_gfn", "cipe"),
    },
    "P3": None,          # see UNWIRED
    "P4": None,          # see UNWIRED
    "P5": None,          # see UNWIRED
    "P6": {
        "sr_with_variance_head": ("e7", "M4.1", "PixelPushT", "lf_gfn_var", "success_rate"),
        "sr_plain": ("e7", "M4.1", "PixelPushT", "lf_gfn", "success_rate"),
    },
    "P7": {
        "sr_best_elite": ("e9", "M3.2", "PushT-2", "lf_cem_best_elite", "success_rate"),
        "sr_mean": ("e9", "M3.2", "PushT-2", "lf_cem_mean", "success_rate"),
    },
}

# P1 also needs two per-step times, which are scalars rather than per-seed sequences: the rule takes
# `step_time_lf_gfn` and `step_time_lf_cem` as floats. They come from the same cells' IQM.
P1_TIMES = {
    "step_time_lf_gfn": ("main1", "M2.2", "GRN-500", "lf_gfn", "plan_seconds_median"),
    "step_time_lf_cem": ("main1", "M2.2", "GRN-500", "lf_cem", "plan_seconds_median"),
}


def per_seed_values(root: Path, ledger: dict, spec: tuple, *, allow_unverified: bool = False):
    """`(values, why_not)`: the cell's ten per-seed values, or None and the reason.

    The reason is returned rather than printed so the caller can report every prediction's blockers
    together; a script that printed as it went would bury the one line that matters.
    """
    experiment, item, task, method, metric = spec
    label = f"{experiment}/{task}/{method}/{metric}"
    summary = load_summary(root, experiment)
    if summary is None:
        return None, f"{label}: no results/{experiment}/summary.json"
    cell = cell_value(summary, task, method, metric)
    if cell is None:
        return None, f"{label}: the summary holds no such (task, method, metric)"
    seeds = cell.get("_seeds")
    if seeds != list(EVAL_SEEDS):
        return None, f"{label}: seeds {seeds} are not 0..9"
    shas = [s.lower() for s in (cell.get("_git_sha") or [])]
    if len(set(shas)) != 1:
        return None, f"{label}: {len(set(shas))} commits in one cell"
    if not allow_unverified:
        commits = passing_commits(ledger, item)
        if not commits:
            return None, f"{label}: no passing VERIFY report for {item}"
        if not any(shas[0].startswith(c) for c in commits):
            return None, (f"{label}: produced at {shas[0][:7]}, which no passing VERIFY report "
                          f"for {item} names")
    # Recomputed, so the values provably go through `latentflow.stats.aggregate` -- the same
    # guarantee `make_tables.py` gives a printed cell, and for the same reason.
    recompute(cell, label)
    return [float(v) for v in cell["per_seed"]], None


def evaluate(root: Path, ledger: dict, *, allow_unverified: bool = False):
    """`(evaluated, blockers, unwired)` for `verdict_table`."""
    evaluated: dict[str, dict | None] = {}
    blockers: dict[str, list[str]] = {}
    unwired: dict[str, str] = {}

    for pid, (_experiment, rule) in RULES.items():
        spec = INPUTS[pid]
        if spec is None:
            unwired[pid] = UNWIRED[pid]
            evaluated[pid] = None
            continue
        kwargs, why = {}, []
        for name, cell in spec.items():
            values, reason = per_seed_values(root, ledger, cell,
                                             allow_unverified=allow_unverified)
            if values is None:
                why.append(reason)
            else:
                kwargs[name] = values
        if pid == "P1":
            for name, cell in P1_TIMES.items():
                values, reason = per_seed_values(root, ledger, cell,
                                                 allow_unverified=allow_unverified)
                if values is None:
                    why.append(reason)
                else:
                    # The rule wants one number per method, and the table's own statistic for a
                    # per-seed quantity is the IQM, so the ratio is of the same numbers the table
                    # prints rather than of a mean computed here.
                    from latentflow.stats.aggregate import iqm
                    kwargs[name] = float(iqm(values))
        if why:
            blockers[pid] = why
            evaluated[pid] = None
            continue
        evaluated[pid] = rule(**kwargs)
    return evaluated, blockers, unwired


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results")
    ap.add_argument("--verify-dir", default="reports/verify")
    ap.add_argument("--json", default=None, help="also write the verdicts here")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="evaluate from results that no VERIFY report has passed; for a dry run "
                         "only, and the output says so")
    args = ap.parse_args()

    root = Path(args.root)
    ledger = verify_ledger(Path(args.verify_dir))
    evaluated, blockers, unwired = evaluate(root, ledger,
                                            allow_unverified=args.allow_unverified)
    table = verdict_table(evaluated)

    if args.allow_unverified:
        print("[verdicts] --allow-unverified: these are NOT VERIFY-passed verdicts")
    width = max(len(RULES[p][0]) for p in RULES)
    for pid in RULES:
        entry = table[pid]
        if pid in unwired:
            state = f"unwired -- {unwired[pid]}"
        elif entry["supported"] is None:
            state = r"\TBD"
        else:
            state = "SUPPORTED" if entry["supported"] else "NOT SUPPORTED"
        print(f"  {pid}  {entry['experiment']:<{width}}  {state}")
        for line in blockers.get(pid, []):
            print(f"        - {line}")

    s = table["_summary"]
    print(f"[verdicts] {s['n_evaluated']}/{s['n_predictions']} evaluated, "
          f"{s['n_supported']} supported, {len(unwired)} unwired")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"verdicts": table, "blockers": blockers, "unwired": unwired,
             "allow_unverified": bool(args.allow_unverified)}, indent=2, sort_keys=True))
        print(f"[verdicts] wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

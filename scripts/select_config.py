#!/usr/bin/env python
"""Select a tuned configuration from a finished tuning array, and print its overrides.

    python scripts/select_config.py --experiment main1_tune --task grn500 --method lf_gfn

`app:common`: the 20 configurations are "selected on the validation split"; D-18 names the
quantity, the **relative** end-point loss, because the absolute one lives in a latent space the
objective is free to rescale. The winner's overrides are printed on the last line in the form
`slurm/fir_seeds_array.sbatch` takes as OVR, so the final 10-seed run uses exactly what was
selected and nobody retypes a number.

It refuses to choose when the array is incomplete, or when any record lacks the metric (D-33). A
tuning array that half-ran has not tuned anything, and picking the best of what happens to be
there would silently reward whichever configurations finished.

A configuration whose metric is **not finite** has diverged. Those are ranked last rather than
refused (instruction 010 1), so a cell with one survivor still selects -- and the count is
printed as a warning, because a selection over one configuration is not a selection over 20.
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from latentflow.utils.config import load_config
from latentflow.utils.results import task_label
from latentflow.utils.tuning import (
    SELECTION_METRIC,
    config_overrides,
    load_tuning_records,
    non_finite_records,
    sample_configs,
    sampler_seed,
    select_best,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--metric", default=SELECTION_METRIC)
    ap.add_argument("--task-dir", default=None,
                    help="the results directory, if it is not the task's own label -- a smoke "
                         "run on 40 genes files under GRN-40")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="select from fewer records than the protocol asks for. For a pilot only: "
                         "it is not the protocol's selection, and the reason goes in the report")
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{args.task}.yaml",
                      ROOT / f"configs/methods/{args.method}.yaml")
    root = Path(args.results_root or cfg.get("results_root", "results"))
    expected = len(sample_configs(cfg.get("search_space", {}) or {},
                                  int(cfg["protocol"]["tuning_configs"]),
                                  sampler_seed(args.method, args.task)))

    # The results directory is the task's size (`GRN-500`), not its config name (`grn500`):
    # `latentflow/utils/results.task_label` is what `scripts/run.py` files under.
    cell = args.task_dir or task_label(cfg)
    records = load_tuning_records(root, args.experiment, cell, args.method)
    if not records:
        raise SystemExit(f"no tuning records under {root}/{args.experiment}/{cell}/"
                         f"{args.method}")
    if len(records) != expected and not args.allow_incomplete:
        raise SystemExit(
            f"{len(records)} of {expected} tuning records are present. Selecting from a partial "
            f"array is not the protocol's selection: it rewards whichever configurations "
            f"finished. Wait for the array, or pass --allow-incomplete and say so in the report.")

    rows = []
    for r in records:
        tune = (r.get("extra") or {}).get("tune", {})
        rows.append((tune.get("config_index"), r.get("seed"),
                     (r.get("metrics") or {}).get(args.metric), r.get("git_dirty"),
                     tune.get("chosen", {})))
    rows.sort(key=lambda t: (t[2] is None, not math.isfinite(t[2] or math.nan), t[2]))
    print(f"{args.method} on {args.task}: {len(records)} record(s), ranked by {args.metric}")
    for idx, seed, value, dirty, _ in rows:
        flag = "  DIRTY TREE" if dirty else ""
        shown = "missing" if value is None else f"{value:.6f}"
        if value is not None and not math.isfinite(value):
            flag += "  DIVERGED (ranked last)"
        print(f"  config {idx!s:>3}  seed {seed!s:>4}  {args.metric} = {shown}{flag}")

    # VERIFY report 017 / instruction 010 1: `select_best` ranks a non-finite metric last rather
    # than refusing, so a cell where most configurations diverged still selects. Say so out loud:
    # 19 diverged runs and one survivor is a selection over one configuration, not over 20.
    diverged = non_finite_records(records, args.metric)
    if diverged:
        print(f"\n  WARNING: {len(diverged)} of {len(records)} configurations have a non-finite "
              f"{args.metric} (seeds {[r.get('seed') for r in diverged]}). They are ranked last, "
              f"so the selection is effectively over the "
              f"{len(records) - len(diverged)} that converged. Say this in the report.")

    best = select_best(records, args.metric)
    chosen = ((best.get("extra") or {}).get("tune") or {}).get("chosen", {})
    print(f"\nselected: config "
          f"{((best.get('extra') or {}).get('tune') or {}).get('config_index')} "
          f"(seed {best['seed']}), {args.metric} = {best['metrics'][args.metric]:.6f}")
    out = {"experiment": args.experiment, "task": args.task, "method": args.method,
           "metric": args.metric, "selected_config_index":
               ((best.get("extra") or {}).get("tune") or {}).get("config_index"),
           "selected_value": best["metrics"][args.metric],
           "n_records": len(records), "expected_records": expected,
           "config_hash_of_winner": best.get("config_hash"), "chosen": chosen,
           "overrides": config_overrides(chosen)}
    path = root / args.experiment / cell / args.method / "selected.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"written: {path}")
    print("\nOVR=" + " ".join(config_overrides(chosen)))


if __name__ == "__main__":
    main()

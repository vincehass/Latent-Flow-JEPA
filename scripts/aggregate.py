#!/usr/bin/env python
"""results/<experiment>/**/seed_*.json -> results/<experiment>/summary.json (IQM + seed-bootstrap CI).

    python scripts/aggregate.py main1 [--metrics sr opt_gap cjas time_per_step]

Fails loudly if a cell lacks any of seeds 0-9 or mixes config hashes (unless --allow-partial for smoke runs).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from latentflow.stats.aggregate import summarize_cell
from latentflow.utils.results import load_results
from latentflow.utils.seed import EVAL_SEEDS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--root", default="results")
    ap.add_argument("--metrics", nargs="*")
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    cells: dict = defaultdict(list)
    for rec in load_results(args.root, args.experiment):
        cells[(rec["task"], rec["method"])].append(rec)

    summary = {}
    for (task, method), recs in sorted(cells.items()):
        seeds = sorted(r["seed"] for r in recs)
        hashes = {r["config_hash"] for r in recs}
        if not args.allow_partial:
            if seeds != list(EVAL_SEEDS):
                raise SystemExit(f"{task}/{method}: seeds {seeds} != 0..9")
            if len(hashes) != 1:
                raise SystemExit(f"{task}/{method}: mixed config hashes {hashes}")
        recs.sort(key=lambda r: r["seed"])
        metrics = args.metrics or sorted(recs[0]["metrics"])
        summary.setdefault(task, {})[method] = {
            m: {**summarize_cell([r["metrics"][m] for r in recs]), "per_seed": [r["metrics"][m] for r in recs]}
            for m in metrics
        } | {"_seeds": seeds, "_config_hash": sorted(hashes), "_git_sha": sorted({r["git_sha"] for r in recs})}

    out = Path(args.root, args.experiment, "summary.json")
    out.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

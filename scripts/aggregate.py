#!/usr/bin/env python
"""results/<experiment>/**/seed_*.json -> results/<experiment>/summary.json (IQM + seed-bootstrap CI).

    python scripts/aggregate.py main1 [--metrics sr opt_gap cjas time_per_step]

Fails loudly if a cell lacks any of seeds 0-9 (unless --allow-partial, for smoke runs), and
always -- `--allow-partial` or not -- if a cell pools several config hashes or repeats a seed.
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
    ap.add_argument("--allow-partial", action="store_true",
                    help="accept a cell that lacks some of seeds 0-9, for smoke runs. It does NOT "
                         "accept a cell pooling several config hashes or a repeated seed, which are "
                         "wrong whether or not the seed set is complete")
    args = ap.parse_args()

    cells: dict = defaultdict(list)
    for rec in load_results(args.root, args.experiment):
        cells[(rec["task"], rec["method"])].append(rec)

    summary = {}
    for (task, method), recs in sorted(cells.items()):
        seeds = sorted(r["seed"] for r in recs)
        hashes = {r["config_hash"] for r in recs}
        # **Mixing configurations in one cell is never a partiality question, so `--allow-partial`
        # does not relax it.** The two guards were behind one flag whose documented purpose is
        # "for smoke runs", i.e. incomplete SEEDS; E9 is what showed the difference. Its seven arms
        # are three CEM populations x two selection rules plus LF-GFN, and six of them declare
        # `method: lf_cem`, so the key `(task, method)` pools **sixty records from six
        # configurations into one cell**. The arm is in the path and `load_results` keeps only the
        # JSON, so nothing downstream can tell them apart. Under `--allow-partial` that cell was
        # written out with `n_seeds: 60`, an IQM and a bootstrap CI over six objectives,
        # `_config_hash` listing six entries beside one set of numbers, and `_seeds` holding each
        # of 0-9 SIX TIMES.
        # So the two guards below do not catch one fault from two sides. The hash guard catches
        # pooling the summary would never have shown; the duplicate-seed guard catches pooling it
        # DID show and nobody read. One of the two is a reading failure and the other is not, which
        # is also why they are reported separately: "sixty records, six configurations" and
        # "seed 3 appears six times" send a reader to different places. (VERIFY report 110.)
        # The pooled cell's `_git_sha` held ONE entry, so the provenance gate passed cleanly on six
        # objectives -- nothing already in the pipeline was going to catch this.
        if len(hashes) != 1:
            raise SystemExit(
                f"{task}/{method}: {len(recs)} records spanning {len(hashes)} config hashes "
                f"{sorted(hashes)} -- one cell cannot pool several configurations. If these are "
                f"arms of one experiment, they need distinct `method` values or separate "
                f"experiments; --allow-partial does not relax this.")
        duplicated = sorted({s for s in seeds if seeds.count(s) > 1})
        if duplicated:
            raise SystemExit(
                f"{task}/{method}: seeds {duplicated} appear more than once among {len(recs)} "
                f"records -- a cell holds one record per seed.")
        if not args.allow_partial and seeds != list(EVAL_SEEDS):
            raise SystemExit(f"{task}/{method}: seeds {seeds} != 0..9")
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

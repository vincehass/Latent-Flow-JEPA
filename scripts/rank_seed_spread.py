"""How much `val_effective_rank` moves between seeds of one arm at one commit.

**Why this exists.** BUILD reported effective rank differing 3.4x between two records at the same
configuration and read it as rank being unstable *across commits*. It is not: `effective_rank`
(`latentflow/eval/metrics.py`) is byte-identical in every commit in this repository's history, and
the rank a record carries moves by 1-2 % between a 1,000-example and a 5,000-example validation
population, not by a factor of three. What does move is the quantity itself, between seeds of the
same arm trained from the same objective at the same commit.

**What it prints.** For every (arm, git sha, step count) group holding at least three records, the
range of `val_effective_rank` across its seeds and the range of `val_decoder_r2` beside it. The
second column is the control: if both moved together the spread would be ordinary run-to-run
variation in how well a model trained, and the comparison that matters is that one moves by an
order of magnitude where the other moves by hundredths.

An arm is the record's path with the task, method and seed components removed, which is how these
probes were laid out -- one directory per objective. It is a weaker grouping than reading each
record's own overrides, and deliberately so: a path cannot pool two objectives the way keying on a
shared hyper-parameter value can (VERIFY report 088 on `vc_gamma`), because each probe wrote its own
directory.
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict


def groups(results_root: str) -> dict:
    out = defaultdict(list)
    for f in glob.glob(f"{results_root}/**/world_model/seed_*.json", recursive=True):
        with open(f) as fh:
            record = json.load(fh)
        metrics = record.get("metrics") or {}
        if "val_effective_rank" not in metrics:
            continue
        tune = (record.get("extra") or {}).get("tune") or {}
        arm = "/".join(f.split(f"{results_root}/")[1].split("/")[:-3])
        out[(arm, (record.get("git_sha") or "")[:7], tune.get("wm_steps"))].append(
            (tune.get("run_seed"), metrics["val_effective_rank"], metrics["val_decoder_r2"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--min-records", type=int, default=3)
    args = ap.parse_args()

    rows = []
    for key, value in sorted(groups(args.results_root).items()):
        if len(value) < args.min_records:
            continue
        ranks = [v[1] for v in value]
        r2s = [v[2] for v in value]
        rows.append((key, len(value), min(ranks), max(ranks), min(r2s), max(r2s)))

    print(f"{'arm':50} {'sha':>8} {'n':>2}  {'rank min':>9} {'rank max':>9} {'ratio':>7}  "
          f"{'decR2 min':>9} {'decR2 max':>9} {'span':>7}")
    for (arm, sha, _steps), n, lo, hi, r2lo, r2hi in rows:
        print(f"{arm[:50]:50} {sha:>8} {n:2d}  {lo:9.3f} {hi:9.3f} {hi / max(lo, 1e-9):6.2f}x  "
              f"{r2lo:9.4f} {r2hi:9.4f} {r2hi - r2lo:7.4f}")
    if rows:
        worst = max(rows, key=lambda r: r[3] / max(r[2], 1e-9))
        print(f"\nwidest rank spread within one arm at one commit: "
              f"{worst[3] / max(worst[2], 1e-9):.2f}x ({worst[0][0]}, {worst[1]} records), "
              f"with decoder R2 spanning {worst[5] - worst[4]:.4f} over the same runs")


if __name__ == "__main__":
    main()

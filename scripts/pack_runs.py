#!/usr/bin/env python
"""Several short GPU runs, one after another, inside one GPU allocation.

Instruction 016 3, last bullet: "pack small planner runs -- several cached configs/seeds
sequentially in one GPU job". A planner-sweep run loads its world model from the shared cache and
costs 0.238 GPU-h -- 14.3 minutes, measured on Fir's H100 on 2026-12-14 (phase 2: 2,000 steps at
0.1519 s; 100 episodes at 4.770 s; and, now that `scripts/prepare_graph.py` builds the graph on a
CPU, almost none of the old 75 s of setup). Twenty of those is twenty queue entries, twenty module
loads and twenty torch imports for 4.8 GPU-hours of actual work.

What makes packing safe is knowing when to stop. A packed job that starts a fourteen-minute run
with eight minutes left loses the run: phase 2 would be resumable, but the 100-episode evaluation
is not, so the work is simply gone. So this script asks how much time the allocation has left
before each item and stops cleanly when the answer is less than the item needs, printing what it
did not get to. Nothing is lost by stopping: every item is idempotent (`--skip-if-done`) and the
next job in the chain runs the ones that are left.

    python scripts/pack_runs.py --experiment main1 --task grn500 \
        --item lf_gfn:0 --item lf_cem:0 --reserve 900 -- task.n_genes=500

Time left comes from `$SLURM_JOB_END_TIME` (set by Slurm, epoch seconds), or `--deadline-epoch`,
or `--max-seconds` from now; outside a job with none of the three given, there is no deadline and
every item runs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def deadline_from(args, now: float) -> float | None:
    """When the allocation ends, in epoch seconds, or None if nothing says.

    `SLURM_JOB_END_TIME` is what Slurm itself puts in the environment, so the usual case needs no
    flag and cannot disagree with the scheduler. The flags exist for a test and for a node where
    the variable is absent.
    """
    if args.deadline_epoch:
        return float(args.deadline_epoch)
    env = os.environ.get("SLURM_JOB_END_TIME")
    if env and env.strip().isdigit():
        return float(env)
    if args.max_seconds:
        return now + float(args.max_seconds)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--task", default="grn500")
    ap.add_argument("--item", action="append", default=[], metavar="METHOD:SEED[:CONFIG_INDEX]",
                    help="a run to pack, e.g. lf_gfn:0 or lf_gfn:101:1 for tuning config 1")
    ap.add_argument("--reserve", type=float, default=900.0,
                    help="seconds an item is assumed to need; the job stops starting items when "
                         "less than this is left. Default 900 = the 14.3 measured minutes of a "
                         "cached planner run, rounded up")
    ap.add_argument("--deadline-epoch", type=float, default=None,
                    help="when the allocation ends; default $SLURM_JOB_END_TIME")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="a deadline this many seconds from now, if neither of the above")
    ap.add_argument("--checkpoint-root", default=None,
                    help="each item gets <root>/<experiment>/<task>/<method>/seed<seed> as its "
                         "--checkpoint-dir, so a packed item is itself resumable")
    ap.add_argument("--require-graph-cache", action="store_true",
                    help="pass --require-graph-cache to every item. On LUMI this is not optional: "
                         "instruction 017 section 2's parity check fails there, so a run that "
                         "misses the prepared graph builds a measurably different problem instance "
                         "instead of losing 75 seconds. A pack is exactly where it would go "
                         "unnoticed -- one of a dozen items quietly building its own graph while "
                         "the others hit.")
    ap.add_argument("--run-script", default=str(ROOT / "scripts/run.py"),
                    help="the script each item runs; a seam for the tests, which have no GPU")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and run nothing")
    ap.add_argument("overrides", nargs="*", default=[],
                    help="passed to every item, after a bare -- if they start with a dash")
    args = ap.parse_args()

    if not args.item:
        print("nothing to pack: pass at least one --item METHOD:SEED", file=sys.stderr)
        return 2
    items = []
    for raw in args.item:
        parts = raw.split(":")
        if len(parts) not in (2, 3) or not parts[1].lstrip("-").isdigit():
            print(f"--item must be METHOD:SEED[:CONFIG_INDEX], not {raw!r}", file=sys.stderr)
            return 2
        items.append((parts[0], int(parts[1]), parts[2] if len(parts) == 3 else None))

    t0 = time.time()
    deadline = deadline_from(args, t0)
    done, skipped, failed = [], [], []
    for method, seed, config_index in items:
        left = None if deadline is None else deadline - time.time()
        if left is not None and left < args.reserve:
            # Stop, do not start: an item that is killed part-way through its 100 episodes has
            # produced nothing, and the next job in the chain would have to redo all of it.
            skipped.append({"method": method, "seed": seed, "config_index": config_index,
                            "seconds_left": round(left, 1)})
            continue
        cmd = [sys.executable, args.run_script, "--experiment", args.experiment,
               "--task", args.task, "--method", method, "--seed", str(seed), "--skip-if-done"]
        if config_index is not None:
            cmd += [f"tune.config_index={config_index}"]
        if args.require_graph_cache:
            cmd += ["--require-graph-cache"]
        if args.checkpoint_root:
            cmd += ["--checkpoint-dir",
                    str(Path(args.checkpoint_root) / args.experiment / args.task / method
                        / f"seed{seed}")]
        cmd += list(args.overrides)
        print(f"[pack] {method} seed {seed}"
              + (f" config {config_index}" if config_index is not None else "")
              + (f", {left / 60:.1f} min left" if left is not None else "") + f": {' '.join(cmd)}",
              flush=True)
        if args.dry_run:
            done.append({"method": method, "seed": seed, "config_index": config_index,
                         "dry_run": True})
            continue
        started = time.time()
        out = subprocess.run(cmd, cwd=ROOT, check=False)
        record = {"method": method, "seed": seed, "config_index": config_index,
                  "returncode": out.returncode, "seconds": round(time.time() - started, 1)}
        (done if out.returncode == 0 else failed).append(record)
        if out.returncode != 0:
            # Keep going. One method failing is not a reason to waste the rest of an allocation
            # that is already paid for, and the failure is in the job's log either way.
            print(f"[pack] {method} seed {seed} exited {out.returncode}; continuing",
                  file=sys.stderr, flush=True)
    summary = {"done": done, "skipped": skipped, "failed": failed,
               "seconds": round(time.time() - t0, 1),
               "reserve_s": args.reserve,
               "deadline": None if deadline is None else round(deadline)}
    print(json.dumps(summary, indent=2))
    # Exit 0 even with items left over: a packed job that ran out of time did its job, and the
    # next link in the chain picks the rest up. A failed item is a failure, though.
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

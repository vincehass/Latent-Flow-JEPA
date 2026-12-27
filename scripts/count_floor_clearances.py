#!/usr/bin/env python
"""How many full-budget GRN-500 world-model records clear D-53, counted rather than carried forward.

    python scripts/count_floor_clearances.py

Read-only. It walks every branch, deduplicates by path, keeps the records that can be read against
DEV-021 at all -- GRN-500, `method=world_model`, latent diagnostics present, and **full budget**, so
a half-budget record is refused as F-17 requires -- and reports how many clear all four D-53 limbs.

**It exists because the figure was being carried forward by addition.** Report 081 expected 29, by
adding eight new records to report 080's "0 of 21 across all four levers"; the true count is 33,
because the earlier figure's scope was the four levers and this one is every full-budget record,
which also takes in the `ema` and `vc_gamma` arms. A running total maintained by addition drifts
whenever the thing being counted is scoped differently from the thing being added to it.

The limbs are read through `latent_floor_violations` and `rollout_bar_violations`, never through a
list of arm names written here: a count of what passes a rule must apply the rule. The budget limb is
applied as a filter rather than through `esc016_probe_violations`, because a half-budget record is
not a record that fails D-53 -- it is a record D-55 says nothing can be read from.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latentflow.utils.tuning import (
    latent_floor_violations,
    rollout_bar_violations,
)

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=False, capture_output=True,
                          text=True, cwd=ROOT).stdout


def main() -> int:
    branches = [b.strip() for b in _git("branch", "-a", "--format=%(refname:short)").splitlines()
                if b.strip() and "HEAD" not in b]
    seen: set[str] = set()
    full = clear = half = 0
    for branch in branches:
        for path in _git("ls-tree", "-r", "--name-only", branch, "results/").splitlines():
            if not path.endswith(".json") or "GRN-500" not in path or "/world_model/" not in path:
                continue
            if path in seen:
                continue
            seen.add(path)
            try:
                rec = json.loads(_git("show", f"{branch}:{path}"))
            except (json.JSONDecodeError, ValueError):
                continue
            metrics = rec.get("metrics") or {}
            if metrics.get("val_effective_rank") is None:
                continue
            tune = (rec.get("extra") or {}).get("tune")
            if tune is not None and tune.get("budget_fraction") != 1.0:
                half += 1
                continue
            full += 1
            if not (latent_floor_violations(rec) + rollout_bar_violations(rec)):
                clear += 1
                print(f"CLEARS ALL FOUR LIMBS: {path}")
    print(f"\nfull-budget GRN-500 world_model records with latent diagnostics: {full}")
    print(f"  clearing all four D-53 limbs: {clear}")
    print(f"half-budget records refused by D-55 and not counted above: {half}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

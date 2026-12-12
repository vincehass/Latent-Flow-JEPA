"""VERIFY report 017: `select_best` must never select a configuration whose metric is not finite.

Run: python tests/verify/check_select_best_nonfinite.py   (exit 0 = fixed, 1 = still wrong)

A diverged tuning run writes `val_end_point_relative = nan` (or inf). `min()` over tuples that
start with nan keeps whichever came first, because every comparison with nan is False, so a
diverged configuration 0 wins the selection. The fix is to treat non-finite values as worst (or to
refuse, naming the seeds), which this script accepts either way.
"""
import math
import sys

from latentflow.utils.tuning import select_best


def rec(value: float, j: int) -> dict:
    return {"seed": 100 + j, "metrics": {"val_end_point_relative": value, "n_val_examples": 300},
            "extra": {"tune": {"config_index": j}}}


cases = [
    [rec(math.nan, 0), rec(0.2, 1), rec(0.1, 2)],
    [rec(0.2, 0), rec(math.nan, 1), rec(0.1, 2)],
    [rec(math.inf, 0), rec(0.3, 1)],
]
bad = 0
for rows in cases:
    try:
        won = select_best(rows)
    except ValueError as e:                      # refusing is an acceptable fix
        print(f"refused: {e}")
        continue
    v = won["metrics"]["val_end_point_relative"]
    ok = math.isfinite(v)
    bad += not ok
    print(f"selected seed {won['seed']} with {v} -> {'ok' if ok else 'WRONG'}")
sys.exit(1 if bad else 0)

"""Trend statistics for E5, E6 and E8 (item M4.4a).

Three quantities the figures need and `latentflow/stats/aggregate.py` does not already provide. The
**bootstrap is not reimplemented here**: every interval below comes from
`aggregate.stratified_bootstrap_ci`, over seeds, exactly as every other interval in the paper does
(`prompts/BUILD.md` 3). What is new is the per-seed *fit* -- a least-squares slope -- which is not an
aggregation and has no implementation to duplicate.

The order matters and is the protocol's: **fit within a seed, then bootstrap across seeds.** Pooling
all seeds into one regression and bootstrapping its residuals would be a different estimator with a
narrower interval, and would stop the seeds being the unit of analysis they are everywhere else.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from latentflow.stats.aggregate import ALPHA, N_BOOT, stratified_bootstrap_ci

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Mapping, Sequence

__all__ = ["cost_slope_ci", "per_seed_slopes", "softnash_bound"]


def softnash_bound(horizon: int, action_sizes: Sequence[int], beta: float) -> float:
    r"""`prop:softnash`(c): `NashConv(q_hat) <= (T / beta) * sum_i log|A^i|`.

    Stated for a general task, where `CoordinationGame.nashconv_bound` states the same thing for its
    own uniform action space. The two are pinned together by a test
    (`test_the_bound_agrees_with_the_coordination_games_own`) rather than one calling the other:
    `latentflow/envs/coordination.py` is verified code and is left alone, so the duplication is
    checked on every run instead of being trusted.

    `beta` must be positive: the bound is vacuous as `beta -> 0` (an infinitely tempered target is
    unconstrained) and dividing by zero would print `inf` into a figure as though it were a level.
    """
    b = float(beta)
    if b <= 0:
        raise ValueError(f"beta must be positive, got {beta}: the bound T*sum_i log|A^i|/beta is "
                         f"not defined at beta = 0 and is vacuous as beta approaches it")
    sizes = np.asarray(list(action_sizes), dtype=float)
    if sizes.size == 0 or np.any(sizes < 1):
        raise ValueError(f"action_sizes must be a non-empty list of sizes >= 1, got {action_sizes}")
    return float(int(horizon) * np.sum(np.log(sizes)) / b)


def per_seed_slopes(cost_by_n: Mapping[int, Sequence[float]]) -> np.ndarray:
    """`C(N) = c0 + c1 N` fitted per seed; returns the `c1` of each seed.

    `cost_by_n` maps N to that N's per-seed costs, **seed-aligned**: entry `k` of every list is seed
    `k`. That alignment is what makes a per-seed fit meaningful, so it is checked rather than
    assumed -- E6 pairs its seeds (`app:common`), and a ragged mapping would silently fit across
    seeds instead of within them.
    """
    if len(cost_by_n) < 2:
        raise ValueError(
            f"a slope in N needs at least two values of N, got {sorted(cost_by_n)}. "
            f"`app:design` specifies N in {{1,2,3,4,6,8}} for E6.")
    ns = sorted(int(n) for n in cost_by_n)
    columns = [np.asarray(cost_by_n[n], dtype=float) for n in ns]
    lengths = {c.size for c in columns}
    if len(lengths) != 1:
        raise ValueError(
            f"N values have different seed counts {dict(zip(ns, [c.size for c in columns]))}; the "
            f"lists are seed-aligned, so a fit across ragged columns would mix seeds")
    n_seeds = columns[0].size
    if n_seeds == 0:
        raise ValueError("no seeds")
    stacked = np.stack(columns, axis=1)            # (n_seeds, n_N)
    if not np.isfinite(stacked).all():
        raise ValueError("cost values must all be finite")
    x = np.asarray(ns, dtype=float)
    # One least-squares line per seed. `polyfit` with a 2-D y fits each column, so the costs are
    # transposed to (n_N, n_seeds) and the slope row is taken.
    slopes = np.polyfit(x, stacked.T, deg=1)[0]
    return np.asarray(slopes, dtype=float).reshape(n_seeds)


def cost_slope_ci(cost_by_n: Mapping[int, Sequence[float]], n_boot: int = N_BOOT,
                  alpha: float = ALPHA, seed: int = 0) -> dict:
    """E6's `(point, lo, hi)` for `c1`, plus the per-seed slopes it came from.

    The returned `slope_ci` triple is what `predictions.p5_cost_slope_in_n` takes, so the figure and
    the pre-registered test read the same number from the same code path.
    """
    slopes = per_seed_slopes(cost_by_n)
    point, lo, hi = stratified_bootstrap_ci(slopes, n_boot=n_boot, alpha=alpha, seed=seed)
    return {"slope_ci": (point, lo, hi), "per_seed_slopes": slopes.tolist(),
            "n_seeds": int(slopes.size), "n_values": sorted(int(n) for n in cost_by_n)}

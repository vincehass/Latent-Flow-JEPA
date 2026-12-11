"""Aggregation exactly as the appendix 'Common protocol' specifies.

- per-seed score = mean over the 100 test episodes (done by the evaluator)
- across seeds: interquartile mean (IQM)
- 95% stratified bootstrap CI, 10,000 resamples, the SEED is the resampling unit
  (Agarwal et al. 2021). Stratified = resample seeds independently within each task.
- pairwise comparisons: two-sided Welch t-test on per-seed scores, Holm within a table
- effect sizes: differences with bootstrap CIs (paired by seed: seeds are shared)
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
from scipy import stats

N_BOOT = 10_000
ALPHA = 0.05


def iqm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Interquartile mean = 25% trimmed mean (as in rliable)."""
    return stats.trim_mean(np.asarray(x, dtype=float), proportiontocut=0.25, axis=axis)


def _as_strata(scores: Mapping[str, Sequence[float]] | Sequence[float]) -> dict[str, np.ndarray]:
    if isinstance(scores, Mapping):
        return {k: np.asarray(v, dtype=float) for k, v in scores.items()}
    return {"_": np.asarray(scores, dtype=float)}


def stratified_bootstrap_ci(
    scores: Mapping[str, Sequence[float]] | Sequence[float],
    statistic: Callable[[np.ndarray], float] = iqm,
    n_boot: int = N_BOOT, alpha: float = ALPHA, seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI. `scores` maps task -> per-seed scores.

    The statistic is applied to the concatenation of all strata (pooled IQM across tasks),
    matching rliable's aggregate over a (runs x tasks) score matrix.
    """
    strata = _as_strata(scores)
    rng = np.random.default_rng(seed)
    point = float(statistic(np.concatenate(list(strata.values()))))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        sample = [v[rng.integers(0, len(v), len(v))] for v in strata.values()]
        boots[b] = statistic(np.concatenate(sample))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def paired_difference_ci(
    a: Sequence[float], b: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = N_BOOT, alpha: float = ALPHA, seed: int = 0,
) -> tuple[float, float, float]:
    """CI of statistic(a - b) where a[k], b[k] share seed k. Used by decision rules P1-P7."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("paired comparison needs the same seeds for both methods")
    return stratified_bootstrap_ci(a - b, statistic=statistic, n_boot=n_boot, alpha=alpha, seed=seed)


def ratio_ci(num: Sequence[float], den: Sequence[float], n_boot: int = N_BOOT, alpha: float = ALPHA,
             seed: int = 0) -> tuple[float, float, float]:
    """CI of mean(num)/mean(den), seeds paired (e.g. P2: CIPE(no partition)/CIPE(LF))."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    point = float(num.mean() / den.mean())
    idx = rng.integers(0, len(num), (n_boot, len(num)))
    boots = num[idx].mean(1) / den[idx].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def welch_t(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    res = stats.ttest_ind(np.asarray(a, float), np.asarray(b, float), equal_var=False)
    return float(res.statistic), float(res.pvalue)


def holm(pvalues: Sequence[float], alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Holm-Bonferroni. Returns (adjusted p-values, reject mask) in the input order."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adj_sorted = np.minimum(adj_sorted, 1.0)
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj, adj <= alpha


def summarize_cell(per_seed: Sequence[float], seed: int = 0) -> dict:
    point, lo, hi = stratified_bootstrap_ci(per_seed, seed=seed)
    return {"iqm": point, "ci_low": lo, "ci_high": hi, "n_seeds": int(len(per_seed)),
            "mean": float(np.mean(per_seed))}

"""ESC-014 §1 item 2: does the world model's ranking of plans carry information?

Instruction 018 §1 item 2 asks, for 256 uniform plans per episode, for

* the **Spearman correlation** between the predicted `log R_hat = -||D z_T - x*||^2 / G` and the
  **true** `log R`, and
* the **top-1 regret**: the true reward of `argmax R_hat` against the true best of the 256.

Both are computed against plans whose true outcome is already on disk. `scripts/esc014_references.py`
stores, per episode, the plans it drew and the distance each one reached in the true simulator, and
`latentflow/envs/grn.py::log_reward` is exactly `-sum((x_T - x*) ** 2)` -- so the true log reward of
draw `j` is `-distance_j ** 2` with no rollout and no approximation. A rollout costs 5.3 CPU-s and
scoring a plan under a model costs microseconds, so this is the difference between ten CPU-hours per
configuration and a few seconds.

**Why both statistics, and not just the correlation.** Spearman answers "does the model order plans
like the truth does"; top-1 regret answers "does the one plan it would execute pay for it". They
come apart: a model can rank the field well and still put a bad plan first, and a model with a
correlation near zero can be lucky on the argmax. The planners execute an argmax, so regret is the
one that bears on `tab:grn`; the correlation is what says whether the ordering is information.

Regret is reported in the **true** log-reward units of the task (undivided, as `app:tasks` defines
`R`), and also as a fraction of the spread the 256 plans span on that episode, because a regret of
"40 nats" means nothing without knowing that the field is 400 nats wide.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "episode_rank_fidelity",
    "spearman",
    "summarise_rank_fidelity",
]


def spearman(a, b) -> float:
    """Spearman's rho, with ties given their average rank.

    Written here rather than taken from SciPy for one reason: SciPy is not a dependency of the
    runtime path this is called from. It agrees with `scipy.stats.spearmanr` to 1e-12 on the
    fixtures in `tests/test_rank_fidelity.py`, including the tied cases, which is the thing worth
    checking about a hand-rolled rank correlation.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"spearman needs equal lengths, got {a.shape} and {b.shape}")
    if a.size < 2:
        raise ValueError("a rank correlation over fewer than two points is not defined")
    ra, rb = _average_ranks(a), _average_ranks(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0.0 or sb == 0.0:
        # Every value tied on one side: the correlation is undefined, not 0. Returning 0 would
        # read as "no relationship" when the truth is "this episode cannot distinguish anything".
        return float("nan")
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(x.size, dtype=np.float64)
    # average the ranks within each group of equal values
    out = ranks.copy()
    i = 0
    xs = x[order]
    while i < x.size:
        j = i
        while j + 1 < x.size and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            out[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return out


def episode_rank_fidelity(predicted_log_r, true_log_r) -> dict:
    """Spearman and top-1 regret for one episode's field of plans.

    `predicted_log_r` may be on any positive-affine rescaling of the model's reward (the per-gene
    division, D-39) -- Spearman and the argmax are both invariant to it, which is why no `G` is
    passed in here.
    """
    p = np.asarray(predicted_log_r, dtype=np.float64).ravel()
    t = np.asarray(true_log_r, dtype=np.float64).ravel()
    if p.shape != t.shape:
        raise ValueError(f"{p.shape[0]} predictions for {t.shape[0]} plans")
    if p.size < 2:
        raise ValueError("rank fidelity over fewer than two plans is not defined")

    chosen = int(np.argmax(p))
    best = float(t.max())
    spread = best - float(t.min())
    regret = best - float(t[chosen])
    return {
        "n_plans": int(p.size),
        "spearman": spearman(p, t),
        "top1_regret": regret,
        "top1_regret_fraction_of_spread": (float(regret / spread) if spread > 0 else float("nan")),
        "top1_true_log_reward": float(t[chosen]),
        "best_true_log_reward": best,
        "true_log_reward_spread": spread,
        # Where the model's pick actually sits in the true ordering, 0 = the true best. Reported
        # because a regret in nats hides whether the pick was second or last.
        "top1_true_rank": int((t > t[chosen]).sum()),
    }


def summarise_rank_fidelity(per_episode: list[dict]) -> dict:
    """Means over episodes, and the one number that says whether the ordering is information.

    The mean Spearman is taken over the episodes where it is defined; `n_episodes_undefined` counts
    the rest rather than letting them vanish into a smaller denominator.
    """
    if not per_episode:
        raise ValueError("no episodes to summarise")
    rho = np.array([e["spearman"] for e in per_episode], dtype=np.float64)
    defined = rho[~np.isnan(rho)]
    out = {
        "n_episodes": len(per_episode),
        "n_episodes_undefined_spearman": int(np.isnan(rho).sum()),
        "n_plans_per_episode": int(per_episode[0]["n_plans"]),
        "spearman_mean": float(defined.mean()) if defined.size else float("nan"),
        "spearman_median": float(np.median(defined)) if defined.size else float("nan"),
        "spearman_min": float(defined.min()) if defined.size else float("nan"),
        "spearman_max": float(defined.max()) if defined.size else float("nan"),
        # The fraction of episodes where the model orders plans better than chance at all.
        "fraction_of_episodes_with_positive_spearman":
            (float((defined > 0).mean()) if defined.size else float("nan")),
        "top1_regret_mean": float(np.mean([e["top1_regret"] for e in per_episode])),
        "top1_regret_fraction_of_spread_mean":
            float(np.nanmean([e["top1_regret_fraction_of_spread"] for e in per_episode])),
        "top1_true_rank_mean": float(np.mean([e["top1_true_rank"] for e in per_episode])),
    }
    # A planner that picked uniformly at random would average (n-1)/2 in true rank. Stated as a
    # ratio so the table has a chance line to read the mean against, which is the whole question
    # ESC-014 asks: is this a defect, or is the ranking simply uninformative?
    n = out["n_plans_per_episode"]
    out["top1_true_rank_under_random_choice"] = (n - 1) / 2
    out["top1_true_rank_over_random"] = (out["top1_true_rank_mean"] / ((n - 1) / 2)
                                         if n > 1 else float("nan"))
    return out

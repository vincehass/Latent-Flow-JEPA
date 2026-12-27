"""Pre-registered decision rules P1-P7 (item M4.4a). Appendix Table `tab:predictions`.

Each rule is a function of per-seed arrays returning `{"supported": bool, ...numbers}`. The rule
text in every docstring is quoted from the table's "Supported if" column, verbatim, because that
column IS the rule: `prompts/BUILD.md` forbids changing a rule after seeing data, and a rule
paraphrased is a rule already half-changed.

Two things these functions deliberately do not do.

They do no statistics of their own. Every interval comes from `latentflow/stats/aggregate.py` --
one bootstrap implementation, as the protocol requires -- and these are the composition of those
intervals into a verdict. `paired_difference_ci`'s own docstring names P1-P7 as its caller.

They never return "unsupported" for a missing input. A prediction that comes out unsupported is a
**result** and must be reported as one, so it has to be impossible to confuse with a prediction that
was never evaluated: a rule given the wrong shape, an empty array or mismatched seeds raises.
`verdict_table` reports an absent experiment as `None`, which `scripts/make_tables.py` renders as
`\\TBD`, and that is the only way a cell can be blank.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy import stats as _scipy_stats

from latentflow.stats.aggregate import ALPHA, N_BOOT, paired_difference_ci, ratio_ci

__all__ = [
    "RULES",
    "one_device",
    "p1_cost_parity",
    "p2_partition_lowers_cipe",
    "p3_interaction_latent_probes",
    "p4_softnash_bound_and_trend",
    "p5_cost_slope_in_n",
    "p6_variance_aware_reward",
    "p7_cem_mean_vs_best_elite",
    "verdict_table",
]

# The minimum step-time advantage P1 asks for. Not a tuning knob: it is the ">= 10x" in the
# prediction's own text and in prop:cost, and the table's "Supported if" repeats it.
P1_TIME_RATIO = 10.0


def one_device(records: Sequence[Mapping], what: str) -> str:
    """The single `device` every record in a prediction set was produced on, or an error.

    **DEV-020's condition (1), enforced rather than written down.** E9's 70 runs are on BUILD's M1
    under `mps`, approved on the ground that P7 is a *paired* difference, so a machine's effect on
    absolute success rate cancels within each pair. That argument holds only while **one** machine
    produced the set: `mps` has no deterministic `embedding_dense_backward_mps`, so a later cluster
    re-run differs in low-order digits, and pooling it with these would break the cancellation the
    approval rests on.

    The condition was stated in prose and enforced by nothing, which is the shape of fault
    `docs/DEVIATIONS.md` DEV-020 and report 067 §3 are most exposed to: **pooling is what an
    aggregator does by default, and the entry licensing the read is not in its path.** VERIFY's
    note on #80, acted on rather than filed, on the reasoning that settled #63 — where a check over
    every committed record beat a call inside `save_result`, because it covers what is already
    written and not only the next thing written.

    Raises rather than warns: a mixed set is not a worse measurement, it is a different one.
    """
    if not records:
        raise ValueError(f"{what}: no records, so no device to check")
    # Absence is refused in its own right, BEFORE the count, and the order is the whole of it.
    # `r.get("device", "")` turns a missing key into a value, so a set in which *every* record lacks
    # one has exactly one "device" and passes a count check -- returning `''` as the machine the
    # prediction ran on. That is "not measured" read as "fine", which is the fault
    # `latent_floor_violations` was built to refuse, and it is worse here: the function does not
    # withhold an answer, it manufactures one, and a set with no provenance comes back named.
    # VERIFY's required fix on #84, reproduced before applying -- seventy records with no key were
    # ACCEPTED as `''`, and so were seventy with `device: ""`. The mixed case was already refused,
    # which is why a test named for absence passed: disagreement was doing the work.
    missing = [i for i, r in enumerate(records) if not str(r.get("device", "")).strip()]
    if missing:
        raise ValueError(
            f"{what}: {len(missing)} of {len(records)} records carry no `device` (first at index "
            f"{missing[0]}). A record with no device has no provenance for the machine it ran on, "
            f"and DEV-020 approves E9 on the ground that one machine produced the whole set -- so "
            f"this is a miss, not a set that agrees. Re-score the records, do not assume them.")
    devices = sorted({str(r["device"]) for r in records})
    if len(devices) != 1:
        raise ValueError(
            f"{what}: records from {len(devices)} devices {devices}. A prediction whose rule is a "
            f"paired difference is computed within one machine's runs -- DEV-020 approves E9 on "
            f"BUILD's M1 on exactly that ground, and names as its first condition that these runs "
            f"are one set and no cluster re-run is pooled with them. Report the second machine as a "
            f"separate measurement.")
    return devices[0]


def _paired(a: Sequence[float], b: Sequence[float], what: str) -> tuple[np.ndarray, np.ndarray]:
    """Two per-seed arrays that must be the same seeds, non-empty, and finite."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError(f"{what}: per-seed scores are one-dimensional, got {a.shape} and {b.shape}")
    if a.shape != b.shape:
        raise ValueError(f"{what}: paired over seeds, so both arrays need the same seeds "
                         f"({a.size} vs {b.size})")
    if a.size == 0:
        raise ValueError(f"{what}: no seeds. An unsupported prediction is a result and must not be "
                         f"confusable with one that was never run")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f"{what}: non-finite per-seed score")
    return a, b


def p1_cost_parity(sr_lf_gfn: Sequence[float], sr_lf_cem: Sequence[float],
                   step_time_lf_gfn: float, step_time_lf_cem: float,
                   n_boot: int = N_BOOT, alpha: float = ALPHA, seed: int = 0) -> dict:
    """P1 (Main-1): "CI of SR difference includes 0 or is positive, and time ratio >= 10".

    Note what the rule does **not** say. It does not ask LF-GFN to beat LF-CEM: "includes 0 or is
    positive" makes a tie a success, because the claim is cost at matched quality (`prop:cost`).
    So the only way to fail the first half is a CI lying entirely **below** zero -- LF-GFN
    measurably worse. Written as `hi >= 0` for that reason rather than as a test for overlap.

    `time ratio` is LF-CEM's per-step time over LF-GFN's, so ">= 10" means LF-GFN is at least ten
    times cheaper, which is the direction the prediction states.
    """
    a, b = _paired(sr_lf_gfn, sr_lf_cem, "P1")
    if not (step_time_lf_gfn > 0 and step_time_lf_cem > 0):
        raise ValueError("P1: step times must be positive seconds")
    point, lo, hi = paired_difference_ci(a, b, n_boot=n_boot, alpha=alpha, seed=seed)
    ratio = float(step_time_lf_cem) / float(step_time_lf_gfn)
    sr_ok, time_ok = bool(hi >= 0.0), bool(ratio >= P1_TIME_RATIO)
    return {"supported": sr_ok and time_ok,
            "sr_difference": point, "sr_ci": [lo, hi], "sr_not_worse": sr_ok,
            "time_ratio": ratio, "time_ratio_required": P1_TIME_RATIO, "time_ok": time_ok}


def p2_partition_lowers_cipe(cipe_no_partition: Sequence[float], cipe_lf: Sequence[float],
                             n_boot: int = N_BOOT, alpha: float = ALPHA, seed: int = 0) -> dict:
    """P2 (Main-2): "CI of CIPE(no partition)/CIPE(LF) above 1".

    A ratio and not a difference, and in that order: CIPE is an error, so removing the partition
    making it *larger* is the prediction. Supported means the whole interval is above 1.
    """
    num, den = _paired(cipe_no_partition, cipe_lf, "P2")
    if (den <= 0).any():
        raise ValueError("P2: CIPE(LF) has a non-positive seed, so the ratio is undefined")
    point, lo, hi = ratio_ci(num, den, n_boot=n_boot, alpha=alpha, seed=seed)
    return {"supported": bool(lo > 1.0), "ratio": point, "ci": [lo, hi], "threshold": 1.0}


def p3_interaction_latent_probes(auroc_z_int: Sequence[float], auroc_z_s: Sequence[float],
                                 n_boot: int = N_BOOT, alpha: float = ALPHA,
                                 seed: int = 0) -> dict:
    """P3 (E1): "CI of probe-AUROC difference above 0", for z_int against z_s."""
    a, b = _paired(auroc_z_int, auroc_z_s, "P3")
    point, lo, hi = paired_difference_ci(a, b, n_boot=n_boot, alpha=alpha, seed=seed)
    return {"supported": bool(lo > 0.0), "auroc_difference": point, "ci": [lo, hi]}


def p4_softnash_bound_and_trend(nashconv_by_beta: Mapping[float, Sequence[float]],
                                bound_by_beta: Mapping[float, float],
                                n_boot: int = N_BOOT, alpha: float = ALPHA,
                                seed: int = 0) -> dict:
    """P4 (E5): "below bound at every beta; negative Spearman correlation with beta".

    Two conjuncts and they fail differently, so both are reported whichever way the verdict goes.
    "At every beta" is read on the **point estimate** against that beta's own bound, as the table
    says; the per-beta CI is reported beside it so a marginal case is visible rather than hidden
    inside a boolean.

    The Spearman correlation is over (beta, mean NashConv) pairs -- one point per beta, not per
    seed -- because the prediction is about the trend in beta.
    """
    if not nashconv_by_beta:
        raise ValueError("P4: no betas")
    betas = sorted(float(b) for b in nashconv_by_beta)
    missing = [b for b in betas if b not in {float(k) for k in bound_by_beta}]
    if missing:
        raise ValueError(f"P4: no bound given for beta {missing}")
    per_beta, means = {}, []
    for beta in betas:
        vals = np.asarray(nashconv_by_beta[beta], float)
        if vals.size == 0 or not np.isfinite(vals).all():
            raise ValueError(f"P4: beta {beta} has no finite seeds")
        from latentflow.stats.aggregate import stratified_bootstrap_ci
        point, lo, hi = stratified_bootstrap_ci(vals, n_boot=n_boot, alpha=alpha, seed=seed)
        bound = float(bound_by_beta[beta])
        per_beta[beta] = {"nashconv": point, "ci": [lo, hi], "bound": bound,
                          "below_bound": bool(point < bound)}
        means.append(point)
    below_all = all(v["below_bound"] for v in per_beta.values())
    if len(betas) < 3:
        raise ValueError("P4: a Spearman correlation over fewer than three betas is not a trend; "
                         "`app:design` specifies beta in {1,2,4,8,16}")
    rho, pvalue = _scipy_stats.spearmanr(betas, means)
    falls = bool(rho < 0)
    return {"supported": below_all and falls, "below_bound_at_every_beta": below_all,
            "spearman_rho": float(rho), "spearman_p": float(pvalue), "falls_with_beta": falls,
            "per_beta": {str(k): v for k, v in per_beta.items()}}


def p5_cost_slope_in_n(slope_ci_lf_gfn: Sequence[float], slope_ci_lf_cem: Sequence[float]) -> dict:
    """P5 (E6): "slope CIs do not overlap", with LF-GFN's slope the lower of the two.

    Each argument is that method's own (point, lo, hi) for the slope c1 of cost in N, as E6
    reports it. Non-overlap alone would also be satisfied by LF-GFN being *worse*, so the
    direction the prediction states is checked too and reported separately.
    """
    gfn = np.asarray(slope_ci_lf_gfn, float)
    cem = np.asarray(slope_ci_lf_cem, float)
    for name, v in (("LF-GFN", gfn), ("LF-CEM", cem)):
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError(f"P5: {name} needs a finite (point, lo, hi), got {v}")
        if not v[1] <= v[0] <= v[2]:
            raise ValueError(f"P5: {name}'s point estimate {v[0]} is outside its CI "
                             f"[{v[1]}, {v[2]}]")
    disjoint = bool(gfn[2] < cem[1] or cem[2] < gfn[1])
    lower = bool(gfn[0] < cem[0])
    return {"supported": disjoint and lower, "cis_disjoint": disjoint,
            "lf_gfn_slope_lower": lower,
            "lf_gfn": {"slope": float(gfn[0]), "ci": [float(gfn[1]), float(gfn[2])]},
            "lf_cem": {"slope": float(cem[0]), "ci": [float(cem[1]), float(cem[2])]}}


def p6_variance_aware_reward(sr_with_variance_head: Sequence[float], sr_plain: Sequence[float],
                             n_boot: int = N_BOOT, alpha: float = ALPHA, seed: int = 0) -> dict:
    """P6 (E7): "CI of SR difference above 0", variance-aware reward minus plain."""
    a, b = _paired(sr_with_variance_head, sr_plain, "P6")
    point, lo, hi = paired_difference_ci(a, b, n_boot=n_boot, alpha=alpha, seed=seed)
    return {"supported": bool(lo > 0.0), "sr_difference": point, "ci": [lo, hi]}


def p7_cem_mean_vs_best_elite(sr_best_elite: Sequence[float], sr_mean: Sequence[float],
                              n_boot: int = N_BOOT, alpha: float = ALPHA, seed: int = 0) -> dict:
    """P7 (E9): "CI of SR difference above 0".

    The prediction is that CEM's **mean** execution *underperforms* best-elite on mirror-symmetric
    PushT (`prop:cem`: averaging two mirror-image elites gives a plan that is neither). So the
    difference whose CI must be above zero is best-elite minus mean, and the argument order says
    so rather than relying on a sign convention nobody can see at the call site.
    """
    a, b = _paired(sr_best_elite, sr_mean, "P7")
    point, lo, hi = paired_difference_ci(a, b, n_boot=n_boot, alpha=alpha, seed=seed)
    return {"supported": bool(lo > 0.0), "sr_difference": point, "ci": [lo, hi]}


# ID -> (the experiment that fills it, the rule). `docs/EXPERIMENTS.md` carries the same mapping;
# this one is what `scripts/make_tables.py` iterates, so the two cannot silently disagree about
# which experiment decides which prediction.
RULES = {
    "P1": ("Main-1", p1_cost_parity),
    "P2": ("Main-2", p2_partition_lowers_cipe),
    "P3": ("E1", p3_interaction_latent_probes),
    "P4": ("E5", p4_softnash_bound_and_trend),
    "P5": ("E6", p5_cost_slope_in_n),
    "P6": ("E7", p6_variance_aware_reward),
    "P7": ("E9", p7_cem_mean_vs_best_elite),
}


def verdict_table(evaluated: Mapping[str, dict | None]) -> dict:
    """Collect whatever has been evaluated into one verdict per prediction.

    `None` means the experiment has not produced VERIFY-passed numbers yet and the cell is
    `\\TBD`. It is **not** `supported: false`: an unsupported prediction is a finding about the
    method and a missing one is a finding about the schedule, and a table that renders them alike
    would report the second as the first.
    """
    unknown = sorted(set(evaluated) - set(RULES))
    if unknown:
        raise ValueError(f"not pre-registered predictions: {unknown}. P1-P7 are the whole set "
                         f"(tab:predictions); a new one cannot be added after seeing data")
    out = {}
    for pid, (experiment, _rule) in RULES.items():
        result = evaluated.get(pid)
        out[pid] = {"experiment": experiment,
                    "supported": None if result is None else bool(result["supported"]),
                    "evaluated": result is not None, "detail": result}
    out["_summary"] = {
        "n_predictions": len(RULES),
        "n_evaluated": sum(1 for p in RULES if evaluated.get(p) is not None),
        "n_supported": sum(1 for p in RULES
                           if evaluated.get(p) is not None and evaluated[p]["supported"]),
    }
    return out

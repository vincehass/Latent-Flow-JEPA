"""Instruction 107 §2's ceiling and §4's decision rule, executed rather than restated.

Condition (II) of arXiv:2612.29746 §3.1 -- the transition model ranks like the world -- is measured
as a Spearman correlation between the model's score over a candidate set and the candidates' true
outcomes. This module holds the two things that decide what such a number means, both fixed before
the measurement runs:

* **The ceiling.** Selection and execution use different noise draws (`_oracle_plan_fn`'s docstring
  says so, deliberately, to make the oracle achievable rather than an upper bound), so a
  candidate's true outcome is itself a random variable and the achievable correlation is below 1.
  Rolling the same candidates out under two independent execution seeds gives `rho_xx`, the
  two-execution agreement, and **the ceiling is sqrt(rho_xx), not rho_xx** -- the model ranks
  *expected* outcomes against *one* execution, so noise enters one side only, while the
  two-execution agreement has it on both. That is the classical attenuation relation.
* **The decision.** §4's three readings are decided against **intervals, not point estimates**,
  because at n = 32 the interval around rho_obs = 0.30 contains both zero and a ceiling of 0.59, so
  two of the three readings can be true at once and the reader picks. `decide_case` refuses to
  return one of the outer readings unless the interval excludes the other end.

**Why sqrt and not the ratio alone.** Report rho_obs, rho_xx, sqrt(rho_xx) and the bounded ratio
together: the attenuation relation is exact for additive noise and only approximate for a rank
correlation, so a reader must be able to redo it. `ceiling_report` returns all four for that reason.

**Nothing here aggregates.** The trimmed mean and the bootstrap over episodes come from
`latentflow.stats.aggregate`, which is the project's own and the only one; this module takes
intervals as arguments and never computes a second one (`prompts/BUILD.md` rule 3).
"""

from __future__ import annotations

import math

CASE_NEAR_ZERO = "near_zero_with_substantial_ceiling"
CASE_NEAR_CEILING = "close_to_the_ceiling"
CASE_MIDDLE = "middle"

__all__ = [
    "CASE_MIDDLE",
    "CASE_NEAR_CEILING",
    "CASE_NEAR_ZERO",
    "attenuation_ceiling",
    "ceiling_report",
    "decide_case",
    "fraction_beaten",
]


def attenuation_ceiling(rho_xx: float) -> float:
    """sqrt(rho_xx), the achievable correlation for a perfect ranker; 0.0 for rho_xx <= 0.

    A negative two-execution agreement is noise, not a negative ceiling: its square root is not
    real, and the honest reading is that the measurement found no reproducible ordering at all. It
    returns 0.0 and the caller reports `rho_xx` beside it, which is why the raw value is never
    dropped.
    """
    return math.sqrt(rho_xx) if rho_xx > 0 else 0.0


def ceiling_report(rho_obs: float, rho_xx: float) -> dict:
    """rho_obs, rho_xx, sqrt(rho_xx) and the ratio bounded at 1, with the passes left to the caller.

    `n_passes` is deliberately not defaulted here: §2 requires the number of execution passes
    printed beside every rho_xx, because a rho_xx from two passes and one from three are not
    comparable figures, and a default would let a report omit it silently.
    """
    ceiling = attenuation_ceiling(rho_xx)
    ratio = min(rho_obs / ceiling, 1.0) if ceiling > 0 else float("nan")
    return {"rho_obs": float(rho_obs), "rho_xx": float(rho_xx), "ceiling_sqrt_rho_xx": ceiling,
            "ratio_of_available_ordering": ratio,
            "ratio_is_bounded_at_one": True,
            "relation": "exact for additive noise, approximate for a rank correlation -- the raw "
                        "rho_obs and rho_xx are printed so the reader can redo it"}


def fraction_beaten(top1_true_rank: int, n_plans: int) -> float:
    """What fraction of the candidate set the model's pick actually beats in truth.

    `top1_true_rank` counts the candidates strictly better than the pick (0 = the true best), which
    is what `episode_rank_fidelity` records. **Under a model with no information this is 0.5 in
    expectation**, which is the random-plan control recovered as a special case of the same table --
    so the chance line is a property of the quantity and not a separate measurement.
    """
    if n_plans < 2:
        raise ValueError("the fraction beaten is not defined over fewer than two plans")
    return (n_plans - 1 - int(top1_true_rank)) / (n_plans - 1)


def decide_case(ci_low: float, ci_high: float, ceiling: float) -> dict:
    """§4's three readings, decided against the interval and never against the point estimate.

    * *near zero while the ceiling is substantial* requires the interval to **contain zero and
      exclude the ceiling**;
    * *close to the ceiling* requires it to **contain the ceiling and exclude zero**;
    * **everything else is the middle reading, including an interval containing both** -- which is
      what an underpowered measurement looks like and must not be reported as either of the others.

    The returned `why` names which clause decided it, so a report cannot state a category whose
    condition the interval did not meet. A reading that cannot be decided is the same defect as a
    check that cannot fail (PROTOCOL item 30's near relation).
    """
    if ci_low > ci_high:
        raise ValueError(f"interval [{ci_low}, {ci_high}] is inverted")
    contains_zero = ci_low <= 0.0 <= ci_high
    contains_ceiling = ci_low <= ceiling <= ci_high
    if contains_zero and not contains_ceiling:
        case, why = CASE_NEAR_ZERO, "the interval contains zero and excludes the ceiling"
    elif contains_ceiling and not contains_zero:
        case, why = CASE_NEAR_CEILING, "the interval contains the ceiling and excludes zero"
    elif contains_zero and contains_ceiling:
        case, why = CASE_MIDDLE, ("the interval contains BOTH zero and the ceiling, which is an "
                                  "underpowered measurement and not a finding either way")
    else:
        case, why = CASE_MIDDLE, "the interval excludes both zero and the ceiling"
    return {"case": case, "why": why, "contains_zero": contains_zero,
            "contains_ceiling": contains_ceiling, "ci": (float(ci_low), float(ci_high)),
            "ceiling": float(ceiling),
            "licenses_method_claim": False}

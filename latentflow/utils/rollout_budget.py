"""Instruction 106 §1.3's pass rule, executed rather than restated.

The rule was fixed **before any of stage A ran** (D-89), and this module is where it is fixed. It
exists rather than being applied by hand in a report because a check retyped per use can be tuned
to the answer it is given, and a guard in a committed file cannot be retyped (PROTOCOL item 28).
Everything the rule commits to is here; everything it refuses to commit to raises instead of
returning a number.

**What the rule is.** A paired contrast at matched budget, not a threshold test. At each budget,
eta in {0.0, 1.0, 10.0} runs at the same run seed and the same chosen configuration, and the
comparison is *within seed and within budget*. The primary quantity is
`val_decoder_r2_rollout`, compared as a **difference** against the seed's own eta = 0.0 control.

**What the rule is not** (§1.2, §1.4, and worth repeating wherever it is quoted):

* **There is no magnitude threshold, and `stage_a_verdict` will not compute one.** The quantity
  takes values on both sides of zero, so a ratio against the control is meaningless: a control at
  zero auto-passes, a slightly negative one auto-fails however large the gain, and a slightly
  positive one lets a trivial gain clear any bar. `ratio_against_control` exists only to raise,
  because the figure is the one a reader will reach for.
* **It is not a clean pre-registration and must not be described as one.** Twelve records were in
  view when the rule was written. What stands in for cleanliness is that no threshold is taken
  from them *and none of them could calibrate one* -- the only within-budget contrast that exists
  there, eta = 10 against eta = 1, runs an order of magnitude in both directions with no consistent
  sign.
* **At three seeds the paired interval is not a second condition.** Through this project's own
  bootstrap with the trimmed mean, three values are trimmed by floor(3 * 0.25) = 0, so the
  interval's endpoints are the smallest and largest of the three differences: "positive at all
  three seeds" and "the interval excludes zero" are the *same statement*, at any effect size.
  `three_seed_range` returns that range and says so in its own result, so a report quoting it
  cannot present it as independent corroboration. **This is PROTOCOL item 30**, which names this
  instruction's own first revision as one of its two instances: two instruments agreeing is
  evidence only where the construction permits them to differ, and here no input exists on which
  one clause could move while the other stayed. The rule's first revision was about to report the
  two as two pass conditions.
"""

from __future__ import annotations

ROLLOUT_PRIMARY = "val_decoder_r2_rollout"
CONTROL_ETA = 0.0
ROLLOUT_ETAS = (1.0, 10.0)
SMOKE_SEGMENT = "_smoke"

__all__ = [
    "CONTROL_ETA",
    "ROLLOUT_ETAS",
    "ROLLOUT_PRIMARY",
    "SMOKE_SEGMENT",
    "aggregation_violations",
    "paired_differences",
    "rank_credit",
    "ratio_against_control",
    "stage_a_verdict",
    "three_seed_range",
]


def aggregation_violations(path: str, record: dict, budget_steps: int) -> list[str]:
    """Why this record may not be read against the rule; empty means it may.

    **The path limb is first and it is the one this instruction needed.** D-88 rules that it is the
    PATH that excludes a record from aggregation -- anything under `results/_smoke/` is excluded
    whatever produced it, and `prompts/BUILD.md` rule 7 is the half that says smoke runs are never
    aggregated. All twelve of the `decode_rollout_eta` records instruction 106 reasons from live
    under `results/_smoke/`, with `git_dirty = false`, a full 20,000-step budget and a clean commit:
    sound runs filed in the one directory the protocol never reads. A guard that checked only the
    budget and the dirty flag would admit every one of them.

    The budget limb is matched rather than minimum. A 40,000-step record and a 20,000-step one are
    both full-budget runs and neither is wrong; they are simply not each other's control, and the
    rule's whole content is "within budget".
    """
    problems = []
    if SMOKE_SEGMENT in str(path).split("/"):
        problems.append(
            f"{path} is under results/{SMOKE_SEGMENT}/, which D-88 excludes from aggregation "
            f"whatever produced it (prompts/BUILD.md rule 7)")
    steps = (record.get("metrics") or {}).get("wm_steps")
    if steps != int(budget_steps):
        problems.append(f"wm_steps is {steps!r}, not the {int(budget_steps)} this contrast is at")
    tune = (record.get("extra") or {}).get("tune") or {}
    if tune and tune.get("budget_fraction") != 1.0:
        problems.append(f"extra.tune.budget_fraction is {tune.get('budget_fraction')!r}, not 1.0")
    if record.get("git_dirty"):
        problems.append("git_dirty=true (not allowed for a run a conclusion is read from)")
    return problems


def ratio_against_control(*_args, **_kwargs):
    """Never. The primary quantity is compared as a difference and never as a ratio (§1.3).

    This raises instead of being absent because absence is an invitation: the ratio is the figure a
    reader reaches for, and the twelve records already contain one (median 4.82) that is a *budget*
    ratio at fixed eta rather than a *control* ratio at fixed budget. Returning nothing would let
    that 4.82 be mistaken for this rule's quantity; raising names the mistake at the call site.
    """
    raise NotImplementedError(
        "instruction 106 §1.3: `val_decoder_r2_rollout` is compared as a DIFFERENCE against the "
        "seed's own eta = 0.0 control and never as a ratio. The quantity takes values on both "
        "sides of zero, so a ratio against the control has no fixed meaning -- a control at zero "
        "auto-passes and a slightly negative one auto-fails however large the gain. The rule "
        "commits to a direction and claims no effect size.")


def paired_differences(cells: dict[tuple[int, float], float]) -> dict[float, dict[int, float]]:
    """Per arm, the within-seed difference against that seed's own eta = 0.0 control.

    `cells` is keyed `(seed, eta)`. A seed with no control is refused rather than dropped: dropping
    it would quietly change the "all three seeds" the rule is written against into "all the seeds
    that happened to have a control".
    """
    seeds = sorted({seed for seed, _ in cells})
    missing = [s for s in seeds if (s, CONTROL_ETA) not in cells]
    if missing:
        raise ValueError(
            f"seeds {missing} have no eta = {CONTROL_ETA} control at this budget, so no paired "
            f"difference exists for them. The rule compares within seed; a seed without its own "
            f"control cannot be read against it and must not be dropped from the three.")
    return {eta: {s: cells[(s, eta)] - cells[(s, CONTROL_ETA)]
                  for s in seeds if (s, eta) in cells}
            for eta in ROLLOUT_ETAS}


def three_seed_range(differences: dict[int, float]) -> dict:
    """The range of the three differences, carrying no information beyond their signs.

    Returned with `is_not_a_second_condition` set, so a report cannot quote the endpoints as an
    interval that independently excludes zero. At n = 3 the trimmed-mean bootstrap trims
    floor(3 * 0.25) = 0 values, so these endpoints ARE the smallest and largest difference and
    "positive at all three" and "excludes zero" are one statement.
    """
    values = [differences[s] for s in sorted(differences)]
    return {"low": min(values), "high": max(values), "n_seeds": len(values),
            "all_positive": all(v > 0 for v in values),
            "is_not_a_second_condition": True,
            "note": "endpoints are the min and max of the three differences; at n=3 the trimmed "
                    "mean trims nothing, so this restates the signs and adds no evidence"}


def rank_credit(cells: dict[tuple[int, float], float]) -> dict[float, dict[int, float]]:
    """Rank rise credited to the term only to the extent it exceeds the control's rise (§1.3).

    This is VERIFY's objection written into the rule: `val_effective_rank` rises with the budget on
    its own (3 of 3 pairs on the existing records), so a rank that rose at 40,000 steps is a rank
    the budget raised until the control at the same budget says otherwise. The subtraction is the
    whole of the credit; no floor is applied here, because D-53(b)'s floors are a separate
    question and a pass here grants no eligibility there.
    """
    return paired_differences(cells)


def stage_a_verdict(cells: dict[tuple[int, float], float]) -> dict:
    """Pass or fail against §1.3 as written, with the lenient reading reported beside it.

    §1.3 reads "the eta = 1.0 **or** the eta = 10.0 record exceeds its own seed's eta = 0.0 record
    at **all three** seeds". Two readings are available and they differ:

    * **arm-wise** (the one that rules): *one arm* clears its control at all three seeds.
    * **per-seed**: at each seed, *whichever* of the two arms is better clears that seed's control.

    The arm-wise reading governs, and the reason is §1.4's own: the per-seed reading picks which
    arm to credit after seeing the data, at each seed independently, which is choosing the
    comparison from the records. Both are returned, because a rule that silently took one reading
    of an ambiguous sentence would be the rule being decided by whoever ran it -- the verdict is
    `passed`, and `passed_lenient` is reported so the difference is the reader's to see.
    """
    diffs = paired_differences(cells)
    seeds = sorted({seed for seed, _ in cells})
    per_arm = {eta: all(d > 0 for d in diffs[eta].values()) and len(diffs[eta]) == len(seeds)
               for eta in ROLLOUT_ETAS}
    best = {s: max(diffs[eta][s] for eta in ROLLOUT_ETAS if s in diffs[eta]) for s in seeds}
    return {
        "passed": any(per_arm.values()),
        "passing_arms": [eta for eta, ok in per_arm.items() if ok],
        "per_arm_all_seeds_positive": per_arm,
        "passed_lenient": all(v > 0 for v in best.values()),
        "differences": diffs,
        "ranges": {eta: three_seed_range(diffs[eta]) for eta in ROLLOUT_ETAS if diffs[eta]},
        "n_seeds": len(seeds),
        "claim_if_passed": "the rollout-decoding term makes latent rollouts decodable where the "
                           "same objective without it does not, at matched budget",
        "grants_eligibility": False,
    }

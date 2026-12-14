"""The pre-registered decision rules P1-P7 (item M4.4a), on synthetic inputs.

`prompts/BUILD.md`: "A pre-registered prediction that comes out unsupported is a result, not a bug.
Never re-tune or re-run to change a conclusion." That makes these rules the one piece of analysis
code whose job is to be able to say no. So the tests here are mostly the no cases, and the two
failure modes that would quietly destroy the pre-registration are:

  * a rule that cannot return False -- the verdict then carries no information at all;
  * a rule that returns False for a MISSING experiment -- which reports a scheduling fact as a
    finding about the method, and is the more dangerous of the two because it looks like a result.

Every rule is checked in both directions, and `verdict_table` is checked to keep "not run" and
"run and unsupported" apart.
"""
import numpy as np
import pytest

from latentflow.stats.predictions import (
    RULES,
    p1_cost_parity,
    p2_partition_lowers_cipe,
    p3_interaction_latent_probes,
    p4_softnash_bound_and_trend,
    p5_cost_slope_in_n,
    p6_variance_aware_reward,
    p7_cem_mean_vs_best_elite,
    verdict_table,
)

SEEDS = 10


def _around(value: float, spread: float = 0.005, n: int = SEEDS, draw: int = 0) -> list[float]:
    """n per-seed scores near `value`, deterministic, tight enough for a CI to exclude zero.

    `draw` picks a different noise realisation. Two calls with the same `draw` return *identical*
    arrays, which makes a paired difference exactly zero and its CI degenerate -- fine for "the CI
    contains zero", misleading as a model of a tie, so the tie cases pass different draws.
    """
    rng = np.random.default_rng(draw)
    return list(value + spread * rng.standard_normal(n))


# ----------------------------------------------------------------------------- P1, the odd one
def test_p1_counts_a_tie_as_supported_because_the_claim_is_cost_at_matched_quality():
    """"includes 0 or is positive" -- so a tie supports P1. Not a loose reading: `prop:cost` is a
    claim about cost at matched success, and requiring LF-GFN to WIN on success would be a
    different and stronger prediction than the one registered."""
    r = p1_cost_parity(_around(0.80, draw=1), _around(0.80, draw=2),
                       step_time_lf_gfn=0.01, step_time_lf_cem=0.15)
    assert r["supported"] and r["sr_not_worse"]
    lo, hi = r["sr_ci"]
    assert lo < 0 < hi, f"two methods at the same success rate should straddle zero, got {lo}-{hi}"


def test_p1_fails_when_lf_gfn_is_measurably_worse_on_success():
    r = p1_cost_parity(_around(0.60), _around(0.85), step_time_lf_gfn=0.01, step_time_lf_cem=0.15)
    assert not r["supported"]
    assert not r["sr_not_worse"], "a CI entirely below zero has to fail the success half"
    assert r["time_ok"], "and the time half should still be reported as met"


def test_p1_fails_on_the_time_ratio_alone():
    """Nine times cheaper is not the registered prediction; ten is."""
    r = p1_cost_parity(_around(0.82), _around(0.80), step_time_lf_gfn=0.01, step_time_lf_cem=0.09)
    assert not r["supported"] and not r["time_ok"] and r["sr_not_worse"]
    assert r["time_ratio"] == pytest.approx(9.0)


def test_p1_is_exactly_ten_times_inclusive():
    """">= 10" includes 10, and a boundary that silently excluded it would move the rule."""
    r = p1_cost_parity(_around(0.80), _around(0.80), step_time_lf_gfn=0.01, step_time_lf_cem=0.10)
    assert r["time_ok"] and r["time_ratio"] == pytest.approx(10.0)


# --------------------------------------------------------------------------------- P2 and P3
def test_p2_is_a_ratio_above_one_and_fails_when_the_partition_does_not_help():
    good = p2_partition_lowers_cipe(_around(0.030, 0.001), _around(0.014, 0.001))
    assert good["supported"] and good["ci"][0] > 1.0
    tie = p2_partition_lowers_cipe(_around(0.014, 0.001, draw=1), _around(0.014, 0.001, draw=2))
    assert not tie["supported"], "equal CIPE must not support a prediction that removing the "\
                                 "partition makes it worse"


def test_p2_refuses_a_zero_denominator_instead_of_returning_infinity():
    with pytest.raises(ValueError, match="non-positive"):
        p2_partition_lowers_cipe([0.03] * SEEDS, [0.0] * SEEDS)


def test_p3_needs_the_interaction_latent_to_win_not_merely_to_tie():
    win = p3_interaction_latent_probes(_around(0.90, 0.01), _around(0.60, 0.01))
    assert win["supported"] and win["ci"][0] > 0
    tie = p3_interaction_latent_probes(_around(0.75, 0.01, draw=1), _around(0.75, 0.01, draw=2))
    assert not tie["supported"]


# ---------------------------------------------------------------------- P4, two conjuncts
BETAS = {1.0: 2.0, 2.0: 1.5, 4.0: 1.0, 8.0: 0.8, 16.0: 0.6}


def test_p4_needs_both_the_bound_and_the_trend():
    falling = {1.0: [0.9, 0.95], 2.0: [0.7, 0.72], 4.0: [0.5, 0.52],
               8.0: [0.3, 0.31], 16.0: [0.2, 0.21]}
    r = p4_softnash_bound_and_trend(falling, BETAS)
    assert r["supported"] and r["below_bound_at_every_beta"] and r["spearman_rho"] < 0


def test_p4_fails_when_one_beta_breaches_its_own_bound():
    """"below bound at EVERY beta" -- one breach is enough, and the trend can still be perfect."""
    one_bad = {1.0: [2.5, 2.6], 2.0: [0.7, 0.72], 4.0: [0.5, 0.52],
               8.0: [0.3, 0.31], 16.0: [0.2, 0.21]}
    r = p4_softnash_bound_and_trend(one_bad, BETAS)
    assert not r["supported"]
    assert not r["below_bound_at_every_beta"]
    assert r["falls_with_beta"], "the trend half is still met and must still be reported"
    assert r["per_beta"]["1.0"]["below_bound"] is False


def test_p4_fails_when_nashconv_does_not_fall_with_beta():
    # rising, but every value still under its own bound (2.0, 1.5, 1.0, 0.8, 0.6), so the trend
    # is the only conjunct that fails -- which is what this test is for
    flat = {1.0: [0.10, 0.11], 2.0: [0.20, 0.21], 4.0: [0.30, 0.31],
            8.0: [0.40, 0.41], 16.0: [0.50, 0.51]}
    r = p4_softnash_bound_and_trend(flat, BETAS)
    assert not r["supported"] and not r["falls_with_beta"] and r["below_bound_at_every_beta"]


def test_p4_refuses_too_few_betas_to_call_a_trend():
    with pytest.raises(ValueError, match="not a trend"):
        p4_softnash_bound_and_trend({1.0: [0.9], 2.0: [0.7]}, {1.0: 2.0, 2.0: 1.5})


def test_p4_refuses_a_beta_with_no_bound():
    with pytest.raises(ValueError, match="no bound"):
        p4_softnash_bound_and_trend({1.0: [0.9], 2.0: [0.7], 4.0: [0.5]}, {1.0: 2.0, 2.0: 1.5})


# ------------------------------------------------------------------------------------ P5
def test_p5_needs_disjoint_cis_and_the_right_direction():
    assert p5_cost_slope_in_n([0.10, 0.08, 0.12], [0.40, 0.35, 0.45])["supported"]
    touching = p5_cost_slope_in_n([0.10, 0.08, 0.30], [0.40, 0.25, 0.45])
    assert not touching["supported"] and not touching["cis_disjoint"]


def test_p5_is_not_satisfied_by_lf_gfn_being_disjointly_worse():
    """Non-overlap alone would be met by LF-GFN scaling WORSE, which is the opposite prediction."""
    r = p5_cost_slope_in_n([0.40, 0.35, 0.45], [0.10, 0.08, 0.12])
    assert not r["supported"] and r["cis_disjoint"] and not r["lf_gfn_slope_lower"]


def test_p5_refuses_a_point_estimate_outside_its_own_interval():
    with pytest.raises(ValueError, match="outside its CI"):
        p5_cost_slope_in_n([0.50, 0.08, 0.12], [0.40, 0.35, 0.45])


# ------------------------------------------------------------------------------- P6 and P7
def test_p6_and_p7_need_a_positive_difference():
    for rule in (p6_variance_aware_reward, p7_cem_mean_vs_best_elite):
        win = rule(_around(0.80, 0.01), _around(0.60, 0.01))
        assert win["supported"] and win["ci"][0] > 0, rule.__name__
        lose = rule(_around(0.60, 0.01), _around(0.80, 0.01))
        assert not lose["supported"], rule.__name__
        tie = rule(_around(0.70, 0.01, draw=1), _around(0.70, 0.01, draw=2))
        assert not tie["supported"], rule.__name__


# ------------------------------------------------------------------- shapes, seeds, emptiness
@pytest.mark.parametrize("rule", [p1_cost_parity, p3_interaction_latent_probes,
                                  p6_variance_aware_reward, p7_cem_mean_vs_best_elite])
def test_every_paired_rule_refuses_mismatched_seeds(rule):
    """The protocol's comparisons are paired over seeds 0-9. Silently truncating or broadcasting
    would compare one method's seed 3 with another's seed 7."""
    args = ([0.8] * 10, [0.8] * 7)
    kwargs = {"step_time_lf_gfn": 0.01, "step_time_lf_cem": 0.2} if rule is p1_cost_parity else {}
    with pytest.raises(ValueError, match="same seeds"):
        rule(*args, **kwargs)


@pytest.mark.parametrize("rule", [p1_cost_parity, p3_interaction_latent_probes,
                                  p6_variance_aware_reward, p7_cem_mean_vs_best_elite])
def test_no_rule_treats_an_empty_experiment_as_unsupported(rule):
    """The whole point. An experiment that has not run is not a method that failed."""
    kwargs = {"step_time_lf_gfn": 0.01, "step_time_lf_cem": 0.2} if rule is p1_cost_parity else {}
    with pytest.raises(ValueError, match="no seeds"):
        rule([], [], **kwargs)


def test_a_non_finite_score_is_refused_rather_than_bootstrapped():
    with pytest.raises(ValueError, match="non-finite"):
        p6_variance_aware_reward([0.8, float("nan")] * 5, [0.7] * 10)


# ------------------------------------------------------------------------------ the table
def test_the_verdict_table_keeps_not_run_apart_from_unsupported():
    unsupported = p6_variance_aware_reward(_around(0.60, 0.01), _around(0.80, 0.01))
    table = verdict_table({"P6": unsupported})
    assert table["P6"]["supported"] is False and table["P6"]["evaluated"] is True
    assert table["P1"]["supported"] is None and table["P1"]["evaluated"] is False, (
        "a prediction whose experiment has not run must not read as unsupported")
    assert table["_summary"] == {"n_predictions": 7, "n_evaluated": 1, "n_supported": 0}


def test_the_verdict_table_covers_exactly_the_seven_registered_predictions():
    table = verdict_table({})
    assert sorted(k for k in table if k != "_summary") == ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
    assert {pid: e for pid, (e, _) in RULES.items()} == {
        "P1": "Main-1", "P2": "Main-2", "P3": "E1", "P4": "E5",
        "P5": "E6", "P6": "E7", "P7": "E9"}, "the mapping in docs/EXPERIMENTS.md disagrees"


def test_an_unregistered_prediction_cannot_be_added_after_the_fact():
    with pytest.raises(ValueError, match="not pre-registered"):
        verdict_table({"P8": {"supported": True}})

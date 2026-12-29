"""Instruction 107 §2's ceiling and §4's decision rule, tested before the measurement runs.

The rule was fixed before any of this instruction's numbers existed, so these tests assert what it
does on constructed inputs: that the ceiling is the square root and not the raw agreement, that a
negative agreement does not become a negative ceiling, that the chance line for the fraction-beaten
quantity is 0.5 by construction, and that none of §4's outer readings can be returned by an
interval that does not exclude the other end.
"""

import math

import pytest

from latentflow.eval.rank_ceiling import (
    CASE_MIDDLE,
    CASE_NEAR_CEILING,
    CASE_NEAR_ZERO,
    attenuation_ceiling,
    ceiling_report,
    decide_case,
    fraction_beaten,
)

# VERIFY's simulation at exactly this instruction's shape -- 32 candidates, Spearman, 4,000 worlds.
# rho_xx, the sqrt the instruction prints, and what a PERFECT ranker actually scored.
SIMULATED = [(0.895, 0.946, 0.942), (0.700, 0.837, 0.828), (0.468, 0.684, 0.675),
             (0.287, 0.536, 0.522), (0.127, 0.356, 0.343)]


@pytest.mark.parametrize("rho_xx,printed_sqrt,_perfect", SIMULATED)
def test_the_ceiling_is_the_square_root_of_the_two_execution_agreement(
        rho_xx, printed_sqrt, _perfect):
    assert attenuation_ceiling(rho_xx) == pytest.approx(printed_sqrt, abs=5e-4)


def test_the_square_root_slightly_overstates_the_ceiling_which_is_the_safe_direction():
    """Measured against the simulation, and the direction matters for how the ratio reads.

    A perfect ranker scored *below* sqrt(rho_xx) at every one of the five simulated points. So
    sqrt(rho_xx) is a mild OVER-estimate of what is achievable, and the bounded ratio
    rho_obs / sqrt(rho_xx) therefore mildly UNDER-states how much of the available ordering a model
    captured. That is the conservative direction -- it cannot manufacture a "close to the ceiling"
    reading -- and it is the concrete content of §2's warning that the relation is exact for
    additive noise and only approximate for a rank correlation.

    **The gap is not monotone in rho_xx and this test does not claim it is.** It runs 0.004, 0.009,
    0.009, 0.014, 0.013 as the agreement falls from 0.895 to 0.127 -- broadly growing, with the last
    point smaller than the one before it. An earlier version of this test asserted a monotone widening
    and failed on exactly that point. Asserting positivity and a bound is what the five figures
    support; asserting a trend would have been reading a shape into five numbers.
    """
    gaps = [printed - perfect for _xx, printed, perfect in SIMULATED]
    assert all(g > 0 for g in gaps), gaps                   # sqrt is above, at every point
    assert max(gaps) < 0.02, gaps                           # and never by much
    assert gaps[-1] > gaps[0], gaps                         # larger at low agreement than at high


def test_a_negative_agreement_is_not_a_negative_ceiling():
    assert attenuation_ceiling(-0.05) == 0.0
    assert attenuation_ceiling(0.0) == 0.0
    # and the raw value survives into the report rather than being dropped
    r = ceiling_report(rho_obs=0.1, rho_xx=-0.05)
    assert r["rho_xx"] == -0.05
    assert math.isnan(r["ratio_of_available_ordering"])


def test_the_corrected_example_from_the_instruction_inverts_the_original_reading():
    """rho_obs 0.30 against rho_xx 0.35: about half the available ordering, not 86 % of it."""
    r = ceiling_report(rho_obs=0.30, rho_xx=0.35)
    assert r["ceiling_sqrt_rho_xx"] == pytest.approx(0.5916, abs=5e-4)
    assert r["ratio_of_available_ordering"] == pytest.approx(0.507, abs=2e-3)
    assert r["ratio_of_available_ordering"] < 0.86        # the error this correction fixed


def test_the_ratio_is_bounded_at_one():
    r = ceiling_report(rho_obs=0.9, rho_xx=0.35)
    assert r["ratio_of_available_ordering"] == 1.0
    assert r["ratio_is_bounded_at_one"] is True


@pytest.mark.parametrize("rank,n,expected", [(0, 32, 1.0), (31, 32, 0.0), (15, 32, 16 / 31)])
def test_the_fraction_beaten_puts_the_chance_line_at_a_half(rank, n, expected):
    assert fraction_beaten(rank, n) == pytest.approx(expected)


def test_the_fraction_beaten_averages_to_a_half_over_a_uniform_pick():
    """The chance line, stated as what it is: an expectation over picks, not a value at one pick.

    A model with no information picks a rank uniformly from 0 .. n-1, and the MEAN of
    `fraction_beaten` over those n ranks is exactly 0.5. An earlier version of this test instead
    passed the expected rank (n-1)/2 = 15.5 straight into the function and expected 0.5; it got
    0.516, because `fraction_beaten` takes an integer rank -- a real record's rank is an integer --
    and the cast truncates 15.5 to 15. The chance line holds in expectation over the draw, which is
    the thing written, and averaging over the draw is how to assert it.
    """
    n = 32
    mean = sum(fraction_beaten(r, n) for r in range(n)) / n
    assert mean == pytest.approx(0.5)


def test_the_instructions_own_underpowered_example_is_the_middle_reading():
    """rho_obs = 0.30 at n = 32, whose interval contains both zero and the ceiling of 0.59.

    This is the case §4 was rewritten for: on point estimates alone it would satisfy *near zero*
    and *close to the ceiling* at once and the reader would choose.
    """
    out = decide_case(ci_low=-0.076, ci_high=0.601, ceiling=0.5916)
    assert out["case"] == CASE_MIDDLE
    assert out["contains_zero"] and out["contains_ceiling"]
    assert "BOTH" in out["why"]


@pytest.mark.parametrize("lo,hi,ceiling,case", [
    (-0.08, 0.12, 0.59, CASE_NEAR_ZERO),         # contains zero, excludes the ceiling
    (0.44, 0.70, 0.59, CASE_NEAR_CEILING),       # contains the ceiling, excludes zero
    (0.10, 0.30, 0.59, CASE_MIDDLE),             # excludes both -- still the middle
    (-0.20, 0.80, 0.59, CASE_MIDDLE),            # contains both -- underpowered
])
def test_each_of_the_three_readings_needs_its_own_exclusion(lo, hi, ceiling, case):
    assert decide_case(lo, hi, ceiling)["case"] == case


def test_no_reading_licenses_a_claim_about_the_method():
    for lo, hi in [(-0.08, 0.12), (0.44, 0.70), (0.10, 0.30)]:
        assert decide_case(lo, hi, 0.59)["licenses_method_claim"] is False


def test_an_inverted_interval_is_refused_rather_than_silently_sorted():
    with pytest.raises(ValueError, match="inverted"):
        decide_case(0.6, 0.2, 0.59)

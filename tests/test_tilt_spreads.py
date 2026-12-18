"""VERIFY report 053 note 1: E3 must be able to tell a swamped prior from an absent one.

Every demonstration on PR #46 that the tilt is not inert ran at `beta = 1` with `beta0` in {4, 8},
a ratio of 4 to 8. D-69 sets E3's ratio to **1/32 and 1/16** -- 64x to 128x smaller -- and at
`beta = 16` VERIFY found that `beta0 = 0.5` already returns the `beta0 = 0` plan on a prior built
to fight the reward. Half of E3's pre-registered axis can therefore be inert *at its own settings*.

Instruction 031 section 3(c) is explicit that this is a result and not a bug: "If every beta0 in the
grid turns out to be swamped at beta = 16, that is E3's result and it is reported as one; it is not
a reason to retune beta." What it must not be is **invisible** -- three near-identical columns read
as "the prior does not matter" rather than "the prior was swamped", and report 045 section 5's
ValueError cannot separate them because in E3 the prior IS present and IS loaded.

So the two terms of `beta * log R_hat + beta0 * sum_k log P0` are measured per scoring call. These
tests pin that the measurement exists, that it says the right thing at E3's own settings, and that
turning it on cannot change a single score.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from latentflow.priors.tilted import (
    new_spread_record,
    tilt_spread_metrics,
    tilted_log_reward_fn,
)

BETA = 16.0          # D-69
N_ACTIONS, HORIZON, K = 6, 3, 64


def _fixture(seed: int = 0):
    """A reward with real spread, and a prior concentrated on one action."""
    rng = np.random.default_rng(seed)
    plans = rng.integers(0, N_ACTIONS, (K, HORIZON))
    log_r = torch.as_tensor(rng.normal(0.0, 1.0, K), dtype=torch.float64)
    p0 = np.full(N_ACTIONS, 0.02)
    p0[0] = 1.0 - p0[1:].sum()
    return plans, log_r, np.log(p0)


def _measure(beta: float, beta0: float, seed: int = 0) -> dict:
    plans, log_r, log_p0 = _fixture(seed)
    rec = new_spread_record()
    scorer = tilted_log_reward_fn(lambda p: log_r, beta=beta, log_p0=log_p0,
                                  beta0=beta0, record=rec)
    scorer(plans)
    return tilt_spread_metrics(rec, beta=beta, beta0=beta0)


# ------------------------------------------------------- 1. the measurement exists and is complete

def test_a_scoring_call_records_both_terms():
    m = _measure(BETA, 0.5)
    for key in ("tilt_reward_term_std", "tilt_reward_term_range",
                "tilt_prior_term_std", "tilt_prior_term_range",
                "tilt_prior_share", "tilt_beta0_over_beta", "tilt_calls"):
        assert key in m, f"{key} missing from the per-run summary"
    assert m["tilt_calls"] == 1


@pytest.mark.parametrize("beta0", [0.0, 0.5, 1.0])
def test_every_column_of_e3_s_grid_carries_the_same_fields(beta0):
    """A reader comparing the three columns must not be comparing against a missing number.

    The `beta0 = 0` column short-circuits before the prior is indexed -- that is what keeps a
    no-prior run bit-identical -- so its prior term is zero for every candidate. Zero, not absent.
    """
    m = _measure(BETA, beta0)
    assert m["tilt_calls"] == 1
    assert np.isfinite(m["tilt_reward_term_range"])
    assert np.isfinite(m["tilt_prior_term_range"])
    assert np.isfinite(m["tilt_prior_share"])
    if beta0 == 0.0:
        assert m["tilt_prior_term_range"] == pytest.approx(0.0)
        assert m["tilt_prior_term_std"] == pytest.approx(0.0)
    else:
        assert m["tilt_prior_term_range"] > 0.0, (
            "a non-zero beta0 with a non-uniform prior must give the prior term some spread")


# ------------------------------------------------------- 2. it says the right thing at E3's beta

def test_the_prior_is_swamped_at_d69_s_beta_and_is_not_at_beta_one():
    """The 64x-128x gap VERIFY described, as a number rather than as an argument."""
    at_16 = _measure(BETA, 0.5)
    at_1 = _measure(1.0, 0.5)
    # The prior term is identical in both -- beta0 is the same -- so the whole difference is the
    # reward term's scale, which is exactly VERIFY's point.
    assert at_16["tilt_prior_term_range"] == pytest.approx(at_1["tilt_prior_term_range"])
    assert at_16["tilt_reward_term_range"] == pytest.approx(16.0 * at_1["tilt_reward_term_range"])
    assert at_16["tilt_prior_share"] < 0.10, (
        f"at beta=16 the prior should be swamped, share was {at_16['tilt_prior_share']}")
    assert at_1["tilt_prior_share"] > 0.25, (
        f"at beta=1 the prior should be a real contest, share was {at_1['tilt_prior_share']}")


def test_the_recorded_ratio_is_beta0_over_beta_not_beta0():
    """The quantity the table's label hides: "beta0 = 1" at beta = 16 is a weight of 1/16."""
    assert _measure(BETA, 1.0)["tilt_beta0_over_beta"] == pytest.approx(1.0 / 16.0)
    assert _measure(BETA, 0.5)["tilt_beta0_over_beta"] == pytest.approx(0.5 / 16.0)
    assert _measure(1.0, 1.0)["tilt_beta0_over_beta"] == pytest.approx(1.0)


def test_a_stronger_prior_raises_its_share_monotonically():
    shares = [_measure(BETA, b0)["tilt_prior_share"] for b0 in (0.0, 0.5, 1.0)]
    assert shares == sorted(shares), f"share should rise with beta0, got {shares}"
    assert shares[0] == pytest.approx(0.0)


# ------------------------------------------------------- 3. recording cannot change a score

def test_recording_does_not_change_a_single_score():
    """The record is written to and never read, so it must be inert on the returned values."""
    plans, log_r, log_p0 = _fixture()
    for beta0 in (0.0, 0.5, 1.0):
        plain = tilted_log_reward_fn(lambda p: log_r, beta=BETA, log_p0=log_p0, beta0=beta0)
        noted = tilted_log_reward_fn(lambda p: log_r, beta=BETA, log_p0=log_p0, beta0=beta0,
                                     record=new_spread_record())
        assert torch.equal(plain(plans), noted(plans)), f"recording moved a score at beta0={beta0}"


def test_a_run_that_scored_nothing_still_reports_the_ratio():
    """An empty record is a run that never scored, not a run whose prior had no effect."""
    m = tilt_spread_metrics(new_spread_record(), beta=BETA, beta0=0.5)
    assert m["tilt_calls"] == 0
    assert m["tilt_beta0_over_beta"] == pytest.approx(0.5 / 16.0)
    assert "tilt_prior_share" not in m, (
        "a share computed from no calls would be a number standing for no measurement")


def test_many_calls_are_averaged_not_overwritten():
    plans, log_r, log_p0 = _fixture()
    rec = new_spread_record()
    scorer = tilted_log_reward_fn(lambda p: log_r, beta=BETA, log_p0=log_p0, beta0=0.5, record=rec)
    for _ in range(5):
        scorer(plans)
    m = tilt_spread_metrics(rec, beta=BETA, beta0=0.5)
    assert m["tilt_calls"] == 5
    one = _measure(BETA, 0.5)
    assert m["tilt_prior_term_range"] == pytest.approx(one["tilt_prior_term_range"])


def test_a_single_candidate_has_no_spread_rather_than_a_nan():
    rec = new_spread_record()
    log_r = torch.tensor([1.0], dtype=torch.float64)
    p0 = np.log(np.full(N_ACTIONS, 1.0 / N_ACTIONS))
    scorer = tilted_log_reward_fn(lambda p: log_r, beta=BETA, log_p0=p0, beta0=0.5, record=rec)
    scorer(np.zeros((1, HORIZON), dtype=int))
    m = tilt_spread_metrics(rec, beta=BETA, beta0=0.5)
    assert m["tilt_reward_term_range"] == pytest.approx(0.0)
    assert m["tilt_prior_term_std"] == pytest.approx(0.0)
    assert np.isnan(m["tilt_prior_share"]), (
        "both ranges zero is a degenerate scorer, which must not read as a swamped prior")

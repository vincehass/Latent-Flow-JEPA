"""ESC-014 §1 item 2: the ranking-fidelity statistics.

The hand-rolled Spearman is checked against SciPy's, including ties, because a rank correlation
written by hand is exactly the kind of thing that is quietly wrong on the tied case and right
everywhere else. SciPy is a test-time dependency here only; the runtime path does not import it.
"""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.eval.rank_fidelity import (
    episode_rank_fidelity,
    spearman,
    summarise_rank_fidelity,
)


# ------------------------------------------------------------------------------------- spearman
@pytest.mark.parametrize("seed", range(8))
def test_spearman_agrees_with_scipy_on_continuous_data(seed):
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=64), rng.normal(size=64)
    assert spearman(a, b) == pytest.approx(scipy_stats.spearmanr(a, b).statistic, abs=1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_spearman_agrees_with_scipy_when_there_are_ties(seed):
    """The case a hand-rolled rank correlation gets wrong: equal values need their average rank."""
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 4, size=40).astype(float)      # many ties by construction
    b = rng.integers(0, 3, size=40).astype(float)
    assert spearman(a, b) == pytest.approx(scipy_stats.spearmanr(a, b).statistic, abs=1e-12)


def test_spearman_is_one_on_a_monotone_rescaling_and_minus_one_when_reversed():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spearman(x, 3.0 * x + 7.0) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)
    assert spearman(x, np.exp(x)) == pytest.approx(1.0), "rank correlation ignores the curve"


def test_an_all_tied_side_is_nan_and_not_zero():
    """"This episode cannot distinguish anything" must not read as "no relationship"."""
    assert np.isnan(spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))


def test_spearman_refuses_mismatched_lengths_and_single_points():
    with pytest.raises(ValueError, match="equal lengths"):
        spearman([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="fewer than two"):
        spearman([1.0], [1.0])


# ------------------------------------------------------------------------- per-episode fidelity
def test_a_perfect_model_has_rho_one_and_no_regret():
    true = np.array([-10.0, -5.0, -1.0, -20.0])
    got = episode_rank_fidelity(predicted_log_r=true, true_log_r=true)
    assert got["spearman"] == pytest.approx(1.0)
    assert got["top1_regret"] == 0.0
    assert got["top1_true_rank"] == 0
    assert got["top1_regret_fraction_of_spread"] == 0.0


def test_an_exactly_inverted_model_picks_the_worst_plan():
    true = np.array([-10.0, -5.0, -1.0, -20.0])
    got = episode_rank_fidelity(predicted_log_r=-true, true_log_r=true)
    assert got["spearman"] == pytest.approx(-1.0)
    assert got["top1_true_rank"] == 3, "it chose the worst of the four"
    assert got["top1_regret"] == pytest.approx(19.0)       # best -1 against chosen -20
    assert got["top1_regret_fraction_of_spread"] == pytest.approx(1.0)


def test_the_per_gene_division_changes_neither_statistic():
    """D-39's division is a positive constant, so it cannot move a rank or an argmax."""
    rng = np.random.default_rng(0)
    pred, true = rng.normal(size=32), rng.normal(size=32)
    a = episode_rank_fidelity(pred, true)
    b = episode_rank_fidelity(pred / 500.0, true)
    assert a["spearman"] == pytest.approx(b["spearman"])
    assert a["top1_regret"] == pytest.approx(b["top1_regret"])


def test_a_positively_correlated_model_can_still_pick_the_worst_plan():
    """Why both statistics are reported: they come apart, and the planners execute the argmax.

    Here the model orders seven of the eight plans exactly right -- rho = +1/3 over the field --
    and puts the single catastrophic plan first, so its regret is the whole 99-nat spread. Reading
    the correlation alone would call this model informative; reading the regret alone would call it
    useless. Both are true of it, which is why `tab:grn` depends on the regret and ESC-014's
    question "does the ranking carry information" depends on the correlation.
    """
    true = np.array([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -100.0])
    pred = np.array([-1.1, -2.1, -3.1, -4.1, -5.1, -6.1, -7.1, -0.5])
    got = episode_rank_fidelity(pred, true)
    assert got["spearman"] == pytest.approx(1.0 / 3.0, abs=1e-9), "positively correlated"
    assert got["top1_true_rank"] == 7, "and yet it chose the worst of the eight"
    assert got["top1_regret"] == pytest.approx(99.0)
    assert got["top1_regret_fraction_of_spread"] == pytest.approx(1.0)


def test_rank_fidelity_refuses_a_mismatched_field():
    with pytest.raises(ValueError, match="predictions for"):
        episode_rank_fidelity([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="fewer than two"):
        episode_rank_fidelity([1.0], [1.0])


# -------------------------------------------------------------------------------- the summary
def _episodes(rhos, regrets, ranks, n_plans=256):
    return [{"spearman": r, "top1_regret": g, "top1_regret_fraction_of_spread": 0.5,
             "top1_true_rank": k, "n_plans": n_plans}
            for r, g, k in zip(rhos, regrets, ranks)]


def test_the_summary_keeps_undefined_episodes_visible():
    """An episode whose field is all tied must not vanish into a smaller denominator."""
    got = summarise_rank_fidelity(_episodes([0.5, float("nan"), 0.1], [1.0, 2.0, 3.0], [1, 2, 3]))
    assert got["n_episodes"] == 3
    assert got["n_episodes_undefined_spearman"] == 1
    assert got["spearman_mean"] == pytest.approx(0.3)


def test_the_summary_reports_a_chance_line_for_the_chosen_plans_rank():
    """"top-1 rank 127" means nothing without "random choice averages 127.5"."""
    got = summarise_rank_fidelity(_episodes([0.0] * 4, [1.0] * 4, [127, 128, 127, 128]))
    assert got["top1_true_rank_under_random_choice"] == pytest.approx(127.5)
    assert got["top1_true_rank_mean"] == pytest.approx(127.5)
    assert got["top1_true_rank_over_random"] == pytest.approx(1.0), (
        "a model that is exactly chance should read as 1.0")


def test_a_model_that_beats_chance_reads_below_one():
    got = summarise_rank_fidelity(_episodes([0.3] * 2, [1.0] * 2, [0, 2]))
    assert got["top1_true_rank_over_random"] < 1.0


def test_the_fraction_of_episodes_that_order_better_than_chance_is_reported():
    got = summarise_rank_fidelity(_episodes([0.4, -0.1, 0.2, -0.3], [1.0] * 4, [1, 2, 3, 4]))
    assert got["fraction_of_episodes_with_positive_spearman"] == pytest.approx(0.5)


def test_the_summary_refuses_an_empty_set():
    with pytest.raises(ValueError, match="no episodes"):
        summarise_rank_fidelity([])

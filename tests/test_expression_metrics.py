"""`expression_metrics`: the field's metrics on a synthetic outcome where the answer is known."""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.eval.episodes import expression_metrics


def outcome(x_T, o_0, x_star):
    return {"x_T": np.asarray(x_T, dtype=np.float32),
            "o_0": np.asarray(o_0, dtype=np.float32),
            "x_star": np.asarray(x_star, dtype=np.float32)}


def test_a_perfect_prediction_scores_zero_mae_and_full_overlap():
    g = 50
    o0 = np.zeros((3, g)); xs = np.zeros(g); xs[:5] = 3.0
    m = expression_metrics(outcome(np.tile(xs, (3, 1)), o0, xs), k=5)
    assert m["mae"] == pytest.approx(0.0, abs=1e-6)
    assert m["de_top5_overlap_mean"] == pytest.approx(1.0)
    assert m["delta_pearson_mean"] == pytest.approx(1.0, abs=1e-6)


def test_doing_nothing_scores_the_start_distance_and_no_overlap():
    """The floor: predicting the control exactly. MAE must equal mae_start, overlap must not be 1.

    Without the second assertion this passes for a metric that cannot discriminate at all.
    """
    g = 50
    o0 = np.zeros((3, g)); xs = np.zeros(g); xs[:5] = 3.0
    m = expression_metrics(outcome(o0, o0, xs), k=5)
    assert m["mae"] == pytest.approx(m["mae_start"], abs=1e-6)
    assert m["de_top5_overlap_mean"] < 1.0
    assert np.isnan(m["delta_pearson_mean"]), "a zero delta has no correlation defined"


def test_the_overlap_sees_the_right_genes_and_not_merely_the_right_count():
    """A prediction that moves five WRONG genes by the right amount scores 0 overlap, not 1."""
    g = 50
    o0 = np.zeros((2, g)); xs = np.zeros(g); xs[:5] = 3.0
    wrong = np.zeros((2, g)); wrong[:, 40:45] = 3.0
    m = expression_metrics(outcome(wrong, o0, xs), k=5)
    assert m["de_top5_overlap_mean"] == pytest.approx(0.0)
    # and the positive control in the same test, or a zero could be the instrument
    right = np.tile(xs, (2, 1))
    assert expression_metrics(outcome(right, o0, xs), k=5)["de_top5_overlap_mean"] == 1.0


def test_the_delta_is_scored_and_not_the_absolute_profile():
    """Two predictions equal in MAE can differ completely in what the perturbation did.

    This is why the field scores the delta: the metric must separate them.
    """
    g = 20
    o0 = np.zeros((1, g)); o0[0, :] = 1.0
    xs = o0[0].copy(); xs[:3] += 2.0
    up = np.tile(o0, (1, 1)); up[0, :3] += 2.0
    down = np.tile(o0, (1, 1)); down[0, :3] -= 2.0
    m_up = expression_metrics(outcome(up, o0, xs), k=3)
    m_dn = expression_metrics(outcome(down, o0, xs), k=3)
    assert m_up["delta_pearson_mean"] == pytest.approx(1.0, abs=1e-6)
    assert m_dn["delta_pearson_mean"] == pytest.approx(-1.0, abs=1e-6)
    assert m_dn["de_top3_overlap_mean"] == pytest.approx(1.0), (
        "the overlap is by magnitude, so it cannot see the sign -- which is exactly why the "
        "correlation must travel with it")


def test_k_is_clamped_to_the_gene_count_but_the_KEY_keeps_the_requested_k():
    """Clamping the VALUE is right; clamping the key's spelling was not.

    This test used to assert `de_top4_overlap_mean` on a four-gene arm, which is the behaviour
    VERIFY report 171 asked to change and was right to: a table column keyed on the 500-gene
    spelling then reads a smaller arm as **absent rather than renamed**, printing a \TBD where a
    number exists. The key now carries the requested k and `de_k` carries the effective one, so
    comparing two arms means reading `de_k` and never the key.
    """
    g = 4
    o0 = np.zeros((1, g)); xs = np.arange(g, dtype=float)
    m = expression_metrics(outcome(np.tile(xs, (1, 1)), o0, xs), k=20)
    assert m["de_k"] == g, "the value must still be clamped, or top_k overruns the gene count"
    assert m["de_k_requested"] == 20
    assert "de_top20_overlap_mean" in m, "the key must keep the requested k"
    assert "de_top4_overlap_mean" not in m, (
        "both spellings present would be worse than either: a table would read whichever it "
        "happened to ask for and two arms could answer under different keys")
    assert m["de_chance_level"] == g / g, (
        "the chance level must use the EFFECTIVE k: drawing 4 of 4 genes hits all of them")


def test_a_prediction_that_moves_nothing_cannot_score_full_overlap():
    """The defect this metric shipped with, pinned.

    An all-zero predicted delta made a stable argsort return genes 0..k-1, which scored FULL
    overlap whenever the true DE genes were the lowest-indexed -- true of every synthetic fixture
    and of any real dataset with sorted gene names. A degenerate prediction must not look perfect.
    """
    g = 50
    o0 = np.zeros((4, g))
    for first in (0, 7, 45):                       # including the case that used to pass
        xs = np.zeros(g); xs[first:first + 5] = 3.0
        m = expression_metrics(outcome(o0, o0, xs), k=5)
        assert m["de_top5_overlap_mean"] == pytest.approx(0.0), (
            f"a prediction that moves nothing scored {m['de_top5_overlap_mean']} with the true DE "
            f"genes at {first}..{first + 4}")


def test_ties_among_real_movements_are_still_resolved_deterministically():
    """The fix must not make the metric random: two identical runs agree exactly."""
    rng = np.random.default_rng(0)
    g = 30
    o0 = rng.standard_normal((5, g))
    x_T = o0 + rng.standard_normal((5, g))
    xs = o0[0] + rng.standard_normal(g)
    a = expression_metrics(outcome(x_T, o0, xs), k=5)
    b = expression_metrics(outcome(x_T, o0, xs), k=5)
    assert a == b


def test_the_chance_level_is_reported_and_is_what_random_genes_achieve():
    """k/n, and a sampled check that random predictions really do land there.

    The overlap is uninterpretable without it: 0.05 looks like a small positive result until you
    know that drawing at random scores 0.04.
    """
    g, k = 500, 20
    rng = np.random.default_rng(0)
    o0 = np.zeros((200, g))
    xs = np.zeros(g); xs[rng.choice(g, k, replace=False)] = 5.0
    x_T = rng.standard_normal((200, g))          # predictions unrelated to the truth
    m = expression_metrics(outcome(x_T, o0, xs), k=k)
    assert m["de_chance_level"] == pytest.approx(k / g)
    assert m[f"de_top{k}_overlap_mean"] == pytest.approx(k / g, abs=0.02), (
        "unrelated predictions must land at the stated chance level, or the level is wrong")

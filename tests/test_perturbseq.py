"""Item M3.5: the Perturb-seq dataset object, the prediction splits, the bio metrics.

Every test here runs on a SYNTHETIC `Norman2019` built in-process. Nothing reads
`data/processed/norman2019.npz`: the real matrix is 1.1 GB of raw input away, is git-ignored, and is
not on a CI machine, so a suite that needed it would be a suite that silently stopped running.

What a synthetic dataset cannot check is whether the preprocessing produced the right matrix; that
is `tests/test_preprocess_norman.py` and the measured counts in the build report. What it can check
is every rule that the appendix states about what happens *to* the matrix, and those are the rules
that decide numbers.

MAE, PDS and `pseudobulk` are imported from `latentflow.eval.metrics`, which is where they are
defined -- with every other metric -- rather than from the dataset module that uses them.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from latentflow.envs.perturbseq import (
    CONTROL,
    HVG_COUNT,
    MIN_COUNTS_PER_CELL,
    N_PREDICTION_SPLITS,
    NORMALISE_TOTAL,
    STRATA,
    Norman2019,
    PlanningTask,
    load_norman2019,
    n_candidate_plans,
    perturbation_mean_baseline,
    prediction_splits,
    stratify,
)
from latentflow.eval.metrics import (
    mae_pseudobulk,
    perturbation_discrimination_score,
    pseudobulk,
    shift_cosine,
)

# --------------------------------------------------------------------------------------------
# a synthetic dataset
# --------------------------------------------------------------------------------------------

GENES = ("g0", "g1", "g2", "g3")
PERTURBED = ("A", "B", "C", "D")


def make_data(n_per_condition: int = 5, seed: int = 0) -> Norman2019:
    """Controls, four singles, and five doubles, with a distinct mean profile per condition."""
    rng = np.random.default_rng(seed)
    conditions: list[tuple[str, ...]] = [
        (),
        ("A",), ("B",), ("C",), ("D",),
        ("A", "B"), ("A", "C"), ("B", "C"), ("B", "D"), ("C", "D"),
    ]
    rows, labels = [], []
    for k, c in enumerate(conditions):
        mean = np.full(len(GENES), float(k), dtype=np.float64)
        n = n_per_condition
        rows.append(rng.normal(mean, 0.01, size=(n, len(GENES))))
        labels.extend([c] * n)
    return Norman2019(
        expression=np.concatenate(rows).astype(np.float32),
        perturbations=tuple(labels),
        genes=GENES,
        perturbed_genes=PERTURBED,
        provenance={"synthetic": True},
    )


# --------------------------------------------------------------------------------------------
# the dataset object
# --------------------------------------------------------------------------------------------


def test_the_appendix_constants_are_what_the_appendix_says():
    assert MIN_COUNTS_PER_CELL == 1000
    assert NORMALISE_TOTAL == 10_000.0
    assert HVG_COUNT == 5000
    assert N_PREDICTION_SPLITS == 5
    assert STRATA == ("both_singles_seen", "one_single_seen", "neither_single_seen")


def test_shape_disagreements_are_refused_rather_than_broadcast():
    x = np.zeros((4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="3 perturbation labels for 4 cells"):
        Norman2019(x, ((), (), ()), ("a", "b", "c"), ("A",), {})
    with pytest.raises(ValueError, match="2 gene names for 3 columns"):
        Norman2019(x, ((), (), (), ()), ("a", "b"), ("A",), {})


def test_a_control_cell_is_the_empty_set_and_not_a_condition():
    d = make_data()
    assert d.control_mask().sum() == 5
    assert () not in d.conditions()
    # and the control population is still reachable, by the same accessor
    assert d.cells_for(()).shape == (5, len(GENES))


def test_conditions_are_sorted_not_insertion_ordered():
    d = make_data()
    assert d.conditions() == sorted(d.conditions())
    assert d.singles() == [("A",), ("B",), ("C",), ("D",)]
    assert len(d.doubles()) == 5


def test_a_condition_is_a_set_so_the_label_order_does_not_matter():
    d = make_data()
    np.testing.assert_array_equal(d.cells_for(("A", "B")), d.cells_for(("B", "A")))


def test_an_unmeasured_condition_raises_and_says_how_little_was_measured():
    d = make_data()
    with pytest.raises(KeyError) as e:
        d.cells_for(("A", "D"))
    msg = str(e.value)
    assert "9 of the 11" in msg, msg          # 9 measured, 1 + 4 + 6 = 11 candidates


def test_n_candidate_plans_counts_the_empty_set_the_singles_and_the_pairs():
    assert n_candidate_plans(0) == 1
    assert n_candidate_plans(1) == 2
    assert n_candidate_plans(4) == 1 + 4 + 6
    # the real thing: 112 perturbed genes
    assert n_candidate_plans(112) == 1 + 112 + (112 * 111) // 2 == 6329


# --------------------------------------------------------------------------------------------
# pseudobulk and the metrics
# --------------------------------------------------------------------------------------------


def test_pseudobulk_averages_after_log_not_before():
    """The order matters and the appendix fixes it: metrics are on log-normalised pseudobulk.

    log1p is concave, so mean(log1p(x)) < log1p(mean(x)) for any spread sample. If `pseudobulk`
    ever started exponentiating, averaging and re-logging, this test is what notices.
    """
    cells = np.array([[0.0, 0.0], [np.log1p(99.0), 4.0]])
    got = pseudobulk(cells)
    np.testing.assert_allclose(got, [np.log1p(99.0) / 2, 2.0])
    # the other order, for contrast, is strictly larger on the spread column
    other = np.log1p(np.mean(np.expm1(cells), axis=0))
    assert other[0] > got[0] + 0.5


def test_mae_is_the_mean_absolute_gene_wise_error_on_pseudobulk():
    true_cells = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    pred = np.array([1.5, 2.0, 1.0])
    assert mae_pseudobulk(pred, true_cells) == pytest.approx((0.5 + 0.0 + 2.0) / 3)


def test_mae_is_zero_exactly_when_the_prediction_is_the_pseudobulk():
    d = make_data()
    cells = d.cells_for(("A", "B"))
    assert mae_pseudobulk(pseudobulk(cells), cells) == pytest.approx(0.0, abs=1e-12)


def test_the_shift_cosine_scores_direction_and_ignores_length():
    """`shift_cosine` is a cosine on the shift, so a 10x-too-small prediction still scores 1."""
    control = np.zeros((3, 4))
    true_cells = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (3, 1))
    exact = pseudobulk(true_cells)
    assert shift_cosine(exact, true_cells, control) == pytest.approx(1.0)
    assert shift_cosine(0.1 * exact, true_cells, control) == pytest.approx(1.0)
    assert shift_cosine(-exact, true_cells, control) == pytest.approx(-1.0)


def test_the_shift_cosine_is_measured_against_control_not_against_the_origin():
    """Two predictions that are close in absolute terms can point opposite ways from control."""
    control = np.tile(np.array([10.0, 10.0]), (3, 1))
    true_cells = np.tile(np.array([11.0, 10.0]), (3, 1))     # shift (+1, 0)
    assert shift_cosine(np.array([12.0, 10.0]), true_cells, control) == \
        pytest.approx(1.0)
    assert shift_cosine(np.array([9.0, 10.0]), true_cells, control) == \
        pytest.approx(-1.0)
    # against the origin these three profiles would all be nearly parallel
    assert np.dot([12.0, 10.0], [11.0, 10.0]) > 0 and np.dot([9.0, 10.0], [11.0, 10.0]) > 0


def test_a_zero_shift_cosine_is_zero_and_not_nan():
    """A cosine with a zero vector is undefined; a NaN here would poison an IQM over seeds."""
    control = np.ones((2, 3))
    true_cells = np.ones((2, 3))                 # the perturbation did nothing
    got = shift_cosine(np.ones(3), true_cells, control)
    assert got == 0.0 and not np.isnan(got)


# --------------------------------------------------------------------------------------------
# the mean baseline
# --------------------------------------------------------------------------------------------


def test_the_mean_baseline_weights_conditions_equally_not_cells():
    """A condition with 100x the cells must not get 100x the vote.

    Built so the two answers differ by a lot: condition `A` has 100 cells at 0 and condition `B` has
    1 cell at 10. Per condition the baseline is 5; per cell it would be 0.099.
    """
    x = np.concatenate([np.zeros((100, 2)), np.full((1, 2), 10.0)]).astype(np.float32)
    labels = tuple([("A",)] * 100 + [("B",)])
    d = Norman2019(x, labels, ("g0", "g1"), ("A", "B"), {})
    got = perturbation_mean_baseline(d, [("A",), ("B",)])
    np.testing.assert_allclose(got, [5.0, 5.0], atol=1e-6)
    per_cell = x.mean(axis=0)
    assert abs(per_cell[0] - 5.0) > 4.0          # the thing we are NOT doing


def test_the_mean_baseline_sees_only_the_training_conditions():
    d = make_data()
    train = [("A",), ("B",)]
    got = perturbation_mean_baseline(d, train)
    expected = np.mean([pseudobulk(d.cells_for(c)) for c in train], axis=0)
    np.testing.assert_allclose(got, expected)
    # the held-out ones genuinely move it
    assert not np.allclose(got, perturbation_mean_baseline(d, train + [("C", "D")]), atol=0.1)


def test_the_mean_baseline_refuses_an_empty_training_set():
    with pytest.raises(ValueError, match="at least one training condition"):
        perturbation_mean_baseline(make_data(), [])


# --------------------------------------------------------------------------------------------
# the prediction splits
# --------------------------------------------------------------------------------------------


def test_there_are_five_splits_and_they_are_seeded_and_reproducible():
    a = prediction_splits(make_data())
    b = prediction_splits(make_data())
    assert len(a) == N_PREDICTION_SPLITS
    assert [s.seed for s in a] == [0, 1, 2, 3, 4]
    assert [s.all_held_out() for s in a] == [s.all_held_out() for s in b]


def test_the_splits_differ_from_one_another():
    """Non-vacuity: five identical splits would satisfy every other test in this section."""
    held = [tuple(s.all_held_out()) for s in prediction_splits(make_data(), n_splits=5,
                                                               held_out_fraction=0.4)]
    assert len(set(held)) > 1


def test_only_doubles_are_ever_held_out():
    d = make_data()
    for s in prediction_splits(d, held_out_fraction=0.6):
        assert all(len(c) == 2 for c in s.all_held_out())
        assert set(d.singles()) <= set(s.train_conditions)


def test_train_and_held_out_partition_the_conditions():
    d = make_data()
    for s in prediction_splits(d, held_out_fraction=0.4):
        train, held = set(s.train_conditions), set(s.all_held_out())
        assert train & held == set()
        assert train | held == set(d.conditions())


def test_the_three_strata_partition_the_held_out_doubles():
    d = make_data()
    for s in prediction_splits(d, held_out_fraction=0.4):
        counts = sum(len(s.held_out[k]) for k in STRATA)
        assert counts == len(s.all_held_out())
        assert set(s.held_out) == set(STRATA)


def test_stratify_counts_how_many_of_the_genes_are_seen_as_singles():
    assert stratify(("A", "B"), {"A", "B"}) == "both_singles_seen"
    assert stratify(("A", "B"), {"A"}) == "one_single_seen"
    assert stratify(("A", "B"), {"C"}) == "neither_single_seen"


def test_on_a_dataset_where_every_single_is_measured_two_strata_are_empty():
    """This is the Norman 2019 shape, and it is a reported fact, not a bug.

    Singles are never held out, so if the dataset measures a single for every gene that appears in
    a double, every held-out double has both its singles in training. The other two strata are then
    empty -- which is a `\\TBD` row in the table rather than a zero.
    """
    d = make_data()                      # every gene A-D has a measured single
    for s in prediction_splits(d, held_out_fraction=0.4):
        assert s.held_out["one_single_seen"] == ()
        assert s.held_out["neither_single_seen"] == ()
        assert len(s.held_out["both_singles_seen"]) == len(s.all_held_out()) > 0


def test_a_dataset_with_an_unmeasured_single_does_fill_the_other_strata():
    """Non-vacuity for the test above: the stratification is not hard-wired to one bucket."""
    rng = np.random.default_rng(0)
    conditions = [(), ("A",), ("A", "B"), ("B", "C")]        # B and C have no singles
    rows, labels = [], []
    for k, c in enumerate(conditions):
        rows.append(rng.normal(float(k), 0.01, size=(4, 2)))
        labels.extend([c] * 4)
    d = Norman2019(np.concatenate(rows).astype(np.float32), tuple(labels),
                   ("g0", "g1"), ("A", "B", "C"), {})
    seen = set()
    for s in prediction_splits(d, held_out_fraction=0.5):
        seen |= {k for k in STRATA if s.held_out[k]}
    assert "one_single_seen" in seen or "neither_single_seen" in seen


def test_stratum_of_finds_a_held_out_condition_and_returns_none_for_a_training_one():
    d = make_data()
    s = prediction_splits(d, held_out_fraction=0.4)[0]
    for c in s.all_held_out():
        assert s.stratum_of(c) in STRATA
        assert s.stratum_of(tuple(reversed(c))) == s.stratum_of(c)
    for c in s.train_conditions:
        assert s.stratum_of(c) is None


def test_at_least_one_double_is_always_held_out():
    """`round(0.2 * 5)` is 1, but `round(0.2 * 2)` is 0 -- a split holding out nothing is not one."""
    d = make_data()
    for s in prediction_splits(d, held_out_fraction=0.01):
        assert len(s.all_held_out()) >= 1


def test_a_dataset_with_no_doubles_cannot_be_split_by_combination():
    x = np.zeros((4, 2), dtype=np.float32)
    d = Norman2019(x, ((), (), ("A",), ("A",)), ("g0", "g1"), ("A",), {})
    with pytest.raises(ValueError, match="no double perturbations"):
        prediction_splits(d)


# --------------------------------------------------------------------------------------------
# the planning task
# --------------------------------------------------------------------------------------------


def task_for(d: Norman2019, condition=("A", "B")) -> PlanningTask:
    return PlanningTask(data=d, target=pseudobulk(d.cells_for(condition)),
                        target_condition=condition)


def test_the_action_space_is_every_set_of_at_most_two_genes():
    d = make_data()
    cands = task_for(d).candidates()
    assert len(cands) == n_candidate_plans(len(PERTURBED)) == 11
    assert len(set(cands)) == len(cands)
    assert () in cands
    assert all(len(c) <= 2 for c in cands)
    assert all(tuple(sorted(c)) == c for c in cands)


def test_most_of_the_action_space_is_unmeasured_and_scores_none():
    d = make_data()
    t = task_for(d)
    unmeasured = [c for c in t.candidates() if c not in t.measured()]
    assert unmeasured, "the synthetic dataset must leave some plan unmeasured"
    for c in unmeasured:
        assert t.score_plan(c) is None


def test_none_is_not_a_bad_score():
    """The distinction the class exists for: unmeasured is absent, not far away.

    If `score_plan` ever returned a large float instead, this is the assertion that fails -- and
    `float("inf") is None` is False, so the usual sentinel does not sneak through either.
    """
    t = task_for(make_data())
    got = t.score_plan(("A", "D"))
    assert got is None
    assert not isinstance(got, float)


def test_the_target_condition_scores_zero_and_is_the_best_measured_plan():
    d = make_data()
    t = task_for(d, ("B", "C"))
    assert t.score_plan(("B", "C")) == pytest.approx(0.0, abs=1e-5)
    others = [t.score_plan(c) for c in t.measured() if c != ("B", "C")]
    assert all(o > 0.5 for o in others)


def test_score_plan_does_not_care_about_gene_order():
    t = task_for(make_data())
    assert t.score_plan(("B", "A")) == t.score_plan(("A", "B"))


def test_retrieval_drops_unmeasured_proposals_and_reports_how_many():
    d = make_data()
    t = task_for(d, ("A", "B"))
    ranking = [("A", "D"), ("C", "D"), ("A", "B")]      # the first is unmeasured
    m = t.retrieval_metrics(ranking)
    assert m["n_proposed"] == 3
    assert m["n_unmeasured_dropped"] == 1
    assert m["n_ranked"] == 2
    assert m["top_1"] == 0.0            # after dropping, ("C","D") is first
    assert m["top_5"] == 1.0
    assert m["distance_of_best"] == pytest.approx(t.score_plan(("C", "D")))


def test_retrieval_top_1_is_one_when_the_target_is_ranked_first():
    t = task_for(make_data(), ("A", "B"))
    m = t.retrieval_metrics([("A", "B"), ("C", "D")])
    assert m["top_1"] == 1.0 and m["top_5"] == 1.0
    assert m["distance_of_best"] == pytest.approx(0.0, abs=1e-5)


def test_retrieval_accepts_a_generator_and_still_counts_the_proposals():
    """A generator is consumed once. Counting it after iterating reports 0 proposed, silently."""
    t = task_for(make_data(), ("A", "B"))
    m = t.retrieval_metrics(c for c in [("A", "D"), ("A", "B")])
    assert m["n_proposed"] == 2
    assert m["n_unmeasured_dropped"] == 1
    assert m["top_1"] == 1.0


def test_retrieval_of_an_empty_ranking_is_nan_not_zero():
    """Proposing nothing is not a distance of zero, and must not aggregate as a good score."""
    t = task_for(make_data())
    m = t.retrieval_metrics([])
    assert m["n_ranked"] == 0
    assert m["top_1"] == 0.0
    assert np.isnan(m["distance_of_best"])


# --------------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------------


def test_load_refuses_a_missing_file_rather_than_recomputing(tmp_path):
    with pytest.raises(FileNotFoundError, match="preprocess_norman"):
        load_norman2019(tmp_path / "nope.npz")


def test_load_round_trips_the_padded_integer_encoding(tmp_path):
    """Conditions are stored as a padded (n, 2) int array so the file needs no pickle."""
    p = tmp_path / "d.npz"
    np.savez_compressed(
        p,
        expression=np.arange(12, dtype=np.float32).reshape(4, 3),
        perturbation_codes=np.array([[-1, -1], [0, -1], [1, 0], [2, -1]], dtype=np.int32),
        genes=np.array(["g0", "g1", "g2"], dtype="<U40"),
        perturbed_genes=np.array(["A", "B", "C"], dtype="<U40"),
        provenance=np.array(json.dumps({"n_cells": 4})))
    d = load_norman2019(p)
    assert d.n_cells == 4 and d.n_genes == 3
    assert d.perturbations == ((), ("A",), ("A", "B"), ("C",))   # sorted, pad stripped
    assert d.genes == ("g0", "g1", "g2")
    assert d.provenance["n_cells"] == 4


def test_load_does_not_allow_pickle(tmp_path):
    """A processed matrix gets copied between clusters; `allow_pickle=True` on one is code exec.

    Checked by behaviour rather than by grepping the source: an object-dtype `.npz` is exactly the
    file a pickling loader would accept, so if this one ever accepts it the test fails for the right
    reason. `np.savez` pickles object arrays without being asked, which is what makes the hazard
    easy to reintroduce.
    """
    p = tmp_path / "pickled.npz"
    np.savez_compressed(
        p,
        expression=np.zeros((2, 2), dtype=np.float32),
        perturbation_codes=np.array([[-1, -1], [0, -1]], dtype=np.int32),
        genes=np.array(["g0", "g1"], dtype="<U40"),
        perturbed_genes=np.array(["A"], dtype="<U40"),
        provenance=np.array({"not": "json"}, dtype=object))     # the pickle
    with pytest.raises(ValueError, match="allow_pickle=False"):
        load_norman2019(p)


def test_the_control_label_is_not_a_gene_name():
    """`CONTROL` is for display; a control cell is the empty tuple, never `("control",)`."""
    d = make_data()
    assert CONTROL not in d.perturbed_genes
    assert (CONTROL,) not in d.conditions()


# --------------------------------------------------------------------------------------------
# PDS as `app:metrics` defines it: a rank among candidates, not a cosine (VERIFY report 034, B1)
# --------------------------------------------------------------------------------------------


def _candidates():
    """Three conditions whose true pseudobulks are far apart, so the ranking is unambiguous."""
    return np.array([[10.0, 0.0, 0.0],
                     [0.0, 10.0, 0.0],
                     [0.0, 0.0, 10.0]])


def test_pds_is_best_when_the_prediction_equals_the_true_candidate():
    """VERIFY 034's re-check, first half. Lower is better and 0.0 is the best attainable."""
    cand = _candidates()
    for i in range(len(cand)):
        assert perturbation_discrimination_score(cand[i], cand, i) == 0.0


def test_pds_worsens_when_the_prediction_moves_to_another_candidate():
    """VERIFY 034's re-check, second half: moving the prediction must move the rank."""
    cand = _candidates()
    best = perturbation_discrimination_score(cand[0], cand, 0)
    moved = perturbation_discrimination_score(cand[1], cand, 0)
    assert best == 0.0
    assert moved > best


def test_pds_is_the_normalised_rank_computed_by_hand():
    """A hand computation on a 4-condition fixture, which VERIFY says it will also do.

    Candidates at 0, 1, 2, 3 on one gene; the true one is at 0 and the prediction sits at 1.1.
    L1 distances are 1.1, 0.1, 0.9, 1.9, so two candidates (at 1 and 2) are strictly closer than
    the true one, one is farther and none ties. PDS = 2 / (4 - 1) = 0.667.
    """
    cand = np.array([[0.0], [1.0], [2.0], [3.0]])
    got = perturbation_discrimination_score(np.array([1.1]), cand, 0)
    assert got == pytest.approx(2.0 / 3.0)


def test_pds_counts_a_tie_as_half():
    """`liu2025pds` counts ties in the rank; half keeps the random expectation at 0.5.

    Candidates at 0 and 2 with the prediction exactly between them: the two are equidistant, so
    the true one is neither ahead nor behind.
    """
    cand = np.array([[0.0], [2.0]])
    assert perturbation_discrimination_score(np.array([1.0]), cand, 0) == pytest.approx(0.5)


def test_pds_averages_to_one_half_under_a_prediction_that_says_nothing():
    """The random baseline, which is what makes the number interpretable.

    One prediction equidistant from every candidate ranks the true one at chance whichever
    condition it was meant to be.
    """
    cand = _candidates()
    far = np.full(3, 50.0)
    scores = [perturbation_discrimination_score(far, cand, i) for i in range(len(cand))]
    assert np.mean(scores) == pytest.approx(0.5)


def test_pds_uses_l1_and_not_euclidean_distance():
    """`app:metrics` says L1, and `liu2025pds` is cited because the choice changes the score.

    The true candidate is closer in L1 while the other is closer in L2, so a metric that silently
    used Euclidean distance would rank them the other way round and this test would fail.
    """
    cand = np.array([[3.0, 0.0, 0.0, 0.0],      # true: L1 3.0, L2 3.0
                     [1.6, 1.6, 1.6, 0.0]])     # other: L1 4.8, L2 2.77
    pred = np.zeros(4)
    assert np.abs(cand[0] - pred).sum() < np.abs(cand[1] - pred).sum()
    assert np.linalg.norm(cand[0] - pred) > np.linalg.norm(cand[1] - pred)
    assert perturbation_discrimination_score(pred, cand, 0) == 0.0


def test_pds_needs_at_least_two_candidates():
    with pytest.raises(ValueError, match="at least two"):
        perturbation_discrimination_score(np.zeros(3), np.zeros((1, 3)), 0)


def test_pds_refuses_a_true_index_outside_the_candidate_set():
    with pytest.raises(ValueError, match="not a row"):
        perturbation_discrimination_score(np.zeros(3), np.zeros((2, 3)), 5)


def test_pds_refuses_a_gene_count_mismatch():
    with pytest.raises(ValueError, match="genes"):
        perturbation_discrimination_score(np.zeros(4), np.zeros((2, 3)), 0)


def test_the_shift_cosine_is_not_pds_and_the_two_disagree():
    """Non-vacuity for the rename: the old quantity cannot stand in for the new one.

    A prediction with the right *direction* but the wrong *identity* scores 1.0 on the cosine and
    badly on PDS. That gap is the whole of VERIFY 034's B1: the cosine needs no candidate set, so
    it cannot say whether a prediction is recognisably of this perturbation.
    """
    control = np.zeros((2, 3))
    true_cells = np.tile(np.array([1.0, 0.0, 0.0]), (2, 1))
    prediction = np.array([8.0, 0.0, 0.0])              # same direction, eight times too far
    assert shift_cosine(prediction, true_cells, control) == pytest.approx(1.0)
    cand = np.array([[1.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert perturbation_discrimination_score(prediction, cand, 0) > 0.0

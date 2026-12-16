"""Main-5's prediction scoring (item M4.2): the three metrics, per stratum, over five splits.

What these tests are for is the plumbing between a method and `eval/metrics.py`, not the metrics
themselves -- those have their own tests. The things that can go wrong here and would not show up as
an error: a stratum with no conditions quietly reporting 0.0 instead of `nan`, PDS ranking the true
condition against a candidate set that does not contain it, a method being told which stratum it is
in, and the per-stratum mean being taken over splits in a way that lets an empty split drag a real
value toward zero.
"""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.envs.perturbseq import STRATA, prediction_splits, pseudobulk
from latentflow.eval.perturbseq import (
    METRIC_NAMES,
    candidate_profiles,
    evaluate_split,
    prediction_metrics,
    score_condition,
)
from latentflow.utils.seed import make_rng
from tests.test_perturbseq import make_data


def _perfect(data):
    """The oracle: predict each condition's own pseudobulk."""
    return lambda c: pseudobulk(data.cells_for(tuple(sorted(c))))


def _constant(data):
    """The failure PDS exists to catch: one plausible profile for every question."""
    mean = data.expression.mean(axis=0)
    return lambda _c: mean


def test_the_metric_names_are_the_appendix_s_three():
    assert METRIC_NAMES == ("mae", "de_gene_f1", "pds")


def _rng(seed: int = 0):
    """D-62's control draw. A test that does not care which controls it gets still has to name a
    stream, because `score_condition` refuses an unseeded one."""
    return make_rng(seed, "test-de-f1-controls")


def test_score_condition_refuses_an_unseeded_control_draw():
    """D-62's subsample has to be reproducible from the record, so the stream is required."""
    data = make_data()
    conds = data.doubles()
    with pytest.raises(ValueError, match="needs `rng`"):
        score_condition(data, conds[0], np.zeros(data.n_genes),
                        candidates=candidate_profiles(data, conds), candidate_conditions=conds,
                        control_cells=data.expression[data.control_mask()])


def test_the_same_condition_draws_the_same_controls_every_time():
    """Keyed by the split's seed, the stratum and the condition's NAME, so re-running a split
    reproduces the column cell for cell."""
    data = make_data(n_per_condition=12)
    conds = data.doubles()
    cand = candidate_profiles(data, conds)
    control = data.expression[data.control_mask()]
    f1s = [score_condition(data, conds[0], _perfect(data)(conds[0]), candidates=cand,
                           candidate_conditions=conds, control_cells=control,
                           rng=_rng())["de_gene_f1"] for _ in range(3)]
    assert len(set(f1s)) == 1, f1s


def test_a_different_condition_draws_different_controls():
    """Otherwise every condition in a stratum would share one draw, and a lucky or unlucky
    subsample would move the whole stratum's mean together."""
    data = make_data(n_per_condition=12)
    split = prediction_splits(data, n_splits=1, held_out_fraction=0.6)[0]
    stratum = "both_singles_seen"
    conds = [tuple(sorted(c)) for c in split.held_out.get(stratum, ())]
    assert len(conds) >= 2, conds
    draws = [make_rng(int(split.seed), "de-f1-controls", stratum, "+".join(c)).integers(0, 10_000)
             for c in conds]
    assert len({int(d) for d in draws}) == len(draws)


def test_a_perfect_prediction_scores_zero_mae_and_zero_pds():
    """PDS is a rank and **0 is best** (PAPER_TODO #47), so the oracle is 0.0, not 1.0."""
    data = make_data(n_per_condition=12)
    conds = data.doubles()
    cand = candidate_profiles(data, conds)
    control = data.expression[data.control_mask()]
    s = score_condition(data, conds[0], _perfect(data)(conds[0]), candidates=cand,
                        candidate_conditions=conds, control_cells=control, rng=_rng())
    assert s["mae"] == pytest.approx(0.0, abs=1e-6)
    assert s["pds"] == pytest.approx(0.0, abs=1e-9)


def test_a_constant_prediction_is_caught_by_pds_and_not_by_mae_alone():
    """The whole reason PDS is in the table: it separates a model that learned the perturbation
    from one that learned the dataset's average cell."""
    data = make_data(n_per_condition=12)
    conds = data.doubles()
    cand = candidate_profiles(data, conds)
    control = data.expression[data.control_mask()]
    pds = [score_condition(data, c, _constant(data)(c), candidates=cand,
                           candidate_conditions=conds, control_cells=control,
                           rng=_rng())["pds"]
           for c in conds]
    assert np.mean(pds) > 0.2          # far from the oracle's 0.0; chance is 0.5


def test_a_prediction_with_the_wrong_number_of_genes_is_refused():
    data = make_data()
    conds = data.doubles()
    with pytest.raises(ValueError, match="genes; the dataset has"):
        score_condition(data, conds[0], np.zeros(data.n_genes + 1),
                        candidates=candidate_profiles(data, conds), candidate_conditions=conds,
                        control_cells=data.expression[data.control_mask()], rng=_rng())


def test_a_candidate_set_without_the_true_condition_is_refused():
    """Its rank would not be defined, and every method would be scored on a different question."""
    data = make_data()
    conds = data.doubles()
    others = conds[1:]
    with pytest.raises(ValueError, match="not among the candidates"):
        score_condition(data, conds[0], np.zeros(data.n_genes),
                        candidates=candidate_profiles(data, others), candidate_conditions=others,
                        control_cells=data.expression[data.control_mask()], rng=_rng())


def test_a_method_is_never_told_which_stratum_it_is_in():
    """`predict` receives a condition and nothing else."""
    data = make_data(n_per_condition=10)
    split = prediction_splits(data, n_splits=1)[0]
    seen = []

    def predict(condition, *args, **kwargs):
        assert not args and not kwargs, "predict was handed more than the condition"
        seen.append(tuple(sorted(condition)))
        return pseudobulk(data.cells_for(tuple(sorted(condition))))

    evaluate_split(data, split, predict)
    assert sorted(seen) == sorted(tuple(sorted(c)) for c in split.all_held_out())


def test_every_held_out_condition_is_scored_exactly_once():
    data = make_data(n_per_condition=10)
    split = prediction_splits(data, n_splits=1)[0]
    r = evaluate_split(data, split, _perfect(data))
    scored = [k for s in STRATA for k in r["strata"][s]["per_condition"]]
    assert len(scored) == len(set(scored)) == len(split.all_held_out())


def test_an_empty_stratum_reports_nan_and_not_zero():
    """On Norman 2019 two of the three strata ARE empty, so this is the common case, not an edge."""
    data = make_data(n_per_condition=10)
    split = prediction_splits(data, n_splits=1)[0]
    r = evaluate_split(data, split, _perfect(data))
    empty = [s for s in STRATA if r["strata"][s]["n"] == 0]
    assert empty, "the synthetic dataset was expected to leave a stratum empty"
    for s in empty:
        for m in METRIC_NAMES:
            assert np.isnan(r["strata"][s][f"{m}_mean"])


def test_the_record_metrics_average_over_splits_within_a_stratum():
    data = make_data(n_per_condition=10)
    splits = prediction_splits(data, n_splits=3)
    results = [evaluate_split(data, s, _perfect(data)) for s in splits]
    m = prediction_metrics(results)
    assert m["n_splits"] == 3.0
    for stratum in STRATA:
        vals = [r["strata"][stratum][f"{mn}_mean"] for r in results for mn in ("mae",)
                if r["strata"][stratum]["n"] > 0]
        if vals:
            assert m[f"mae_{stratum}"] == pytest.approx(float(np.mean(vals)))


def test_an_empty_split_does_not_drag_a_real_value_toward_zero():
    """The mean is taken over the splits that HAVE conditions in that stratum."""
    data = make_data(n_per_condition=10)
    split = prediction_splits(data, n_splits=1)[0]
    real = evaluate_split(data, split, _perfect(data))
    live = next(s for s in STRATA if real["strata"][s]["n"] > 0)
    blank = {"index": 1, "seed": 1,
             "strata": {s: {"n": 0, "conditions": [], "per_condition": {},
                            **{f"{m}_mean": float("nan") for m in METRIC_NAMES}} for s in STRATA}}
    one = prediction_metrics([real])
    two = prediction_metrics([real, blank])
    assert two[f"mae_{live}"] == pytest.approx(one[f"mae_{live}"])
    assert two["n_splits"] == 2.0


def test_a_stratum_empty_in_every_split_stays_nan_in_the_record():
    data = make_data(n_per_condition=10)
    results = [evaluate_split(data, s, _perfect(data)) for s in prediction_splits(data, n_splits=2)]
    for stratum in STRATA:
        if all(r["strata"][stratum]["n"] == 0 for r in results):
            for m in METRIC_NAMES:
                assert np.isnan(prediction_metrics(results)[f"{m}_{stratum}"])


def test_the_pooled_number_weights_strata_by_how_many_conditions_they_hold():
    data = make_data(n_per_condition=10)
    results = [evaluate_split(data, s, _constant(data))
               for s in prediction_splits(data, n_splits=2)]
    m = prediction_metrics(results)
    live = [s for s in STRATA if m[f"n_conditions_{s}"] > 0]
    assert live
    if len(live) == 1:
        assert m["mae"] == pytest.approx(m[f"mae_{live[0]}"])
    num = sum(m[f"mae_{s}"] * m[f"n_conditions_{s}"] for s in live)
    den = sum(m[f"n_conditions_{s}"] for s in live)
    assert m["mae"] == pytest.approx(num / den)


def test_the_suffix_renames_every_key_and_nothing_else():
    data = make_data(n_per_condition=10)
    results = [evaluate_split(data, prediction_splits(data, n_splits=1)[0], _perfect(data))]
    plain, suffixed = prediction_metrics(results), prediction_metrics(results, suffix="_noop")
    assert {f"{k}_noop" for k in plain} == set(suffixed)


def test_the_oracle_beats_the_constant_on_all_three_metrics():
    """A sanity check on direction: MAE and PDS lower is better, DE-F1 higher.

    `held_out_fraction=0.6` because PDS is a rank: the synthetic dataset has five doubles, and the
    default 0.2 holds out one of them, which leaves the stratum with a single candidate and no PDS.
    On Norman 2019 the live stratum holds 26, so this is a fixture limit, not a protocol change.
    """
    data = make_data(n_per_condition=12)
    splits = prediction_splits(data, n_splits=2, held_out_fraction=0.6)
    good = prediction_metrics([evaluate_split(data, s, _perfect(data)) for s in splits])
    bad = prediction_metrics([evaluate_split(data, s, _constant(data)) for s in splits])
    assert good["mae"] < bad["mae"]
    assert good["pds"] < bad["pds"]
    assert good["de_gene_f1"] >= bad["de_gene_f1"]


def test_a_stratum_with_one_condition_has_no_pds_but_still_has_mae():
    """A rank among one candidate is 0 for every prediction. `nan`, not a perfect score."""
    data = make_data(n_per_condition=10)
    split = prediction_splits(data, n_splits=1, held_out_fraction=0.2)[0]
    r = evaluate_split(data, split, _constant(data))
    live = [s for s in STRATA if r["strata"][s]["n"] == 1]
    assert live, "the fixture was expected to leave one condition in a stratum"
    for s in live:
        assert np.isnan(r["strata"][s]["pds_mean"])
        assert np.isfinite(r["strata"][s]["mae_mean"])
        assert np.isfinite(r["strata"][s]["de_gene_f1_mean"])

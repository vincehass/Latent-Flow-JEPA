"""ESC-008: how a tuning sweep is ranked, and which episodes a planner is selected on.

ORCHESTRATOR instruction 014 ruled option 1: a planner configuration is selected on a validation
episode set, scored by the true simulator, on the task's primary pre-registered metric (success
rate) with mean final distance as the tie-break. The world model keeps D-18's phase-1 loss.

Two rules in one codebase means two directions -- a loss is minimised, a rate is maximised -- so
most of what is pinned here is that the direction cannot come apart from the metric. A `maximise`
flag that drifted would select the WORST configuration in every cell while the records, the counts
and the printed ranking all looked entirely ordinary.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from latentflow.envs.grn import GRNGraph, start_state_pool
from latentflow.envs.grn_split import CompositionalSplit
from latentflow.eval import make_grn_target
from latentflow.utils.config import load_config
from latentflow.utils.seed import tuning_seed
from latentflow.utils.tuning import (
    PLANNER_SELECTION,
    PLANNER_SELECTION_METRIC,
    PLANNER_SELECTION_TIEBREAK,
    WORLD_MODEL_SELECTION,
    SelectionRule,
    rule_from_records,
    select_best,
    select_best_by,
)

N_GENES, HORIZON = 6, 3


def record(index: int, **metrics) -> dict:
    return {"seed": tuning_seed(index), "metrics": dict(metrics),
            "extra": {"tune": {"config_index": index}}}


# --------------------------------------------------------------------- direction and tie-break

def test_the_two_rules_point_in_opposite_directions_by_construction():
    assert WORLD_MODEL_SELECTION.maximise is False     # a loss
    assert PLANNER_SELECTION.maximise is True          # a rate
    assert PLANNER_SELECTION.metric == PLANNER_SELECTION_METRIC
    assert PLANNER_SELECTION.tiebreak == PLANNER_SELECTION_TIEBREAK
    assert PLANNER_SELECTION.tiebreak_maximise is False  # distance is a loss too


def test_maximising_picks_the_highest_and_minimising_the_lowest():
    rows = [record(0, m=0.1), record(1, m=0.9), record(2, m=0.5)]
    assert select_best(rows, "m", maximise=True)["extra"]["tune"]["config_index"] == 1
    assert select_best(rows, "m")["extra"]["tune"]["config_index"] == 0


def test_the_tiebreak_decides_an_exact_tie_on_the_primary_metric():
    # the whole reason SR needs one: with 50 episodes it takes only 51 distinct values, so ties
    # between 20 configurations are ordinary rather than exceptional
    rows = [record(0, sr=0.5, d=9.0), record(1, sr=0.5, d=3.0), record(2, sr=0.5, d=7.0)]
    best = select_best(rows, "sr", maximise=True, tiebreak="d")
    assert best["extra"]["tune"]["config_index"] == 1      # lowest distance among equal SR


def test_the_tiebreak_never_overrides_the_primary_metric():
    rows = [record(0, sr=0.4, d=0.01), record(1, sr=0.8, d=99.0)]
    assert select_best(rows, "sr", maximise=True, tiebreak="d")["extra"]["tune"]["config_index"] == 1


def test_config_index_still_breaks_a_tie_the_tiebreak_cannot():
    rows = [record(3, sr=0.5, d=1.0), record(1, sr=0.5, d=1.0)]
    assert select_best(rows, "sr", maximise=True, tiebreak="d")["extra"]["tune"]["config_index"] == 1


def test_a_diverged_configuration_still_ranks_last_when_maximising():
    """Under `maximise` the value is negated, and -inf would otherwise sort FIRST and win."""
    rows = [record(0, sr=float("inf")), record(1, sr=0.2), record(2, sr=float("nan"))]
    best = select_best(rows, "sr", maximise=True)
    assert best["extra"]["tune"]["config_index"] == 1


def test_a_non_finite_tiebreak_loses_its_tie_instead_of_poisoning_the_comparison():
    rows = [record(0, sr=0.5, d=float("nan")), record(1, sr=0.5, d=4.0)]
    best = select_best(rows, "sr", maximise=True, tiebreak="d")
    assert best["extra"]["tune"]["config_index"] == 1


def test_a_sweep_missing_the_tiebreak_is_refused_like_one_missing_the_metric():
    rows = [record(0, sr=0.5, d=1.0), record(1, sr=0.5)]
    with pytest.raises(ValueError, match="have no 'd'"):
        select_best(rows, "sr", maximise=True, tiebreak="d")


def test_select_best_by_agrees_with_spelling_the_rule_out():
    rows = [record(0, **{PLANNER_SELECTION_METRIC: 0.3, PLANNER_SELECTION_TIEBREAK: 2.0}),
            record(1, **{PLANNER_SELECTION_METRIC: 0.3, PLANNER_SELECTION_TIEBREAK: 1.0})]
    assert select_best_by(rows, PLANNER_SELECTION) is select_best(
        rows, PLANNER_SELECTION_METRIC, maximise=True, tiebreak=PLANNER_SELECTION_TIEBREAK)


# ------------------------------------------------------------------ the rule travels with data

def _declaring(index: int, rule: SelectionRule, **metrics) -> dict:
    r = record(index, **metrics)
    r["extra"]["tune"].update(selection_metric=rule.metric, selection_maximise=rule.maximise,
                              selection_tiebreak=rule.tiebreak)
    return r


def test_the_rule_is_read_back_from_the_records():
    rows = [_declaring(0, PLANNER_SELECTION), _declaring(1, PLANNER_SELECTION)]
    assert rule_from_records(rows) == PLANNER_SELECTION


def test_records_declaring_different_rules_are_refused_as_not_one_sweep():
    rows = [_declaring(0, PLANNER_SELECTION), _declaring(1, WORLD_MODEL_SELECTION)]
    with pytest.raises(ValueError, match="different selection rules"):
        rule_from_records(rows)


def test_records_that_declare_nothing_fall_back_to_the_world_model_rule():
    assert rule_from_records([record(0, m=1.0)]) == WORLD_MODEL_SELECTION


def test_reading_the_rule_back_is_what_keeps_a_rate_from_being_minimised():
    """The end-to-end shape of the bug this guards: rank a planner sweep with the default."""
    rows = [_declaring(0, PLANNER_SELECTION, **{PLANNER_SELECTION_METRIC: 0.1,
                                               PLANNER_SELECTION_TIEBREAK: 1.0}),
            _declaring(1, PLANNER_SELECTION, **{PLANNER_SELECTION_METRIC: 0.9,
                                               PLANNER_SELECTION_TIEBREAK: 1.0})]
    good = select_best_by(rows, rule_from_records(rows))
    # the same metric under the world model's direction: what a hard-coded default would do
    bad = select_best_by(rows, SelectionRule(PLANNER_SELECTION_METRIC))
    assert good["extra"]["tune"]["config_index"] == 1     # 0.9 is the better success rate
    assert bad["extra"]["tune"]["config_index"] == 0      # what minimising would have returned


# ------------------------------------------------------------------- the validation episode set

def test_the_validation_seed_is_disjoint_from_every_seed_it_must_not_share_an_episode_with():
    cfg = load_config("configs/base.yaml", "configs/methods/lf_gfn.yaml",
                      "configs/tasks/grn500.yaml", overrides=["seed=0"])
    v = int(cfg["protocol"]["validation_seed"])
    assert v != int(cfg["eval_seed"]), "selection would share episodes with the test set"
    assert v not in set(cfg["protocol"]["eval_seeds"])
    tuning = {tuning_seed(j) for j in range(int(cfg["protocol"]["tuning_configs"]))}
    assert v not in tuning
    assert v != int(cfg["tune"]["data_seed"])


def test_the_validation_episode_budget_matches_the_half_budget_tuning_envelope():
    cfg = load_config("configs/base.yaml", "configs/methods/lf_gfn.yaml",
                      "configs/tasks/grn500.yaml", overrides=["seed=0"])
    p = cfg["protocol"]
    assert int(p["validation_episodes"]) == int(
        p["episodes_per_seed"] * float(p["tuning_budget_fraction"]))


@pytest.fixture(scope="module")
def graph():
    rng = np.random.default_rng(0)
    return GRNGraph(
        n_genes=N_GENES, is_mr=np.array([True, True, False, False, False, False]),
        basal=np.array([4.0, 3.0, 0.0, 0.0, 0.0, 0.0]), decay=np.full(N_GENES, 0.8),
        noise_q=np.full(N_GENES, 0.5), edge_target=np.array([2, 2, 3, 3, 4, 5], dtype=int),
        edge_reg=np.array([0, 1, 0, 2, 2, 4], dtype=int),
        edge_k_abs=np.array([3.0, 2.0, 2.5, 3.0, 1.5, 2.0]),
        edge_repressive=np.array([False, True, False, False, True, False]),
        edge_hill=rng.uniform(2.0, 4.0, size=6), edge_half=rng.uniform(0.5, 1.5, size=6),
        steady_state=np.full(N_GENES, 1.0), graph_seed=0)


@pytest.fixture(scope="module")
def pool(graph):
    return start_state_pool(graph, 0, n_pool=32, burn_in=20)


def test_the_test_target_is_unchanged_when_no_split_is_passed(graph, pool):
    """Backward compatibility is the point: the test target must stay the held-out composition."""
    a = make_grn_target(graph, pool, 12345, horizon=HORIZON, n_cells=4, micro_steps=20)
    b = make_grn_target(graph, pool, 12345, horizon=HORIZON, n_cells=4, micro_steps=20,
                        split=None)
    assert np.array_equal(a.plan, b.plan)
    assert np.array_equal(a.x_star, b.x_star)


def test_a_split_that_rejects_nothing_leaves_the_draw_identical(graph, pool):
    """With no held-out pair the first draw is accepted, so the plan is the one drawn before."""
    empty = CompositionalSplit(n_genes=N_GENES,
                               held_out_pairs=np.zeros((0, 2), dtype=np.int64))
    plain = make_grn_target(graph, pool, 999, horizon=HORIZON, n_cells=4, micro_steps=20)
    filtered = make_grn_target(graph, pool, 999, horizon=HORIZON, n_cells=4, micro_steps=20,
                               split=empty)
    assert np.array_equal(plain.plan, filtered.plan)


def test_the_validation_target_plan_is_admissible_under_the_split(graph, pool):
    """Selecting on a held-out composition would tune against the paper's unseen compositions."""
    plain = make_grn_target(graph, pool, 999, horizon=HORIZON, n_cells=4, micro_steps=20)
    genes = np.unique(plain.plan.reshape(-1) - 1)
    genes = genes[genes >= 0]
    if len(genes) < 2:
        pytest.skip("this seed's plan knocks out fewer than two genes, so it forms no pair")
    # hold out a pair the unfiltered draw actually uses, so the filter has to move off it
    held = np.array([[min(genes[0], genes[1]), max(genes[0], genes[1])]], dtype=np.int64)
    split = CompositionalSplit(n_genes=N_GENES, held_out_pairs=held)
    assert not bool(split.plans_are_training(plain.plan.reshape(1, -1))[0])

    filtered = make_grn_target(graph, pool, 999, horizon=HORIZON, n_cells=4, micro_steps=20,
                               split=split)
    assert bool(split.plans_are_training(filtered.plan.reshape(1, -1))[0])
    assert not np.array_equal(filtered.plan, plain.plan)


def test_an_impossible_split_raises_rather_than_returning_an_inadmissible_target(graph, pool):
    """Every pair held out: redrawing can never succeed, and a silent inadmissible target is worse
    than a crash, because selection would use it and nothing would say so."""
    iu = np.triu_indices(N_GENES, k=1)
    everything = np.stack([iu[0], iu[1]], axis=-1).astype(np.int64)
    split = CompositionalSplit(n_genes=N_GENES, held_out_pairs=everything)
    with pytest.raises(RuntimeError, match="no admissible target plan"):
        make_grn_target(graph, pool, 999, horizon=HORIZON, n_cells=4, micro_steps=20,
                        split=split, max_draws=25)


def test_math_isfinite_is_what_the_rank_relies_on():
    """Guard on the assumption the ranking is built from, so a numpy scalar change is caught."""
    assert not math.isfinite(float("nan")) and not math.isfinite(float("inf"))

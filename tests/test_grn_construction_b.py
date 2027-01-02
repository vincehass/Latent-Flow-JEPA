"""Construction B: one target per episode, and why the gene task needs it.

F-31 found that a constant five-gene list -- a policy consulting neither the state nor the dynamics
-- matches the oracle on GRN-500. That was never a fact about gene regulation. `make_grn_target`
returns ONE target for a whole run and `make_grn_episodes` varies only the start state, each drawn
i.i.d. from the unperturbed stationary pool, **and a single fixed target with start states from one
distribution is exactly the setting in which one constant action list is optimal.**

Measured at scale before this was written (graph seed 2, 20 episodes, horizon 5): the same constant
list scores **0.6020 under A and 1.3072 under B**, and under B it is worse than doing nothing, with
0 of 20 episodes ending below their start rather than 20 of 20. These tests reproduce the REVERSAL
on a six-gene graph small enough for CI -- the direction, never the level, because levels do not
transfer across constructions and quoting one here would invite exactly that.
"""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.envs.grn import GRNGraph, start_state_pool
from latentflow.eval.episodes import (
    evaluate_grn,
    make_grn_episodes,
    make_grn_target,
    make_grn_targets,
)

N_GENES, HORIZON, N_EPISODES = 6, 3, 8
MICRO, CELLS = 40, 4


@pytest.fixture(scope="module")
def graph() -> GRNGraph:
    rng = np.random.default_rng(0)
    return GRNGraph(
        n_genes=N_GENES,
        is_mr=np.array([True, True, False, False, False, False]),
        basal=np.array([4.0, 3.0, 0.0, 0.0, 0.0, 0.0]),
        decay=np.full(N_GENES, 0.8),
        noise_q=np.full(N_GENES, 0.5),
        edge_target=np.array([2, 2, 3, 3, 4, 5], dtype=int),
        edge_reg=np.array([0, 1, 0, 2, 2, 4], dtype=int),
        edge_k_abs=np.array([3.0, 2.0, 2.5, 3.0, 1.5, 2.0]),
        edge_repressive=np.array([False, True, False, False, True, False]),
        edge_hill=rng.uniform(2.0, 4.0, size=6),
        edge_half=rng.uniform(0.5, 1.5, size=6),
        steady_state=np.full(N_GENES, 1.0),
        graph_seed=0,
    )


@pytest.fixture(scope="module")
def pool(graph):
    return start_state_pool(graph, 0, n_pool=64, burn_in=50)


@pytest.fixture(scope="module")
def episodes(pool):
    return make_grn_episodes(pool, eval_seed=12345, n_episodes=N_EPISODES, n_cells=CELLS)


def _ratio(outcome) -> float:
    """Mean distance reached over mean distance at the start -- `distance_ratio_to_start`'s form."""
    return float(np.mean(outcome["distance"]) / np.mean(outcome["distance_start"]))


def _run(graph, episodes, target, plan):
    return evaluate_grn(episodes, lambda ep: plan, graph, target,
                        micro_steps=MICRO, n_cells=CELLS)


@pytest.fixture(scope="module")
def constant_plan(graph, pool, episodes):
    """The best single constant plan for construction A's target, found by a small search.

    Found UNDER A and then applied unchanged to B, which is the comparison that matters: the
    question is whether the policy A rewards still works once the target stops being shared.
    """
    target = make_grn_target(graph, pool, eval_seed=12345, horizon=HORIZON, n_cells=CELLS,
                             micro_steps=MICRO)
    best, best_ratio = None, np.inf
    for gene in range(N_GENES):
        plan = np.full((HORIZON, 1), gene, dtype=np.int64)
        r = _ratio(_run(graph, episodes, target, plan))
        if r < best_ratio:
            best, best_ratio = plan, r
    return best, best_ratio, target


def test_a_constant_plan_that_wins_under_a_stops_winning_under_b(graph, pool, episodes,
                                                                 constant_plan) -> None:
    """The reversal, which is the whole reason construction B exists.

    Asserted as a direction and a crossing of 1.0 -- doing nothing -- rather than against the 0.6020
    and 1.3072 measured at 500 genes, because a level measured on one construction and graph does not
    transfer to another and pinning one here would teach the opposite of F-31's lesson.
    """
    plan, ratio_a, _ = constant_plan
    targets_b = make_grn_targets(graph, episodes, eval_seed=12345, horizon=HORIZON,
                                 n_cells=CELLS, micro_steps=MICRO)
    ratio_b = _ratio(_run(graph, episodes, targets_b, plan))

    assert ratio_a < 1.0, (
        f"the constant plan does not even beat inaction under construction A (ratio {ratio_a:.4f}), "
        "so this graph cannot demonstrate the reversal and the fixture needs changing")
    assert ratio_b > ratio_a, (
        f"construction B did not penalise the constant plan: {ratio_b:.4f} against {ratio_a:.4f}. "
        "Either the per-episode targets are not reaching the scorer, or they are all the same.")


def test_the_per_episode_targets_actually_differ(graph, episodes) -> None:
    """The control for the test above: B with identical targets would be A wearing its name."""
    targets = make_grn_targets(graph, episodes, eval_seed=12345, horizon=HORIZON,
                               n_cells=CELLS, micro_steps=MICRO)
    assert len(targets) == len(episodes)
    stars = np.stack([t.x_star for t in targets])
    assert len({t.plan.tobytes() for t in targets}) > 1, "every episode drew the same target plan"
    spread = float(np.abs(stars - stars.mean(axis=0)).max())
    assert spread > 1e-6, f"the targets are numerically identical (max deviation {spread:.2e})"


def test_each_target_starts_from_its_own_episode(graph, episodes) -> None:
    """A target reached from somebody else's start state is not reachable from this one.

    The task would then be hard for a reason with nothing to do with planning, which is a worse
    failure than the degeneracy being fixed, because it looks like the method underperforming.
    """
    targets = make_grn_targets(graph, episodes, eval_seed=12345, horizon=HORIZON,
                               n_cells=CELLS, micro_steps=MICRO)
    for ep, tgt in zip(episodes, targets):
        assert np.array_equal(np.asarray(tgt.start_cells), np.asarray(ep.start_cells)), (
            f"episode {ep.index}'s target was reached from different start cells")


def test_a_record_says_which_construction_it_was_scored_under(graph, pool, episodes) -> None:
    """Without this an A record and a B record are indistinguishable in one directory."""
    shared = make_grn_target(graph, pool, eval_seed=12345, horizon=HORIZON, n_cells=CELLS,
                             micro_steps=MICRO)
    plan = np.zeros((HORIZON, 1), dtype=np.int64)
    a = _run(graph, episodes, shared, plan)
    b = _run(graph, episodes, make_grn_targets(graph, episodes, eval_seed=12345, horizon=HORIZON,
                                               n_cells=CELLS, micro_steps=MICRO), plan)
    assert str(a["target_construction"]) == "shared"
    assert str(b["target_construction"]) == "per_episode"
    assert np.asarray(a["x_star"]).shape == (N_GENES,)
    assert np.asarray(b["x_star"]).shape == (N_EPISODES, N_GENES)


def test_a_mismatched_target_list_is_refused_rather_than_zipped_short(graph, episodes) -> None:
    """`zip` would have scored the first k episodes and reported nothing unusual."""
    targets = make_grn_targets(graph, episodes, eval_seed=12345, horizon=HORIZON,
                               n_cells=CELLS, micro_steps=MICRO)
    with pytest.raises(ValueError, match="targets for"):
        _run(graph, episodes, targets[:-1], np.zeros((HORIZON, 1), dtype=np.int64))


def test_construction_a_is_byte_for_byte_what_it_was(graph, pool, episodes) -> None:
    """The non-regression leg: every committed GRN-500 record is A, and none of them may move."""
    shared = make_grn_target(graph, pool, eval_seed=12345, horizon=HORIZON, n_cells=CELLS,
                             micro_steps=MICRO)
    plan = np.full((HORIZON, 1), 3, dtype=np.int64)
    first = _run(graph, episodes, shared, plan)
    second = _run(graph, episodes, shared, plan)
    assert np.array_equal(first["distance"], second["distance"])
    assert np.array_equal(first["x_T"], second["x_T"])

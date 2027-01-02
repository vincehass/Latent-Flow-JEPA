"""Instruction 112: the stepwise planner, and the guarantees it inherits from the oracle.

`integrate` is monkeypatched throughout. A real GRN-500 step is ~1.2 s and this file asserts the
search's *structure* -- which actions are scored, which state they are scored from, which stream the
committed transition draws on -- none of which depends on the integrator doing anything.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from latentflow.envs.grn import HORIZON
from latentflow.eval import grn_stepwise
from latentflow.eval.episodes import GRNEpisode
from latentflow.eval.grn_stepwise import (
    constant_policy_plan_fn,
    stepwise_plan,
    stepwise_plan_fn,
    uniform_plan_fn,
)
from latentflow.utils.seed import make_rng

N_GENES = 6


@dataclass
class FakeGraph:
    n_genes: int = N_GENES


@pytest.fixture
def episode():
    return GRNEpisode(index=7, start_cells=np.zeros((4, N_GENES)), eval_seed=12345)


@pytest.fixture
def integrations(monkeypatch):
    """Records every `integrate` call and advances the population by one, so re-observation shows."""
    calls: list[dict] = []

    def fake_integrate(x, graph, micro_steps, rng, mask, dt):
        calls.append({"x": np.asarray(x).copy(), "mask": np.asarray(mask).copy(),
                      "rng_state": rng.bit_generator.state, "micro_steps": int(micro_steps),
                      "drawn": float(rng.random())})
        return np.asarray(x) + 1.0, None

    monkeypatch.setattr(grn_stepwise, "integrate", fake_integrate)
    return calls


def _scorer(seen, best_of=None):
    def score_actions(cells, knocked, t):
        seen.append({"step": int(t), "cells": np.asarray(cells).copy(),
                     "knocked": np.asarray(knocked).copy()})
        s = np.zeros(int(knocked.shape[0]) + 1)
        s[(t + 1) if best_of is None else best_of[t]] = 1.0
        return s
    return score_actions


# ------------------------------------------------------------------ the search, section 3
def test_every_action_including_the_no_op_is_scored_at_every_step(episode, integrations):
    seen: list[dict] = []
    plan = stepwise_plan(FakeGraph(), episode, _scorer(seen))
    assert len(seen) == HORIZON == 5, "the committed horizon is 5, not the probe's 3"
    assert plan.shape == (5, 1) and plan.dtype == np.int64
    # the scorer is handed the mask, and must return n_genes + 1 scores: index 0 is the no-op,
    # which is `action_to_gene`'s convention and is what makes "all 501" true rather than 500.
    for row in seen:
        assert row["knocked"].shape == (N_GENES,)


def test_a_scorer_that_does_not_cover_every_action_is_refused(episode, integrations):
    def short(cells, knocked, t):
        return np.zeros(int(knocked.shape[0]))          # misses the no-op
    with pytest.raises(ValueError, match="including the\n? *no-op|ALL of them"):
        stepwise_plan(FakeGraph(), episode, short)


def test_a_non_finite_score_is_refused_rather_than_arg_maxed(episode, integrations):
    def nan_scores(cells, knocked, t):
        s = np.zeros(int(knocked.shape[0]) + 1)
        s[3] = np.nan
        return s
    with pytest.raises(ValueError, match="non-finite"):
        stepwise_plan(FakeGraph(), episode, nan_scores)


def test_the_committed_action_is_the_arg_max(episode, integrations):
    best = [4, 2, 5, 1, 3]
    plan = stepwise_plan(FakeGraph(), episode, _scorer([], best_of=best))
    assert plan[:, 0].tolist() == best


def test_knockouts_persist_so_the_plan_is_a_set_applied_in_order(episode, integrations):
    seen: list[dict] = []
    stepwise_plan(FakeGraph(), episode, _scorer(seen, best_of=[1, 2, 3, 4, 5]))
    # action a knocks gene a - 1, so after step t the mask carries t genes
    assert [int(row["knocked"].sum()) for row in seen] == [0, 1, 2, 3, 4]
    assert integrations[-1]["mask"].sum() == 5


def test_the_no_op_knocks_nothing_out(episode, integrations):
    seen: list[dict] = []
    stepwise_plan(FakeGraph(), episode, _scorer(seen, best_of=[0, 0, 0, 0, 0]))
    assert [int(row["knocked"].sum()) for row in seen] == [0, 0, 0, 0, 0]


def test_the_scorer_sees_the_re_observed_population_and_not_the_start(episode, integrations):
    seen: list[dict] = []
    stepwise_plan(FakeGraph(), episode, _scorer(seen))
    starts = [float(np.asarray(row["cells"]).ravel()[0]) for row in seen]
    assert starts == [0.0, 1.0, 2.0, 3.0, 4.0], (
        "each step must be scored from the state the previous commit produced; a constant here "
        "means the planner is re-scoring the start population and is not closed-loop at all")


def test_the_committed_transition_draws_on_its_own_stream(episode, integrations):
    """`greedy_oracle_plan:94`: never the draw a candidate won on. Asserted against `make_rng`
    called independently, not against the name of the tag."""
    stepwise_plan(FakeGraph(), episode, _scorer([]))
    for t, call in enumerate(integrations):
        want = make_rng(episode.eval_seed, "i112-stepwise-commit", episode.index, t)
        assert call["rng_state"] == want.bit_generator.state, f"step {t}"
    # and two steps are different draws
    assert len({c["drawn"] for c in integrations}) == len(integrations)


def test_the_plan_is_returned_not_the_trajectory(episode, integrations):
    """So `evaluate_grn` executes it under the EPISODE's own noise and the arm is scored on a draw
    it did not select against."""
    out = stepwise_plan_fn(FakeGraph(), _scorer([]))(episode)
    assert isinstance(out, np.ndarray) and out.shape == (5, 1)


def test_the_two_agent_search_is_refused_rather_than_invented(episode, integrations):
    with pytest.raises(ValueError, match="single-agent"):
        stepwise_plan(FakeGraph(), episode, _scorer([]), n_agents=2)


def test_the_trace_records_where_the_no_op_ranked(episode, integrations):
    """Section 2a's reason the task is as it is -- doing nothing ranks 9 of 501 -- is a quantity
    this planner can report per step, so it is recorded rather than recomputed later."""
    trace: list[dict] = []
    stepwise_plan(FakeGraph(), episode, _scorer([], best_of=[2, 2, 2, 2, 2]), trace=trace)
    assert len(trace) == 5
    assert {r["action"] for r in trace} == {2}
    assert all(r["n_actions"] == N_GENES + 1 for r in trace)
    # the winner beats the no-op here, so the no-op cannot be rank 1
    assert all(r["noop_rank"] >= 2 for r in trace)


# --------------------------------------------------------------- the controls, section 5
def test_the_constant_policy_consults_no_state(episode):
    fn = constant_policy_plan_fn([35, 438, 181, 281, 495])
    a = fn(episode)
    b = fn(GRNEpisode(index=99, start_cells=np.ones((4, N_GENES)) * 77, eval_seed=1))
    assert np.array_equal(a, b)
    assert a.shape == (5, 1)
    a[0, 0] = -1
    assert fn(episode)[0, 0] == 35, "the control must not hand out a mutable shared array"


def test_the_uniform_floor_draws_on_the_published_controls_own_stream(episode):
    got = uniform_plan_fn(12345, 500)(episode)
    want = make_rng(12345, "oracle-plans", 7).integers(0, 501, size=(5, 1))
    assert np.array_equal(got, want), (
        "the floor must be `scripts/random_plan_control.py`'s stream, so it is that control and "
        "not an imitation of it")
    assert got.min() >= 0 and got.max() <= 500


def test_the_model_scorer_is_one_batched_forward_over_every_action(monkeypatch, episode):
    import torch

    from latentflow.planners import interface
    calls: list[tuple] = []
    monkeypatch.setattr(interface, "encode_profile",
                        lambda m, o, device=None: torch.zeros(1, 4))

    def log_r(z0, plans):
        calls.append(tuple(plans.shape))
        return torch.arange(plans.shape[0], dtype=torch.float64)

    score = grn_stepwise.model_action_scorer(object(), log_r)
    out = score(np.zeros((4, N_GENES)), np.zeros(N_GENES, dtype=bool), 0)
    assert calls == [(N_GENES + 1, 1, 1)], "one call, one plan per action, one step deep"
    assert out.shape == (N_GENES + 1,)
    # deterministic, which is why the oracle's common-random-numbers guarantee is moot here
    assert score.is_deterministic is True
    assert np.array_equal(out, score(np.zeros((4, N_GENES)),
                                     np.zeros(N_GENES, dtype=bool), 0))

"""DEV-025: PushT-2's goal-directed half is drawn by a best-of-K search, scored after quantisation.

Report 080 measured the gap these tests exist to hold shut: the shipped data succeeds on 0.090 of
its episodes while the same constants admit 0.700 under a best-of-192 search, because `app:tasks`
describes both task families' expert as the same thing and only GRN-500's actually searches
(DEV-001). The three properties below are the ones a later edit can quietly take away.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from latentflow.envs.pusht import PushT2, PushTConfig, reference_plan

_spec = importlib.util.spec_from_file_location(
    "gen_pusht2_data", Path(__file__).resolve().parents[1] / "scripts" / "gen_pusht2_data.py")
gen = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(gen)


def _env(n_pushers: int = 2) -> PushT2:
    return PushT2(PushTConfig(n_pushers=n_pushers))


def _candidates(env: PushT2, seed: int, k: int, epsilon: float = 0.0,
                search_epsilon: float = 0.35):
    """The episode and the exact candidate sequence `search_plan` will draw, reproduced."""
    rng = np.random.default_rng(seed)
    state, goal = env.sample_episode(rng)
    cands = [reference_plan(env, state, goal, rng, epsilon=epsilon)]
    for _ in range(k - 1):
        cands.append(reference_plan(env, state, goal, rng, epsilon=search_epsilon))
    return state, goal, cands


def test_best_of_one_is_the_scripted_demonstrator_bit_for_bit():
    """K=1 must be the shards generated before DEV-025, plan for plan and draw for draw.

    Not a formality: every PushT-2 figure in hand was generated at K=1, so if this moves, the
    records are no longer comparable with the ones the paper already cites.
    """
    env = _env()
    rng_a = np.random.default_rng(7)
    state, goal = env.sample_episode(rng_a)
    got = gen.search_plan(env, state, goal, rng_a, 0.0, 1, 0.35)
    after_search = rng_a.random(4)

    rng_b = np.random.default_rng(7)
    state_b, goal_b = env.sample_episode(rng_b)
    want = reference_plan(env, state_b, goal_b, rng_b, epsilon=0.0)
    after_reference = rng_b.random(4)

    assert np.array_equal(got, want)
    # The stream afterwards matters as much as the plan: a search that drew and discarded a
    # candidate at K=1 would shift every later episode's noise without changing this plan.
    assert np.array_equal(after_search, after_reference)


def test_the_score_is_the_quantised_plan_not_the_continuous_one():
    """The one design decision here, and the quantiser is able to undo a search that ignores it.

    `median_quantisation_block_gap` is 0.0579 against a 0.050 success radius (`PAPER_TODO` row 81),
    so the winner on continuous distance is not the winner on what the shard stores. Measured over
    forty seeds at K=8, the two argmins differ on **21**, so this assertion has somewhere to fail;
    at seed 8 the continuous winner ends 0.1388 from the goal after quantisation against the
    quantised winner's 0.0504.
    """
    env = _env()
    disagreements = 0
    for seed in range(40):
        state, goal, cands = _candidates(env, seed, 8)
        g = np.asarray(goal, dtype=float)[:2]
        d_quant = [gen._quantised_distance(env, state, c, goal) for c in cands]
        d_cont = [float(np.linalg.norm(env.rollout(state, c)[0].block_pose[:2] - g))
                  for c in cands]
        # `search_plan` must see the generator positioned exactly where `_candidates` left off
        # after `sample_episode`, or it draws a different candidate set and the comparison below
        # is against plans it never saw. (It did, the first time this test ran.)
        rng = np.random.default_rng(seed)
        state_r, goal_r = env.sample_episode(rng)
        assert np.array_equal(state_r.block_pose, state.block_pose)
        chosen = gen.search_plan(env, state_r, goal_r, rng, 0.0, 8, 0.35)
        idx = next(i for i, c in enumerate(cands) if np.array_equal(c, chosen))
        assert idx == int(np.argmin(d_quant)), f"seed {seed}: not the quantised argmin"
        disagreements += int(np.argmin(d_quant) != int(np.argmin(d_cont)))
    assert disagreements >= 15, (
        "the two scores agreed almost everywhere, so this test no longer distinguishes them and "
        "its premise needs re-measuring rather than its threshold lowering")


def test_the_search_never_returns_a_worse_plan_than_the_scripted_expert():
    """Candidate 0 is the episode's own plan and ties go to it, so K can only help.

    Without this a larger K could make the data worse on some episodes, and the whole deviation
    rests on the claim that it cannot.
    """
    env = _env()
    for seed in range(12):
        state, goal, cands = _candidates(env, seed, 16)
        baseline = gen._quantised_distance(env, state, cands[0], goal)
        rng = np.random.default_rng(seed)
        state_r, goal_r = env.sample_episode(rng)
        chosen = gen.search_plan(env, state_r, goal_r, rng, 0.0, 16, 0.35)
        assert gen._quantised_distance(env, state, chosen, goal) <= baseline + 1e-12


def test_a_tie_goes_to_the_earliest_candidate():
    """Strict `<` on the comparison, so an equal-scoring later candidate does not displace the
    expert's own plan -- which is what makes K=1 and the monotonicity above exact rather than
    typical."""
    env = _env()
    _state, _goal, cands = _candidates(env, 3, 4)
    calls = {"n": 0}
    real = gen._quantised_distance

    def constant(env_, state_, cont_, goal_):
        calls["n"] += 1
        return 0.5

    gen._quantised_distance = constant
    try:
        rng = np.random.default_rng(3)
        state_r, goal_r = env.sample_episode(rng)
        chosen = gen.search_plan(env, state_r, goal_r, rng, 0.0, 4, 0.35)
    finally:
        gen._quantised_distance = real
    assert calls["n"] >= 2, "the stub was never consulted, so this proves nothing about ties"
    assert np.array_equal(chosen, cands[0])


@pytest.mark.parametrize("best_of", [1, 4])
def test_the_shard_records_which_expert_drew_it(best_of):
    """A shard that does not say whether it was searched cannot be compared with one that was."""
    stats = gen.generate(_env(), 12, 0, 0, 1.0, 0.0, best_of=best_of)["_stats"]
    assert stats["expert_best_of"] == float(best_of)
    assert stats["expert_search_epsilon"] == 0.35


def test_at_best_of_one_the_simulator_is_not_consulted_at_all():
    """The early return is a COST guard, not a correctness one, and this is what holds it.

    Removing `if best_of <= 1: return cont` changes neither the plan nor the generator's stream --
    the candidate loop runs zero times either way -- so every behavioural test above still passes,
    which is exactly what the sabotage showed. What it does change is one extra true-simulator
    rollout per goal-directed episode on every shard ever generated at K=1, which is the whole of
    the existing PushT-2 corpus. A property no test can fail on is a property nobody is keeping, so
    the claim is made in the one currency it is spent in: scoring calls.
    """
    env = _env()
    rng = np.random.default_rng(5)
    state, goal = env.sample_episode(rng)
    calls = {"n": 0}
    real = gen._quantised_distance

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    gen._quantised_distance = counting
    try:
        gen.search_plan(env, state, goal, rng, 0.0, 1, 0.35)
        assert calls["n"] == 0
        calls["n"] = 0
        gen.search_plan(env, state, goal, rng, 0.0, 3, 0.35)
        assert calls["n"] == 3, "K=3 must score the three candidates it draws"
    finally:
        gen._quantised_distance = real

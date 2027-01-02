"""Instruction 111: the closed-loop harness, and the settings it freezes.

Every test here asserts the thing written and not the name it was written from (PROTOCOL item 15):
the budget tests recompute the instruction's own two figures from the expression, the settings tests
read the fields rather than the docstring, and the observation tests compare generator output
against `make_rng` called independently.
"""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.envs.pusht import N_ACTIONS, PushT2, PushTConfig, grid_index
from latentflow.eval.pusht2 import (
    EXECUTE_PER_REPLAN,
    REPLAN_OBS_TAG,
    ClosedLoopStep,
    evaluate_pusht2,
    evaluate_pusht2_closed_loop,
    make_pusht2_episodes,
    replan_observation,
)
from latentflow.eval.pusht2_ladder import (
    CLOSED_LOOP,
    imagined_substeps,
    receding_cem_act_fn,
    true_state_scorer,
    uninformative_scorer,
)
from latentflow.utils.seed import make_rng


@pytest.fixture(scope="module")
def env():
    return PushT2(PushTConfig())


@pytest.fixture(scope="module")
def episodes(env):
    return make_pusht2_episodes(env, 0, n_episodes=2)


def _straight(remaining_to_plan):
    """An act_fn that always plans the no-op over the whole remaining lookahead."""
    def act_fn(step: ClosedLoopStep) -> np.ndarray:
        remaining_to_plan.append((int(step.t), int(step.remaining)))
        return np.full((step.remaining, 2), grid_index(np.zeros(2)), dtype=int)
    return act_fn


# ------------------------------------------------------------------ the frozen settings, section 3
def test_section_3s_settings_are_the_fields_and_not_the_planners_defaults():
    from latentflow.planners.cem import ITERATIONS, SMOOTHING
    assert (CLOSED_LOOP.execute, CLOSED_LOOP.iterations, CLOSED_LOOP.candidates,
            CLOSED_LOOP.elites, CLOSED_LOOP.smoothing) == (2, 6, 64, 16, 0.3)
    assert CLOSED_LOOP.elite_fraction == 0.25
    assert CLOSED_LOOP.n_actions == N_ACTIONS == 25
    # the point of freezing them: they are NOT `cem.py`'s defaults, so a planner built without
    # these settings is a different planner.
    assert (CLOSED_LOOP.iterations, CLOSED_LOOP.smoothing) != (ITERATIONS, SMOOTHING)


def test_the_settings_are_frozen_so_no_arm_can_be_run_at_a_different_one():
    import dataclasses
    with pytest.raises(dataclasses.FrozenInstanceError):
        CLOSED_LOOP.iterations = 12


def test_both_of_the_instructions_own_budget_figures_come_out_of_one_expression():
    # section 5: the ceiling "rolls out 27,648 times an episode" at section 3's settings.
    assert imagined_substeps(16) == 27648
    # section 2: the light setting spent 6,912 imagined sub-steps an episode.
    assert imagined_substeps(16, iterations=3, candidates=32) == 6912
    # and it is the sum over a SHRINKING lookahead, not a per-replan figure times the horizon:
    # 16 + 14 + ... + 2 = 72, never 8 x 16 = 128.
    assert imagined_substeps(16) == 6 * 64 * 72
    assert imagined_substeps(16) != 6 * 64 * 8 * 16


def test_the_budget_the_planner_actually_spends_is_the_one_the_expression_predicts(env, episodes):
    spent: list[int] = []
    act = receding_cem_act_fn(uninformative_scorer(0), env.cfg.n_pushers, budget=spent)
    evaluate_pusht2_closed_loop(episodes[:1], act, env)
    assert sum(spent) == imagined_substeps(env.cfg.horizon)


# ------------------------------------------------------------------------------ the driver's loop
def test_the_lookahead_shrinks_and_every_sub_action_is_executed_exactly_once(env, episodes):
    seen: list[tuple[int, int]] = []
    out = evaluate_pusht2_closed_loop(episodes[:1], _straight(seen), env)
    assert seen == [(0, 16), (2, 14), (4, 12), (6, 10), (8, 8), (10, 6), (12, 4), (14, 2)]
    assert out["n_replans"][0] == 8
    assert out["executed_substeps"][0] == 16
    assert out["plans"][0].reshape(16, 2).shape == (16, 2)


def test_executing_the_whole_plan_at_once_is_the_open_loop_protocol(env, episodes):
    """E = horizon reduces to `evaluate_pusht2` on the identical plan, which is why column 1 and
    column 2 of section 5 are the same quantity under two planners."""
    noop = grid_index(np.zeros(2))
    closed = evaluate_pusht2_closed_loop(episodes, _straight([]), env, execute=16)
    open_loop = evaluate_pusht2(episodes, lambda ep: np.full((16, 2), noop, dtype=int), env)
    for key in ("success", "log_reward", "reward", "displacement"):
        assert np.allclose(np.asarray(closed[key], dtype=float),
                           np.asarray(open_loop[key], dtype=float))
    assert closed["n_replans"].tolist() == [1, 1]


def test_the_recorded_plan_is_exactly_the_plan_that_was_executed(env, episodes):
    """Replaying the recorded plan **the way it was executed** -- E sub-actions at a time, through
    the same state round-trip -- reproduces the driver's state at every replan, exactly.

    This is the claim that matters for RULES R7: the closed-loop row's `plans` column is the thing
    that was run, so a reader can re-execute it.

    **The tolerances are measured and the qualifier belongs beside them (PROTOCOL item 27).** The
    replay tracks the driver's FULL state -- pose, velocity, both pushers -- to 1.6e-14 at every one
    of the eight replans, and the END pose can still differ by 5.3e-6, which is what the frozen
    settings do on episode 0 of eval seed 0 at smoothing 0.1 (sabotage S5). That is not sloppiness
    in the harness: executing the identical two-sub-action chunk from states 2.8e-15 apart produced
    ends 5.3e-6 apart, an amplification of ~2e9 over 100 `mj_step`s, because the trajectory passes
    through a contact the solver resolves onto a different branch. **So this environment's
    acceptance criterion is a tolerance on a maximum and never a hash** -- the same conclusion the
    GRN random-plan control reached at 7.11e-15 for the opposite reason. 5.3e-6 is 1e-4 of the 0.05
    success radius, so a verdict moves only for an episode already within 5e-6 of the boundary.
    """
    seen: list[tuple[int, object]] = []

    def act(step: ClosedLoopStep) -> np.ndarray:
        seen.append((int(step.t), step.state.copy()))
        return inner(step)
    inner = receding_cem_act_fn(true_state_scorer(env), env.cfg.n_pushers)
    out = evaluate_pusht2_closed_loop(episodes[:1], act, env)
    plan = out["plans"][0].reshape(16, 2)
    state = episodes[0].state
    # MEASURED ON TWO MACHINES, and the qualifier belongs in the number (PROTOCOL item 27). The
    # 1e-13 this loop used to carry held on the Mac that wrote it and fails on x86 Linux, in CI and
    # in ORCHESTRATOR's container alike. The cause is the amplification the docstring above already
    # describes -- it is simply NOT CONFINED TO THE END POSE, which is what the first measurement
    # concluded from one machine. Replaying faithfully here: exactly 0.0 through t = 8, then
    # 2.99e-5, 3.55e-5 and 1.04e-4 as the trajectory passes the contact the solver resolves onto a
    # different branch.
    #
    # The bound is relative to the success radius, because that is what can move a verdict: 1.04e-4
    # is 2.1e-3 of the 0.05 radius, and 0.02 radii is ten times the largest faithful deviation seen.
    tol = 0.02 * env.cfg.success_radius
    for t, full in seen:
        for field in ("block_pose", "block_vel", "pusher_pos", "pusher_vel"):
            dev = float(np.abs(np.asarray(getattr(full, field), dtype=float)
                               - np.asarray(getattr(state, field), dtype=float)).max())
            assert dev <= tol, (
                f"replan at t = {t} diverged in {field} by {dev:.3e}, over the {tol:.3e} bound")
        state, _ = env.rollout_discrete(state, plan[t:t + CLOSED_LOOP.execute])
    assert np.allclose(np.asarray(state.block_pose, dtype=float), out["final_block_pose"][0],
                       rtol=0, atol=tol)

    # THE CONTROL BELONGS IN THIS TEST AND NOT BESIDE IT: a loosened tolerance is worth nothing
    # without the measurement that it still rejects a wrong plan. Changing ONE action of sixteen
    # moves the same replay by 1.47e-1 to 1.48 -- the faithful figure is 1.04e-4, so the separation is
    # about 147x at the near end -- and the gap the bound sits in is therefore measured at BOTH
    # ends, which is the only thing that makes relaxing it honest rather than convenient. The 50x
    # asserted below sits well inside that.
    wrong = plan.copy()
    wrong[0, 0] = (int(wrong[0, 0]) + N_ACTIONS // 2) % N_ACTIONS
    state = episodes[0].state
    worst = 0.0
    for t, full in seen:
        # All four fields, as the loop above uses: measuring block_pose alone reads 9.37e-2 where
        # the full state reads 1.47e-1, and a control that is stricter than the assertion it
        # defends is a control that fails for its own reasons.
        worst = max([worst] + [float(np.abs(np.asarray(getattr(full, f), dtype=float)
                                            - np.asarray(getattr(state, f), dtype=float)).max())
                               for f in ("block_pose", "block_vel", "pusher_pos", "pusher_vel")])
        state, _ = env.rollout_discrete(state, wrong[t:t + CLOSED_LOOP.execute])
    assert worst > 50 * tol, (
        f"a plan with one action changed stayed within {worst:.3e} of the executed states, so this "
        f"test's {tol:.3e} bound would accept a plan that was never run")


def test_one_rollout_and_the_executed_segments_agree_to_a_measured_bound(env, episodes):
    """Executing a plan in one call and in `horizon / E` calls are the same trajectory to ~5e-6 in
    block pose, and **not** bit-identical: execution passes through `PushT2._read` / `_load` eight
    times and the contact solver is not exactly invariant to that round-trip.

    The qualifier belongs beside the number (PROTOCOL item 27): 5e-6 is **1e-4 of the 0.05 success
    radius**, so it cannot move a success except on a knife-edge -- but it is why a closed-loop row
    and an open-loop row of the same plan are equal to a tolerance and not to a hash.
    """
    rng = np.random.default_rng(0)
    worst = 0.0
    for ep in episodes:
        for _ in range(3):
            plan = rng.integers(0, N_ACTIONS, size=(16, 2))
            one, _ = env.rollout_discrete(ep.state, plan)
            state = ep.state
            for t in range(0, 16, CLOSED_LOOP.execute):
                state, _ = env.rollout_discrete(state, plan[t:t + CLOSED_LOOP.execute])
            worst = max(worst, float(np.abs(np.asarray(one.block_pose)
                                            - np.asarray(state.block_pose)).max()))
    assert worst < 1e-4 * env.cfg.success_radius


def test_a_short_lookahead_is_refused_rather_than_padded(env, episodes):
    def half(step: ClosedLoopStep) -> np.ndarray:
        return np.zeros((max(1, step.remaining // 2), 2), dtype=int)
    with pytest.raises(ValueError, match="ALL remaining sub-actions"):
        evaluate_pusht2_closed_loop(episodes[:1], half, env)


def test_a_plan_off_the_action_table_is_refused(env, episodes):
    def bad(step: ClosedLoopStep) -> np.ndarray:
        return np.full((step.remaining, 2), N_ACTIONS, dtype=int)
    with pytest.raises(ValueError, match="action table"):
        evaluate_pusht2_closed_loop(episodes[:1], bad, env)


@pytest.mark.parametrize("bad_e", [0, -1, 17])
def test_an_E_that_cannot_make_progress_or_exceeds_the_horizon_is_refused(env, episodes, bad_e):
    with pytest.raises(ValueError, match="sub-actions per replan"):
        evaluate_pusht2_closed_loop(episodes[:1], _straight([]), env, execute=bad_e)


def test_the_no_op_reference_is_measured_from_the_start_on_every_episode(env, episodes):
    out = evaluate_pusht2_closed_loop(episodes, _straight([]), env)
    # the no-op arm IS the no-op plan here, so the two agree exactly -- which is the check that the
    # reference is rolled from `ep.state` and not from wherever the arm ended up.
    assert np.allclose(out["displacement"], out["displacement_noop"])
    assert out["success"].tolist() == out["success_noop"].tolist()


# ------------------------------------------------------- what a planner sees, and what it must not
def test_the_first_observation_is_byte_identical_to_the_open_loop_protocols(env, episodes):
    ep = episodes[0]
    assert np.array_equal(replan_observation(ep, ep.state, 0), ep.o_0)
    assert np.array_equal(ep.o_0, ep.state.observe(make_rng(ep.eval_seed, "obs", ep.index),
                                                   ep.sigma))


def test_a_later_replans_observation_is_that_steps_own_shared_stream(env, episodes):
    ep = episodes[0]
    mid, _ = env.rollout_discrete(ep.state, np.full((2, 2), grid_index(np.zeros(2)), dtype=int))
    got = replan_observation(ep, mid, 2)
    want = mid.observe(make_rng(ep.eval_seed, REPLAN_OBS_TAG, ep.index, 2), ep.sigma)
    assert np.array_equal(got, want)
    # a different replan is a different draw, and a different episode is a different draw
    assert not np.array_equal(got, mid.observe(
        make_rng(ep.eval_seed, REPLAN_OBS_TAG, ep.index, 4), ep.sigma))


def test_the_step_shows_both_the_true_state_and_the_observation_and_they_differ(env, episodes):
    seen: list[ClosedLoopStep] = []

    def act_fn(step: ClosedLoopStep) -> np.ndarray:
        seen.append(step)
        return np.full((step.remaining, 2), grid_index(np.zeros(2)), dtype=int)
    evaluate_pusht2_closed_loop(episodes[:1], act_fn, env)
    assert len(seen) == 8
    exact = seen[0].state.observe(None, 0.0)
    assert not np.array_equal(seen[0].obs, exact), (
        "sigma is 0.01, so the observation a world model reads is not the exact state; if these "
        "agree the arm is being handed the oracle's input")
    assert np.allclose(seen[0].obs, exact, atol=0.2)


def test_the_floor_and_the_ceiling_differ_only_in_the_scorer(env, episodes):
    """RULES R2: the floor is the arm's own protocol, budget and proposals with the scorer replaced.
    Measured as the budget spent, which is the thing R8 says to compare."""
    a, b = [], []
    evaluate_pusht2_closed_loop(
        episodes[:1], receding_cem_act_fn(true_state_scorer(env), 2, budget=a), env)
    evaluate_pusht2_closed_loop(
        episodes[:1], receding_cem_act_fn(uninformative_scorer(0), 2, budget=b), env)
    assert a == b == [64 * r for r in range(16, 0, -2) for _ in range(6)]


def test_the_floor_carries_no_information_about_the_episode(env, episodes):
    """Its scores do not depend on the plans it is scoring, which is what 'no information' means."""
    score = uninformative_scorer(0)
    step = ClosedLoopStep(episode=episodes[0], t=0, remaining=16, state=episodes[0].state,
                          obs=episodes[0].o_0, goal=episodes[0].goal)
    plans = np.zeros((4, 16, 2), dtype=int)
    first = score(step, plans)
    assert first.shape == (4,)
    # THE load-bearing assertion, and the earlier version of this test could not make it: two
    # scorers at the SAME call index, given DIFFERENT plans, must return the same numbers. The
    # first version compared two consecutive calls on one scorer, which differ because the call
    # counter advances -- so it passed whatever the scorer did with `plans`, and sabotage S6 (a
    # 1e-9 term in the plan's own sum) went through it undetected. An instrument that cannot
    # disagree and a check that cannot fail are the same defect (PROTOCOL item 30).
    other = uninformative_scorer(0)(step, np.full((4, 16, 2), 7, dtype=int))
    assert np.array_equal(first, other), (
        "the floor's scores moved when only the PLANS changed, so the scorer carries information "
        "about what it is ranking and is not a floor (RULES R2)")
    # and a different episode, or a different replan, is a different draw
    later = ClosedLoopStep(episode=step.episode, t=2, remaining=14, state=step.state,
                           obs=step.obs, goal=step.goal)
    assert not np.array_equal(first, uninformative_scorer(0)(later, plans[:, :14]))
    assert np.array_equal(first, uninformative_scorer(0)(step, plans)), (
        "the floor must be reproducible from its seed")


def test_the_ceiling_ranks_by_the_true_simulators_reward(env, episodes):
    score = true_state_scorer(env)
    step = ClosedLoopStep(episode=episodes[0], t=0, remaining=16, state=episodes[0].state,
                          obs=episodes[0].o_0, goal=episodes[0].goal)
    rng = np.random.default_rng(0)
    plans = rng.integers(0, N_ACTIONS, size=(6, 16, 2))
    got = score(step, plans)
    want = [float(env.log_reward(env.rollout_discrete(episodes[0].state, p)[0], episodes[0].goal))
            for p in plans]
    assert np.allclose(got, want)


def test_the_default_E_is_the_frozen_one(env, episodes):
    seen_default, seen_explicit = [], []
    evaluate_pusht2_closed_loop(episodes[:1], _straight(seen_default), env)
    evaluate_pusht2_closed_loop(episodes[:1], _straight(seen_explicit), env,
                               execute=EXECUTE_PER_REPLAN)
    assert seen_default == seen_explicit
    assert EXECUTE_PER_REPLAN == CLOSED_LOOP.execute == 2


# ---------------------------------------------------- the learned column's adapter, section 5
def test_the_model_scorer_reads_the_observation_and_never_the_true_state(env, episodes,
                                                                         monkeypatch):
    """The ceiling's input is the exact state and an arm's is a noisy observation of it. With named
    fields the choice is visible; this asserts which one the adapter actually takes."""
    import torch

    from latentflow.eval.pusht2_ladder import model_scorer
    from latentflow.planners import interface

    encoded: list[np.ndarray] = []

    def fake_encode(model, o_0, device=None):
        encoded.append(np.asarray(o_0).reshape(-1).copy())
        return torch.zeros(1, 4)

    monkeypatch.setattr(interface, "encode_profile", fake_encode)

    def goal_log_r(z0, plans, goal):
        return torch.zeros(plans.shape[0], dtype=torch.float64)

    ep = episodes[0]
    mid, _ = env.rollout_discrete(ep.state, np.full((2, 2), grid_index(np.zeros(2)), dtype=int))
    step = ClosedLoopStep(episode=ep, t=2, remaining=14, state=mid,
                          obs=replan_observation(ep, mid, 2), goal=ep.goal)
    out = model_scorer(object(), goal_log_r)(step, np.zeros((5, 14, 2), dtype=int))

    assert out.shape == (5,)
    assert len(encoded) == 1
    assert np.array_equal(encoded[0], np.asarray(step.obs).reshape(-1)), (
        "the adapter encoded something other than `step.obs`")
    assert not np.array_equal(encoded[0], mid.observe(None, 0.0)), (
        "the adapter was handed the exact state, which is the oracle ceiling's input and no arm's")


def test_one_batched_call_per_cem_iteration_and_not_one_per_candidate(env, episodes):
    """RULES R8 again, in the unit section 5 prices the learned column in: 64 candidates are ONE
    call, so an episode is `iterations x replans` = 48 batched forwards, not 27,648 rollouts."""
    from latentflow.eval.pusht2_ladder import CLOSED_LOOP as S

    calls: list[int] = []

    def counting(step: ClosedLoopStep, plans: np.ndarray) -> np.ndarray:
        calls.append(len(plans))
        return np.zeros(len(plans))
    act = receding_cem_act_fn(counting, env.cfg.n_pushers)
    evaluate_pusht2_closed_loop(episodes[:1], act, env)
    assert len(calls) == S.iterations * (env.cfg.horizon // S.execute) == 48
    assert set(calls) == {S.candidates}

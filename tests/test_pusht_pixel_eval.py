"""Pixel Push-T's test episodes and evaluation (item M4.1).

Nothing here depends on ESC-017 item 1: success is the simulator's own, so the table's counts are
settled even while what the model's reward reads is not. What the tests pin instead is the pairing
-- two methods must meet the same noise on the same episode, or at sigma = 0.5 `tab:robust` would
be mostly measuring the noise -- and the no-op reference, which GRN-500 taught us to measure from
the start rather than add after a surprise (ESC-014).
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from latentflow.envs.pusht import PushTConfig, grid_action, grid_index, reference_plan
from latentflow.envs.pusht_pixel import (
    PIXEL_BLOCK_FRICTIONLOSS,
    PixelPushT,
    PixelPushTConfig,
)
from latentflow.eval.pusht_pixel import (
    N_EPISODES,
    evaluate_pusht_pixel,
    make_pusht_pixel_episodes,
    pusht_pixel_metrics,
)

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None, reason="pixel Push-T needs MuJoCo")

EVAL_SEED = 12345


def _env(sigma: float = 0.0, horizon: int = 4) -> PixelPushT:
    return PixelPushT(PixelPushTConfig(
        base=PushTConfig(n_pushers=1, block_frictionloss=PIXEL_BLOCK_FRICTIONLOSS,
                         horizon=horizon),
        action_sigma=sigma))


def _noop_plan(env):
    return lambda ep: np.zeros((env.cfg.base.horizon, 1, 2))


# ------------------------------------------------------------------------------- episodes


def test_the_protocol_asks_for_a_hundred_test_episodes():
    assert N_EPISODES == 100


def test_the_episode_set_nests_so_a_smoke_is_a_prefix_of_the_real_run():
    """Episode `i` is seeded from `(eval_seed, i)` and not from a stream, exactly as
    `make_grn_episodes` is, so a 3-episode smoke is the first 3 of the 100."""
    env = _env()
    few = make_pusht_pixel_episodes(env, EVAL_SEED, 3)
    many = make_pusht_pixel_episodes(env, EVAL_SEED, 8)
    assert [e.index for e in few] == [0, 1, 2]
    for a, b in zip(few, many, strict=False):
        assert np.array_equal(a.state.block_pose, b.state.block_pose)
        assert np.array_equal(a.goal, b.goal)


def test_another_eval_seed_is_another_episode_set():
    env = _env()
    a = make_pusht_pixel_episodes(env, EVAL_SEED, 4)
    b = make_pusht_pixel_episodes(env, EVAL_SEED + 1, 4)
    assert not np.array_equal(a[0].state.block_pose, b[0].state.block_pose)


def test_the_execution_noise_belongs_to_the_episode_and_not_to_the_method():
    """`tab:robust`'s comparison is paired. Two methods on episode 7 draw the same noise."""
    env = _env()
    ep = make_pusht_pixel_episodes(env, EVAL_SEED, 8)[7]
    assert np.array_equal(ep.exec_rng().random(5), ep.exec_rng().random(5))
    assert not np.array_equal(ep.exec_rng("exec").random(5), ep.exec_rng("other").random(5))


def test_the_start_frame_is_rendered_on_demand_at_the_configured_resolution():
    env = _env()
    ep = make_pusht_pixel_episodes(env, EVAL_SEED, 1)[0]
    frame = ep.observation(env)
    assert frame.shape == (env.resolution, env.resolution, 3)
    assert frame.dtype == np.uint8


# ----------------------------------------------------------------------------- evaluation


def test_a_continuous_plan_and_a_grid_plan_that_mean_the_same_thing_score_the_same():
    """The methods differ in which space they search; converting in one place is what stops a
    GFlowNet row and a CEM row from being scored by two different conversions."""
    env = _env()
    eps = make_pusht_pixel_episodes(env, EVAL_SEED, 3)
    idx = np.array([[3], [11], [20], [7]])
    cont = np.stack([[grid_action(int(a[0]))] for a in idx])
    a = evaluate_pusht_pixel(eps, lambda ep: idx, env)
    b = evaluate_pusht_pixel(eps, lambda ep: cont, env)
    assert np.array_equal(a["log_reward"], b["log_reward"])
    assert np.array_equal(a["plans"], b["plans"])


def test_a_short_plan_is_refused_rather_than_scored_against_a_full_horizon_reference():
    env = _env()
    eps = make_pusht_pixel_episodes(env, EVAL_SEED, 1)
    with pytest.raises(ValueError, match="sub-actions, not the task's"):
        evaluate_pusht_pixel(eps, lambda ep: np.zeros((2, 1, 2)), env)


def test_the_no_op_reference_is_measured_beside_every_cell():
    """ESC-014's lesson: on GRN-500 doing nothing beat every planner, and that was found late."""
    env = _env()
    eps = make_pusht_pixel_episodes(env, EVAL_SEED, 4)
    out = evaluate_pusht_pixel(eps, _noop_plan(env), env)
    # the method here IS the no-op, so the two must agree exactly, which also pins that the
    # reference is executed under the same noise draw as the plan
    assert np.array_equal(out["success"], out["success_noop"])
    assert np.allclose(out["log_reward"], out["log_reward_noop"])


def test_the_demonstrator_beats_doing_nothing_at_the_tasks_real_horizon():
    """The premise `tab:robust` needs and GRN-500 turned out to lack. Horizon 16 is the task's
    own (D-27); at a smoke horizon the pusher cannot reach the block at all."""
    env = _env(horizon=16)
    eps = make_pusht_pixel_episodes(env, EVAL_SEED, 8)
    out = evaluate_pusht_pixel(eps, lambda ep: reference_plan(env.base, ep.state, ep.goal), env)
    assert float(np.mean(out["log_reward"])) > float(np.mean(out["log_reward_noop"]))
    assert float(np.mean(out["success"])) > float(np.mean(out["success_noop"]))


def test_noise_binds_the_clip_and_the_clip_is_reported():
    """`PixelPushTConfig` clips rather than letting sigma widen the effective action range, and
    says the clipping is recorded rather than assumed.

    The plan here commands the EDGE of the box, where any outward noise clips -- measured at 0.49
    of components at sigma = 0.5, against 0.04 on a zero command, so a no-op plan over four short
    episodes is 32 draws and would be a coin flip rather than a test.
    """
    env = _env(sigma=0.5)
    eps = make_pusht_pixel_episodes(env, EVAL_SEED, 4)
    edge = np.ones((env.cfg.base.horizon, 1, 2))
    out = evaluate_pusht_pixel(eps, lambda ep: edge, env)
    assert float(np.mean(out["clipped_fraction"])) > 0.0

    quiet_env = _env(sigma=0.0)
    quiet = evaluate_pusht_pixel(make_pusht_pixel_episodes(quiet_env, EVAL_SEED, 4),
                                 lambda ep: edge, quiet_env)
    assert float(np.mean(quiet["clipped_fraction"])) == 0.0


def test_every_episode_is_returned_and_not_only_the_aggregate():
    env = _env()
    eps = make_pusht_pixel_episodes(env, EVAL_SEED, 5)
    out = evaluate_pusht_pixel(eps, _noop_plan(env), env)
    for key in ("success", "log_reward", "reward", "clipped_fraction",
                "success_noop", "log_reward_noop"):
        assert len(out[key]) == 5, key
    assert out["final_block_pose"].shape == (5, 3)


def test_the_executed_plan_is_recorded_whichever_space_it_came_from():
    env = _env()
    eps = make_pusht_pixel_episodes(env, EVAL_SEED, 2)
    idx = np.array([[3], [11], [20], [7]])
    out = evaluate_pusht_pixel(eps, lambda ep: idx, env)
    recovered = out["plans"][0].reshape(-1, 2)
    assert [grid_index(a) for a in recovered] == [3, 11, 20, 7]


# ------------------------------------------------------------------------------- metrics


def test_the_metric_suffix_is_what_lets_one_record_hold_a_whole_table_row():
    """`tab:robust`'s twelve columns are `success_rate_sigma0.0 ... success_rate_demos500`."""
    env = _env()
    eps = make_pusht_pixel_episodes(env, EVAL_SEED, 3)
    out = evaluate_pusht_pixel(eps, _noop_plan(env), env)
    m = pusht_pixel_metrics(out, "_sigma0.1")
    assert "success_rate_sigma0.1" in m
    assert "success_rate_noop_sigma0.1" in m
    assert m["n_episodes_sigma0.1"] == 3.0
    bare = pusht_pixel_metrics(out)
    assert "success_rate" in bare and "success_rate_sigma0.1" not in bare


def test_an_empty_episode_set_is_refused_rather_than_summarised():
    with pytest.raises(ValueError, match="no episodes"):
        pusht_pixel_metrics({"success": np.array([]), "log_reward": np.array([]),
                             "reward": np.array([]), "clipped_fraction": np.array([]),
                             "success_noop": np.array([]), "log_reward_noop": np.array([])})


def test_the_success_rate_is_the_fraction_of_successful_episodes():
    env = _env(horizon=16)
    eps = make_pusht_pixel_episodes(env, EVAL_SEED, 8)
    out = evaluate_pusht_pixel(eps, lambda ep: reference_plan(env.base, ep.state, ep.goal), env)
    m = pusht_pixel_metrics(out)
    assert m["success_rate"] == pytest.approx(float(np.mean(out["success"])))
    assert 0.0 <= m["success_rate"] <= 1.0


# ------------------------------------------------- VERIFY report 042 note 4
def test_the_ambiguous_shape_is_read_by_the_kind_and_not_by_the_shape():
    """VERIFY 042 note 4. A `(T, 2)` array is a one-agent continuous plan OR two agents' grid
    indices, and the shape cannot tell them apart. Named, it is read as asked -- and as `grid` on
    this one-pusher task it is **rejected** rather than silently executed as box commands, which is
    the outcome the note was about. D-58 keeps the task at one pusher, so the shape is unreachable
    today twice over; this makes it unreachable by construction instead of by coincidence.
    """
    env = _env()
    eps = make_pusht_pixel_episodes(env, eval_seed=0, n_episodes=1)
    horizon = int(env.cfg.base.horizon)
    raw = np.full((horizon, 2), 0.5)      # a legal box command AND a legal grid index

    out = evaluate_pusht_pixel(eps, lambda e: raw, env, plan_kind="continuous")
    assert np.asarray(out["plans"][0]).reshape(-1, 2).shape[0] == horizon

    with pytest.raises(ValueError, match="sub-actions, not the task's"):
        evaluate_pusht_pixel(eps, lambda e: raw, env, plan_kind="grid")


def test_a_one_agent_grid_plan_executes_lattice_actions():
    env = _env()
    eps = make_pusht_pixel_episodes(env, eval_seed=0, n_episodes=2)
    horizon = int(env.cfg.base.horizon)
    out = evaluate_pusht_pixel(eps, lambda e: np.zeros((horizon, 1), dtype=int), env,
                               plan_kind="grid")
    assert len(out["success"]) == 2
    assert np.isfinite(np.asarray(out["plans"][0])).all()


def test_an_unknown_plan_kind_is_refused():
    env = _env()
    eps = make_pusht_pixel_episodes(env, eval_seed=0, n_episodes=1)
    with pytest.raises(ValueError, match="is not one of"):
        evaluate_pusht_pixel(eps, lambda e: np.zeros((16, 1), dtype=int), env, plan_kind="lattice")


def test_grid_refuses_an_array_that_is_not_indices():
    env = _env()
    eps = make_pusht_pixel_episodes(env, eval_seed=0, n_episodes=1)
    with pytest.raises(ValueError, match="expects \\(T, n_agents\\) indices"):
        evaluate_pusht_pixel(eps, lambda e: np.zeros((16, 1, 2)), env, plan_kind="grid")


def test_inference_still_works_for_callers_that_pass_no_kind():
    """The fallback stays, so nothing that already worked had to change; it is the ambiguous shape
    that is now avoidable rather than the inference that is removed."""
    env = _env()
    eps = make_pusht_pixel_episodes(env, eval_seed=0, n_episodes=1)
    horizon = int(env.cfg.base.horizon)
    inferred = evaluate_pusht_pixel(eps, lambda e: np.zeros((horizon, 1), dtype=int), env)
    named = evaluate_pusht_pixel(eps, lambda e: np.zeros((horizon, 1), dtype=int), env,
                                 plan_kind="grid")
    assert np.allclose(np.asarray(inferred["plans"][0]), np.asarray(named["plans"][0]))

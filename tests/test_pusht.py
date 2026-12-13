"""PushT-2 and its mirror-symmetric variant (item M2.4)."""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.envs.pusht import (
    BLOCK_MASS,
    GRID,
    N_ACTIONS,
    PUSHER_RADIUS,
    SUCCESS_RADIUS,
    PushT2,
    PushTConfig,
    PushTState,
    grid_action,
    grid_index,
    mirror_goal,
    mirror_plan,
    mirror_state,
    reference_plan,
)

pytest.importorskip("mujoco")


@pytest.fixture(scope="module")
def env() -> PushT2:
    return PushT2()


# ------------------------------------------------------------------------- stated constants
def test_the_stated_constants_are_what_the_model_uses(env: PushT2) -> None:
    assert env.cfg.block_mass == BLOCK_MASS == 1.8          # app:tasks
    assert env.cfg.n_pushers == 2
    assert SUCCESS_RADIUS == 0.05                           # app:metrics
    assert env.cfg.obs_noise == 0.01                        # "noise N(0,0.01 I)"
    total = sum(env.model.body_mass[env.model.geom_bodyid[g]]
                for g in range(env.model.ngeom)
                if env.model.geom(g).name in ("bar", "stem")) / 2
    assert total == pytest.approx(BLOCK_MASS, rel=1e-6)     # both geoms are one body


def test_the_action_grid_is_five_by_five(env: PushT2) -> None:
    assert GRID == (-1.0, -0.5, 0.0, 0.5, 1.0) and N_ACTIONS == 25
    assert np.allclose(grid_action(0), [-1.0, -1.0])
    assert np.allclose(grid_action(12), [0.0, 0.0])
    assert np.allclose(grid_action(24), [1.0, 1.0])
    assert all(grid_index(grid_action(i)) == i for i in range(N_ACTIONS))
    with pytest.raises(ValueError, match="outside"):
        grid_action(25)


def test_actions_outside_the_box_are_refused(env: PushT2) -> None:
    state, _ = env.sample_episode(np.random.default_rng(0))
    with pytest.raises(ValueError, match=r"\[-1,1\]"):
        env.step(state, np.array([[1.5, 0.0], [0.0, 0.0]]))


# ------------------------------------------------------------------------------- dynamics
def test_a_pusher_moves_at_the_commanded_velocity(env: PushT2) -> None:
    """The action is a velocity command, so a sub-action at `|a| = 1` travels `max_speed *
    frame_skip * dt` -- once the pusher is up to speed. It is not kinematic: `pusher_force` caps
    the acceleration, which is what makes two pushers stronger than one, so the *first* sub-action
    out of rest covers less. This test is also what catches an actuator `ctrlrange` that clips
    `max_speed`: with the range at +-1 the pusher topped out at 1.0 and travelled 0.073.
    """
    state = PushTState(block_pose=np.array([0.4, 0.4, 0.0]), block_vel=np.zeros(3),
                       pusher_pos=np.array([[-0.45, 0.0], [-0.45, 0.2]]),
                       pusher_vel=np.zeros((2, 2)))
    reach = env.cfg.max_speed * env.cfg.frame_skip * env.cfg.timestep
    first = env.step(state, np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert 0.4 * reach < first.pusher_pos[0, 0] - state.pusher_pos[0, 0] < reach
    assert np.allclose(first.pusher_pos[1], state.pusher_pos[1], atol=1e-6)
    second = env.step(first, np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert second.pusher_pos[0, 0] - first.pusher_pos[0, 0] == pytest.approx(reach, rel=0.05)
    assert second.pusher_vel[0, 0] == pytest.approx(env.cfg.max_speed, rel=0.05)


def test_the_pushers_make_contact_and_move_the_block(env: PushT2) -> None:
    """Contact is the whole point of simulating this in MuJoCo: a pusher must not pass through."""
    state = PushTState(block_pose=np.zeros(3), block_vel=np.zeros(3),
                       pusher_pos=np.array([[-0.10, -0.03], [-0.10, 0.09]]),
                       pusher_vel=np.zeros((2, 2)))
    end, _ = env.rollout(state, np.tile([[1.0, 0.0], [1.0, 0.0]], (10, 1, 1)))
    assert end.block_pose[0] > 0.05                         # pushed along +x
    assert abs(end.block_pose[1]) < 0.05                    # and not sideways
    # the pushers are still behind the block, not inside it
    assert (end.pusher_pos[:, 0] < end.block_pose[0] + 0.12 + PUSHER_RADIUS).all()


def test_two_pushers_move_the_block_further_than_one() -> None:
    """The mechanism behind "one pusher cannot succeed in the step budget": twice the force."""
    travel = []
    for n in (1, 2):
        env = PushT2(PushTConfig(n_pushers=n))
        state = PushTState(block_pose=np.zeros(3), block_vel=np.zeros(3),
                           pusher_pos=np.array([[-0.10, -0.03], [-0.10, 0.09]])[:n],
                           pusher_vel=np.zeros((n, 2)))
        end, _ = env.rollout(state, np.tile([[1.0, 0.0]] * n, (10, 1, 1)))
        travel.append(float(end.block_pose[0]))
    assert travel[1] > 1.5 * travel[0]


def _best_of_search_sr(n_pushers: int, episodes: int, k: int, seed: int = 0) -> float:
    """Success rate of a best-of-`k` search over perturbed reference plans.

    `app:metrics` defines this task's `R*` as "the best-known reward: the maximum over all methods
    of a 10x-budget search", so a search -- not one planner -- is what "cannot succeed" is about.
    """
    env = PushT2(PushTConfig(n_pushers=n_pushers))
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(episodes):
        state, goal = env.sample_episode(rng)
        for j in range(k):
            plan = (reference_plan(env, state, goal) if j == 0
                    else reference_plan(env, state, goal, rng=rng, epsilon=0.35))
            end, _ = env.rollout(state, plan)
            if env.success(end, goal):
                hits += 1
                break
    return hits / episodes


def test_one_pusher_cannot_succeed_but_two_can() -> None:
    """`app:tasks`, verbatim: "block mass 1.8 (one pusher cannot succeed in the step budget)".

    The constants that make this true are calibrated, not stated (D-27), and the mechanism is
    Coulomb friction: one pusher's force limit is below the block's breakaway threshold and two
    pushers' sum is above it, so one pusher cannot move the block at all. Measured over a much
    larger search than this test can afford -- 60 episodes x 192 plans,
    `scripts/diagnose_pusht.py --mode sr`, written to `results/_smoke/pusht-calibration/` --
    one pusher never succeeds and never comes nearer than 0.1173 against the 0.05 radius, while
    two pushers succeed on 0.700. Here it is a cheap regression test on the same quantity.
    """
    assert _best_of_search_sr(1, episodes=12, k=24) == 0.0
    # 0.25, not 0.700: this test can afford k=24 rather than k=192, and the search's success
    # rate rises with its budget (measured 0.333 at k=24, 0.417 at k=48, 0.700 at k=192)
    assert _best_of_search_sr(2, episodes=12, k=24) >= 0.25


def test_the_goal_band_sits_between_what_one_and_two_pushers_can_reach() -> None:
    """Why the goal band is a config field (D-27): it is the half of the calibration that keeps
    one pusher out and lets two in. A straight push from a standing start is a lower bound on
    each reach -- the search above does better with a run-up -- so this checks the ordering that
    has to hold, not the measured margins.
    """
    cfg = PushTConfig()
    reach = []
    for n in (1, 2):
        env = PushT2(PushTConfig(n_pushers=n))
        ys = [0.0] if n == 1 else [-0.045, 0.045]
        state = PushTState(block_pose=np.zeros(3), block_vel=np.zeros(3),
                           pusher_pos=np.array([[-0.10, y] for y in ys]),
                           pusher_vel=np.zeros((n, 2)))
        end, _ = env.rollout(state, np.tile([[1.0, 0.0]] * n, (cfg.horizon, 1, 1)))
        reach.append(float(end.block_pose[0]))
    # one pusher's straight push cannot bring the block within the radius of the *nearest* goal
    assert reach[0] + cfg.success_radius < cfg.goal_min
    assert cfg.goal_min <= cfg.goal_max
    # and two pushers clear the near edge of the band from a standing start, before any run-up
    assert reach[1] >= cfg.goal_min


def test_the_block_stays_in_the_arena(env: PushT2) -> None:
    rng = np.random.default_rng(1)
    state, _ = env.sample_episode(rng)
    end, _ = env.rollout(state, rng.uniform(-1, 1, size=(env.cfg.horizon, 2, 2)))
    assert np.abs(end.block_pose[:2]).max() < 0.5
    assert np.abs(end.pusher_pos).max() < 0.5


def test_rollout_discrete_matches_the_grid(env: PushT2) -> None:
    state, _ = env.sample_episode(np.random.default_rng(2))
    plan = np.array([[12, 24], [0, 12], [24, 0]])
    a, _ = env.rollout_discrete(state, plan)
    b, _ = env.rollout(state, np.stack([[grid_action(i) for i in row] for row in plan]))
    assert np.allclose(a.block_pose, b.block_pose)


# -------------------------------------------------------------------------- the observation
def test_the_observation_lists_pose_velocity_and_pusher_positions(env: PushT2) -> None:
    state, _ = env.sample_episode(np.random.default_rng(3))
    obs = state.observe()
    assert obs.shape == (7 + 2 * 2,)
    x, y, c, s = obs[:4]
    assert (x, y) == pytest.approx(tuple(state.block_pose[:2]), abs=1e-6)
    assert np.arctan2(s, c) == pytest.approx(state.block_pose[2], abs=1e-5)
    assert obs.dtype == np.float32


def test_observation_noise_is_off_unless_an_rng_is_given(env: PushT2) -> None:
    state, _ = env.sample_episode(np.random.default_rng(4))
    assert np.array_equal(state.observe(), state.observe())
    noisy = state.observe(np.random.default_rng(0), env.cfg.sigma)
    assert not np.array_equal(noisy, state.observe())
    # D-40 (ESC-005 answered, instruction 011): `N(0, sigma I)` is a standard deviation
    # wherever app:tasks writes it, so PushT-2's observation noise has sd 0.01, not 0.1.
    assert PushTConfig().noise_is_variance is False
    assert env.cfg.sigma == pytest.approx(0.01)
    assert PushTConfig(noise_is_variance=True).sigma == pytest.approx(0.1)   # literal reading


# ------------------------------------------------------------------------- mirror symmetry
def test_mirroring_twice_is_the_identity(env: PushT2) -> None:
    state, goal = env.sample_episode(np.random.default_rng(5))
    back = mirror_state(mirror_state(state))
    assert np.allclose(np.sort(back.pusher_pos, axis=0), np.sort(state.pusher_pos, axis=0))
    assert np.allclose(back.block_pose, state.block_pose)
    assert np.allclose(mirror_goal(mirror_goal(goal)), goal)
    plan = np.random.default_rng(6).uniform(-1, 1, size=(4, 2, 2))
    assert np.allclose(mirror_plan(mirror_plan(plan)), plan)


def test_a_symmetric_episode_is_its_own_mirror_image(env: PushT2) -> None:
    state, goal = env.sample_episode_symmetric_check = env.sample_symmetric_episode(
        np.random.default_rng(7))
    m = mirror_state(state)
    assert np.allclose(m.block_pose, state.block_pose, atol=1e-12)
    assert np.allclose(np.sort(m.pusher_pos, axis=0), np.sort(state.pusher_pos, axis=0))
    assert np.allclose(mirror_goal(goal), goal, atol=1e-12)


def test_mirror_image_plans_have_equal_value_on_a_symmetric_episode(env: PushT2) -> None:
    """E9's premise, verbatim: "start states reflected so that the two mirror-image pushing
    solutions have equal value". If this fails, E9 measures nothing.

    The tolerance is 1e-5 arena widths, not exact: MuJoCo's constraint solver visits contacts in
    a fixed order, so a reflected scene is solved in a different order and the two rollouts agree
    only to solver precision (measured here: 2.4e-6, i.e. 5e-5 of the 0.05 success radius). The
    symmetry E9 needs is of *value*, which holds to 1e-6 in log-reward.
    """
    rng = np.random.default_rng(8)
    for _ in range(5):
        state, goal = env.sample_symmetric_episode(rng)
        plan = rng.uniform(-1, 1, size=(env.cfg.horizon, 2, 2))
        left, _ = env.rollout(state, plan)
        right, _ = env.rollout(state, mirror_plan(plan))
        assert env.log_reward(left, goal) == pytest.approx(env.log_reward(right, goal), abs=1e-6)
        assert left.block_pose[0] == pytest.approx(-right.block_pose[0], abs=1e-5)


# ---------------------------------------------------------------------- the reference plan
def test_reference_plan_is_in_the_action_box_and_open_loop(env: PushT2) -> None:
    rng = np.random.default_rng(9)
    state, goal = env.sample_episode(rng)
    plan = reference_plan(env, state, goal)
    assert plan.shape == (env.cfg.horizon, 2, 2)
    assert np.abs(plan).max() <= 1.0 + 1e-12
    assert np.array_equal(plan, reference_plan(env, state, goal))      # no hidden randomness


def test_reference_plan_pushes_the_block_towards_the_goal(env: PushT2) -> None:
    rng = np.random.default_rng(10)
    closer = 0
    for _ in range(12):
        state, goal = env.sample_episode(rng)
        end, _ = env.rollout(state, reference_plan(env, state, goal))
        before = np.linalg.norm(state.block_pose[:2] - goal)
        after = np.linalg.norm(end.block_pose[:2] - goal)
        closer += int(after < before)
    assert closer >= 9


def test_reference_plan_of_a_symmetric_episode_is_its_own_mirror_image(env: PushT2) -> None:
    """The reference push on the axis is symmetric, which is what makes the two solutions tie."""
    state, goal = env.sample_symmetric_episode(np.random.default_rng(11))
    plan = reference_plan(env, state, goal)
    assert np.allclose(np.abs(mirror_plan(plan)), np.abs(plan), atol=1e-12)


def test_the_result_record_carries_the_mujoco_version_that_produced_it() -> None:
    """VERIFY report 013 note 5: a PushT-2 number depends on the physics engine's version.

    One minimum distance moved in the third decimal between the MuJoCo VERIFY ran and the pinned
    one, so the version has to travel with the record, like torch's does. `pyproject.toml` pins
    `mujoco==4.1.0`; this test is what notices if a record ever stops saying which engine ran.
    """
    import mujoco

    from latentflow.eval.timing import device_report

    report = device_report()
    assert report["mujoco"] == mujoco.__version__

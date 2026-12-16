"""Item M3.5: pixel Push-T — the 64x64 renderer, the action-noise sweep, the demo sets.

Two groups of tests here answer two different questions.

The first is whether the **renderer** reproduces the MJCF's geometry: the T is two boxes whose sizes
are fixed multiples of `STEM_WIDTH`, so its area, extents and centroid in the image are all
computable in closed form and checked against the raster rather than eyeballed. Nothing is compared
against a MuJoCo render; the model declares no camera, so that comparison would be against a default
free camera's framing.

The second is whether the **task can be solved at all**. As pre-registered it could not: ESC-015,
and the two tests that asserted that infeasibility deliberately, so that a blocker which stopped
being true would fail loudly rather than sit green. It has stopped being true. Vincent resolved
ESC-015 on 2026-12-16 by recalibrating `block_frictionloss` for this task (D-52, DEV-013), so those
tests are now their mirror image: they pin the chosen value, check that one pusher can reach the
nearest goal with it, and check that PushT-2's own 4.3 is untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from latentflow.envs.pusht import PUSHER_RADIUS, STEM_WIDTH, PushTConfig, PushTState
from latentflow.envs.pusht_pixel import (
    ACTION_NOISE_LEVELS,
    BACKGROUND_RGB,
    BLOCK_RGB,
    DEMO_COUNTS,
    PIXEL_BLOCK_FRICTIONLOSS,
    PIXEL_RESOLUTION,
    PUSHER_RGB,
    WALL_RGB,
    Demonstration,
    PixelPushT,
    PixelPushTConfig,
    demonstration_images,
    make_demonstrations,
    single_pusher_can_move_block,
)
from latentflow.utils.seed import make_rng

W = STEM_WIDTH
# The T's true area, from the MJCF: bar 4w x 1w plus stem 1w x 3w, which share no interior.
BLOCK_AREA = (4 * W) * W + W * (3 * W)
PIXEL_AREA = (1.0 / PIXEL_RESOLUTION) ** 2


@pytest.fixture(scope="module")
def env() -> PixelPushT:
    return PixelPushT()


def centred(pose=(0.0, 0.0, 0.0)) -> PushTState:
    return PushTState(block_pose=np.array(pose, dtype=float), block_vel=np.zeros(3),
                      pusher_pos=np.array([[-0.45, -0.45]]), pusher_vel=np.zeros((1, 2)))


# --------------------------------------------------------------------------------------------
# the pre-registered constants
# --------------------------------------------------------------------------------------------


def test_the_sweep_values_are_the_appendix_ones():
    assert PIXEL_RESOLUTION == 64                                   # D-4: "64x64 RGB"
    assert ACTION_NOISE_LEVELS == (0.0, 0.1, 0.2, 0.3, 0.5)
    assert DEMO_COUNTS == (1, 5, 10, 20, 50, 100, 500)


def test_the_task_has_exactly_one_pusher_and_says_so_when_given_two():
    assert PixelPushT().base.n_pushers == 1
    with pytest.raises(ValueError, match="single pusher"):
        PixelPushTConfig(base=PushTConfig(n_pushers=2))


def test_the_dynamics_config_is_pusht2s_apart_from_the_recalibrated_friction(env):
    """"As PushT-2 with a single pusher": every dynamics constant but one must be PushT-2's own.

    `block_frictionloss` is the single exception and is excluded here rather than loosened, so this
    test keeps saying what it used to about the other ten. The exception has its own test below
    (`test_pixel_push_t_has_its_own_block_friction_and_pusht2_keeps_d27s`), which pins both values;
    D-52 and DEV-013 are the record of why there is one.
    """
    ref, got = PushTConfig(n_pushers=1), env.cfg.base
    for field in ("block_mass", "block_damping", "pusher_force",
                  "horizon", "frame_skip", "timestep", "max_speed", "success_radius",
                  "goal_min", "goal_max"):
        assert getattr(got, field) == getattr(ref, field), field
    assert got.block_frictionloss != ref.block_frictionloss


def test_a_negative_noise_level_is_refused():
    with pytest.raises(ValueError, match="action_sigma"):
        PixelPushTConfig(action_sigma=-0.1)


# --------------------------------------------------------------------------------------------
# the renderer
# --------------------------------------------------------------------------------------------


def test_an_observation_is_a_64x64_rgb_byte_image(env):
    img = env.observe(centred())
    assert img.shape == (64, 64, 3)
    assert img.dtype == np.uint8


def test_rendering_is_deterministic_to_the_byte(env):
    """Two clusters must agree on the observations, which is why this is not a GL render."""
    a, b = env.render(centred((0.1, -0.05, 0.3))), env.render(centred((0.1, -0.05, 0.3)))
    np.testing.assert_array_equal(a, b)
    assert a.tobytes() == b.tobytes()


def test_the_rendered_block_has_the_area_the_mjcf_gives_it(env):
    """The T's area is `(4w x w) + (w x 3w) = 7w^2`, and the raster must agree to a pixel edge."""
    img = env.render(centred())
    n_block = int(np.all(img == BLOCK_RGB, axis=-1).sum())
    assert n_block * PIXEL_AREA == pytest.approx(BLOCK_AREA, rel=0.12)
    assert n_block > 0


def test_the_rendered_block_sits_where_the_pose_says(env):
    """The raster's centroid must track the block's centre of geometry, not just move with it.

    The T's centre of geometry is *not* its pose origin: the bar is at local `+1.5w` and the stem at
    `-0.5w`, so the area-weighted centroid is at `+0.75w` in the block frame. Computed, then checked,
    because asserting the centroid equals the pose would pass for a renderer that drew a symmetric
    blob and fail for the correct one.
    """
    bar_area, stem_area = (4 * W) * W, W * (3 * W)
    cy_local = (bar_area * 1.5 * W + stem_area * -0.5 * W) / (bar_area + stem_area)

    for (x, y) in [(0.0, 0.0), (0.15, -0.2), (-0.1, 0.12)]:
        img = env.render(centred((x, y, 0.0)))
        mask = np.all(img == BLOCK_RGB, axis=-1)
        rows, cols = np.nonzero(mask)
        xs, ys = env._grid
        got_x = float(xs[rows, cols].mean())
        got_y = float(ys[rows, cols].mean())
        assert got_x == pytest.approx(x, abs=0.01), (x, y)
        assert got_y == pytest.approx(y + cy_local, abs=0.01), (x, y)


def test_row_zero_is_the_top_of_the_arena(env):
    """Image convention: the first row is the largest y, so a frame is not vertically mirrored."""
    xs, ys = env._grid
    assert ys[0, 0] > ys[-1, 0]
    assert xs[0, 0] < xs[0, -1]
    high = env.render(centred((0.0, 0.3, 0.0)))
    mask = np.all(high == BLOCK_RGB, axis=-1)
    rows = np.nonzero(mask)[0]
    assert rows.mean() < PIXEL_RESOLUTION / 2        # a high block is in the upper rows


def test_rotation_changes_the_image_and_preserves_the_area(env):
    """A rotated T covers the same area; if it did not, the rotation is not a rigid one."""
    a = env.render(centred((0.0, 0.0, 0.0)))
    b = env.render(centred((0.0, 0.0, np.pi / 2)))
    assert not np.array_equal(a, b)
    na = int(np.all(a == BLOCK_RGB, axis=-1).sum())
    nb = int(np.all(b == BLOCK_RGB, axis=-1).sum())
    assert nb == pytest.approx(na, rel=0.15)


def test_a_half_turn_of_the_T_is_not_the_same_picture(env):
    """Non-vacuity for the rotation test: the T has no 180-degree symmetry, so this must differ."""
    a = env.render(centred((0.0, 0.0, 0.0)))
    b = env.render(centred((0.0, 0.0, np.pi)))
    assert not np.array_equal(a, b)


def test_the_pusher_is_drawn_and_occludes_the_block(env):
    """A pusher in contact must be visible in front of the block, or contact is unobservable."""
    state = centred()
    state.pusher_pos[0] = [0.0, 1.5 * W]              # inside the bar
    img = env.render(state)
    n_pusher = int(np.all(img == PUSHER_RGB, axis=-1).sum())
    expected = np.pi * PUSHER_RADIUS ** 2 / PIXEL_AREA
    assert n_pusher == pytest.approx(expected, rel=0.35)
    assert n_pusher > 0


def test_the_pusher_is_not_hidden_when_it_moves(env):
    far = centred()
    far.pusher_pos[0] = [-0.4, -0.4]
    near = centred()
    near.pusher_pos[0] = [0.3, 0.3]
    assert not np.array_equal(env.render(far), env.render(near))


def test_the_walls_are_drawn_as_a_border(env):
    img = env.render(centred())
    assert tuple(img[0, PIXEL_RESOLUTION // 2]) == WALL_RGB
    assert tuple(img[-1, PIXEL_RESOLUTION // 2]) == WALL_RGB
    assert tuple(img[PIXEL_RESOLUTION // 2, 0]) == WALL_RGB
    assert tuple(img[PIXEL_RESOLUTION // 2, -1]) == WALL_RGB


def test_empty_arena_is_background(env):
    """A corner away from the block and the pusher must be background, not block colour."""
    state = centred((0.0, 0.0, 0.0))
    state.pusher_pos[0] = [-0.4, -0.4]
    img = env.render(state)
    assert tuple(img[PIXEL_RESOLUTION // 2, 3]) != BLOCK_RGB
    assert tuple(img[5, 30]) == BACKGROUND_RGB


def test_the_observation_carries_no_velocity(env):
    """The image shows positions. Two states differing only in velocity must render identically.

    This is a property of the task, not an oversight: an end-point-only learner sees two frames, and
    if velocity were readable from one frame the start--end pair would carry more than the appendix
    says it does.
    """
    a = centred()
    b = centred()
    b.block_vel[:] = [0.5, -0.3, 1.0]
    b.pusher_vel[:] = [[0.4, 0.4]]
    np.testing.assert_array_equal(env.render(a), env.render(b))


# --------------------------------------------------------------------------------------------
# action noise
# --------------------------------------------------------------------------------------------


def test_zero_noise_is_the_bare_simulator(env):
    """At sigma = 0 the pixel task must step exactly as PushT-2 does, rng or no rng."""
    state, action = centred(), np.array([[0.5, -0.25]])
    ref = env.base.step(state, action)
    for rng in (None, make_rng(0, "x")):
        got = env.step(state, action, rng=rng)
        np.testing.assert_array_equal(got.block_pose, ref.block_pose)
        np.testing.assert_array_equal(got.pusher_pos, ref.pusher_pos)


def test_noise_is_applied_to_the_action_and_changes_the_outcome():
    e = PixelPushT(PixelPushTConfig(action_sigma=0.5))
    state, action = centred(), np.array([[0.2, 0.2]])
    quiet = e.base.step(state, action)
    noisy = e.step(state, action, rng=make_rng(0, "x"))
    assert not np.allclose(noisy.pusher_pos, quiet.pusher_pos)


def test_noise_without_an_rng_is_not_silently_applied():
    """A missing rng must mean "no noise", never "noise from a global stream"."""
    e = PixelPushT(PixelPushTConfig(action_sigma=0.5))
    a, n = e.perturb_action(np.array([[0.3, 0.3]]), None)
    np.testing.assert_array_equal(a, [[0.3, 0.3]])
    assert n == 0


def test_the_noisy_action_is_clipped_into_the_box_and_the_clipping_is_counted():
    """`PushT2.step` refuses |a| > 1, so noise must be clipped -- and the clipping must be visible."""
    e = PixelPushT(PixelPushTConfig(action_sigma=0.5))
    rng = make_rng(0, "clip")
    seen_clip = 0
    for _ in range(200):
        a, n = e.perturb_action(np.array([[1.0, 1.0]]), rng)
        assert np.abs(a).max() <= 1.0 + 1e-12
        seen_clip += n
    assert seen_clip > 0, "commanding the corner at sigma=0.5 must clip sometimes"


def test_a_rollout_reports_the_actions_it_actually_applied():
    """Under noise the applied plan is not the commanded plan, and the trace must say so."""
    e = PixelPushT(PixelPushTConfig(action_sigma=0.3))
    plan = np.tile([0.5, 0.0], (4, 1, 1))
    _end, trace = e.rollout(centred(), plan, rng=make_rng(0, "r"))
    assert trace["applied"].shape == (4, 1, 2)
    assert not np.allclose(trace["applied"], plan)
    assert 0.0 <= trace["clipped_fraction"] <= 1.0
    assert trace["n_clipped"] == pytest.approx(trace["clipped_fraction"] * 8)
    assert len(trace["poses"]) == 5


def test_a_rollout_at_zero_noise_applies_the_plan_it_was_given(env):
    plan = np.tile([0.5, 0.0], (3, 1, 1))
    _end, trace = env.rollout(centred(), plan, rng=make_rng(0, "r"))
    np.testing.assert_allclose(trace["applied"], plan)
    assert trace["n_clipped"] == 0


def test_the_same_seed_gives_the_same_noisy_rollout():
    e = PixelPushT(PixelPushTConfig(action_sigma=0.3))
    plan = np.tile([0.4, 0.1], (4, 1, 1))
    a, _ = e.rollout(centred(), plan, rng=make_rng(7, "r"))
    b, _ = e.rollout(centred(), plan, rng=make_rng(7, "r"))
    np.testing.assert_array_equal(a.block_pose, b.block_pose)


# --------------------------------------------------------------------------------------------
# end-point-only demonstrations
# --------------------------------------------------------------------------------------------


def test_a_demonstration_has_no_place_to_put_intermediate_frames():
    """The paper's premise, enforced by the dataclass rather than by a convention."""
    fields = set(Demonstration.__dataclass_fields__)
    assert fields == {"start_image", "end_image", "plan", "goal", "success", "log_reward"}
    assert not any("trace" in f or "frames" in f or "observations" in f for f in fields)


def test_demonstrations_come_as_start_and_end_images_only(env):
    demos = make_demonstrations(env, 2, seed=0)
    assert len(demos) == 2
    for d in demos:
        assert d.start_image.shape == (64, 64, 3)
        assert d.end_image.shape == (64, 64, 3)
        assert d.start_image.dtype == np.uint8
        assert d.plan.ndim == 3 and d.plan.shape[1:] == (1, 2)
        assert d.goal.shape == (2,)
        assert isinstance(d.success, bool)


def test_a_demonstration_actually_moved_something(env):
    """Non-vacuity: identical start and end images would satisfy every shape assertion above."""
    demos = make_demonstrations(env, 3, seed=1)
    assert any(not np.array_equal(d.start_image, d.end_image) for d in demos)


def test_demonstration_sets_are_reproducible_from_the_seed(env):
    a = make_demonstrations(env, 3, seed=5)
    b = make_demonstrations(env, 3, seed=5)
    c = make_demonstrations(env, 3, seed=6)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.start_image, y.start_image)
        np.testing.assert_array_equal(x.plan, y.plan)
    assert not np.array_equal(a[0].goal, c[0].goal)


def test_a_demo_count_of_zero_is_refused(env):
    with pytest.raises(ValueError, match="positive"):
        make_demonstrations(env, 0)


def test_demonstrations_are_not_filtered_to_successes_by_default(env):
    """`app:tasks` counts demonstrations, not successful ones; filtering would change the count."""
    import inspect
    sig = inspect.signature(make_demonstrations)
    assert sig.parameters["successful_only"].default is False


def test_demonstration_images_stack_for_a_whole_set(env):
    starts, ends = demonstration_images(make_demonstrations(env, 4, seed=2))
    assert starts.shape == (4, 64, 64, 3)
    assert ends.shape == (4, 64, 64, 3)
    with pytest.raises(ValueError, match="no demonstrations"):
        demonstration_images([])


def test_demonstrations_are_drawn_under_the_configured_noise():
    """A noiseless demo set paired with a noisy evaluation would confound tab:robust's two halves."""
    quiet = make_demonstrations(PixelPushT(PixelPushTConfig(action_sigma=0.0)), 3, seed=3)
    loud = make_demonstrations(PixelPushT(PixelPushTConfig(action_sigma=0.5)), 3, seed=3)
    assert not np.array_equal(quiet[0].end_image, loud[0].end_image)


# --------------------------------------------------------------------------------------------
# ESC-015, resolved: the recalibrated friction (D-52 / DEV-013, instruction 019 §4)
# --------------------------------------------------------------------------------------------


def test_pixel_push_t_has_its_own_block_friction_and_pusht2_keeps_d27s():
    """The one number that differs between the two tasks, pinned on both sides.

    This is the whole of DEV-013: pixel Push-T is "As PushT-2 with a single pusher **and block
    friction recalibrated so one pusher can succeed**". If PushT-2's 4.3 ever follows this task's
    2.0, `tests/test_pusht.py::test_one_pusher_cannot_succeed_but_two_can` stops being true and the
    appendix's own PushT-2 sentence goes with it; if this task ever follows PushT-2's 4.3, every
    cell of `tab:robust` is 0.00 again. Neither direction is allowed to happen quietly.
    """
    assert PIXEL_BLOCK_FRICTIONLOSS == 2.0
    assert PixelPushTConfig().base.block_frictionloss == 2.0
    assert PushTConfig().block_frictionloss == 4.3
    # and nothing else moved: these are D-27's, held fixed by instruction 019 §4
    pixel = PixelPushTConfig().base
    pusht2 = PushTConfig()
    for field in ("block_mass", "pusher_force", "horizon", "goal_min", "goal_max",
                  "success_radius", "block_damping", "block_angular_damping",
                  "block_angular_frictionloss", "pusher_damping", "pusher_kv"):
        assert getattr(pixel, field) == getattr(pusht2, field), field


def test_the_task_config_mirrors_the_module_constant():
    """`configs/tasks/pusht_pixel.yaml` records the friction; the module is the source of truth.

    The config line is for the record -- a table about observation noise cannot have its physics
    vary with a config override -- so the only thing that can go wrong is the two drifting apart,
    and that is what this catches.
    """
    import yaml
    with open("configs/tasks/pusht_pixel.yaml") as fh:
        task = yaml.safe_load(fh)["task"]
    assert task["block_frictionloss"] == PIXEL_BLOCK_FRICTIONLOSS


def test_one_pusher_can_now_reach_the_nearest_goal_which_is_what_esc_015_asked_for():
    """The mirror of the test that used to assert the blocker. ESC-015, resolved.

    Driving a single pusher straight into the stem at full command for the whole horizon moved the
    block 0.00554 at friction 4.3, against the 0.08 the nearest goal in the band needs. At 2.0 it
    moves far enough to matter. This is the straight-push bound, so whatever this cannot reach no
    plan can.
    """
    got = single_pusher_can_move_block()
    assert got["pusher_force"] == 4.0
    assert got["block_frictionloss"] == PIXEL_BLOCK_FRICTIONLOSS
    needed = PushTConfig().goal_min - PushTConfig().success_radius
    assert needed == pytest.approx(0.08)
    assert got["moved"] is True
    assert got["block_displacement"] > needed


def test_the_scripted_demonstrator_now_succeeds_on_some_episodes(env):
    """`tab:robust`'s right half trains on demonstrations from this plan, so it has to succeed.

    At friction 4.3 it succeeded on none of twenty. The calibration measured SR 0.500 over twenty
    at 2.0 (`results/_smoke/pusht-calibration/PixelPushT/`); ten here, asking only that some
    succeed, because the measurement lives in the record and this is the regression guard.
    """
    demos = make_demonstrations(env, 10, seed=0)
    assert any(d.success for d in demos)


def test_one_pushers_best_of_k_success_rate_clears_the_floor_at_the_chosen_friction():
    """Instruction 019 §4 step 4: the chosen value's one-pusher best-of-k SR, on a fixed seed.

    A reduced budget (20 episodes x best-of-32, ~2 s) rather than the calibration's 60 x 96: the
    committed record carries the full measurement, and the slow test below reproduces it. Note the
    episode set depends on `k`, because `search_sr` draws episodes and plan perturbations from one
    generator -- so this is a different 20 episodes from the first 20 of the record, which is why
    it is an independent check of the floor rather than a restatement of it.
    """
    from calibrate_pusht_pixel import SR_FLOOR, pixel_env, search_sr
    got = search_sr(pixel_env(PIXEL_BLOCK_FRICTIONLOSS), episodes=20, k=32, seed=0)
    assert got["sr_1_pusher"] >= SR_FLOOR


def test_the_floor_is_not_cleared_one_grid_step_above_the_chosen_value():
    """Non-vacuity, and the reason 2.0 is the largest value chosen rather than a safe one.

    At 2.5 the calibration measured SR 0.200 and at 3.0 exactly 0.000. If the floor check above
    passed at 3.0 too it would be measuring the search rather than the physics.
    """
    from calibrate_pusht_pixel import SR_FLOOR, pixel_env, search_sr
    got = search_sr(pixel_env(3.0), episodes=20, k=32, seed=0)
    assert got["sr_1_pusher"] < SR_FLOOR


def test_the_committed_calibration_record_is_the_value_the_environment_uses():
    """The code and the record cannot disagree about which value was chosen.

    `results/_smoke/pusht-calibration/PixelPushT/chosen_bestof96/seed_0.json` is what DEV-013 and
    D-52 quote. If someone edits `PIXEL_BLOCK_FRICTIONLOSS` without re-running the calibration, the
    paper would cite a measurement of a different environment.
    """
    import json
    path = Path("results/_smoke/pusht-calibration/PixelPushT/chosen_bestof96/seed_0.json")
    record = json.loads(path.read_text())
    assert record["metrics"]["chosen_block_frictionloss"] == PIXEL_BLOCK_FRICTIONLOSS
    assert record["metrics"]["reached_floor"] == 1.0
    assert record["metrics"]["chosen_sr_1_pusher"] >= record["metrics"]["sr_floor"]
    assert record["git_dirty"] is False


@pytest.mark.slow
def test_the_full_calibration_reproduces_the_committed_success_rate():
    """The record's own number, recomputed: 60 episodes x best-of-96 at the chosen friction.

    About 75 s, hence `slow`. This is the test that would catch a change to the environment's
    dynamics, the reference plan or the episode sampler making the committed calibration stale --
    none of which the reduced check above has the resolution to see.
    """
    import json

    from calibrate_pusht_pixel import pixel_env, search_sr
    record = json.loads(Path(
        "results/_smoke/pusht-calibration/PixelPushT/"
        f"one_pusher_bestof96_k{PIXEL_BLOCK_FRICTIONLOSS:g}/seed_0.json").read_text())
    got = search_sr(pixel_env(PIXEL_BLOCK_FRICTIONLOSS), episodes=60, k=96, seed=0)
    assert got["sr_1_pusher"] == pytest.approx(record["metrics"]["sr_1_pusher"])
    assert got["best_distance_median_1_pusher"] == pytest.approx(
        record["metrics"]["best_distance_median_1_pusher"], rel=1e-9)

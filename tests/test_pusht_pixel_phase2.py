"""Pixel Push-T's phase 2 (instruction 020 item 8, unblocked by D-72/D-73).

`scripts/run.py` refused this task's phase 2 by name until ESC-019 was answered, and the refusal
said why: "both tasks draw a NEW GOAL EVERY EPISODE while every planner binds one x* at
construction". D-72 conditions the policy on the goal and D-73 fixes which slots the reward scores,
so the run path now builds it. These tests cover the three joins that path makes, each of which
fails silently rather than loudly if it is wrong:

* the **episode adapter**, because a pixel episode renders `o_0` on demand while every plan builder
  reads `episode.o_0` -- and because the frame scaling here must be the dataset's own, or the
  encoder meets evaluation frames from a different distribution than the start latents it trained on;
* the **goals/reward pairing**, because a goal pool with no goal-conditioned reward trains a policy
  that reads a goal it is not graded on;
* the **scored slots**, because `reward_slots` takes a task block and a string would raise only once
  phase 1 had already been paid for.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from latentflow.envs.pusht_pixel import PixelPushT, PixelPushTConfig
from latentflow.eval.pusht_pixel import make_pusht_pixel_episodes
from latentflow.models.world_model import WorldModel, WorldModelConfig
from latentflow.utils.reward_mask import reward_slots
from scripts.run import _PixelPlannerEpisode, make_plan_fn


def _as_float(frames: torch.Tensor) -> torch.Tensor:
    from latentflow.data.pusht_pixel import PixelPushTEndPointDataset
    return PixelPushTEndPointDataset._as_float(frames)


@pytest.fixture(scope="module")
def env() -> PixelPushT:
    return PixelPushT(PixelPushTConfig(action_sigma=0.0))


# --------------------------------------------------------------- 1. the episode adapter

def test_the_adapter_presents_the_fields_every_plan_builder_reads(env):
    ep = make_pusht_pixel_episodes(env, 7, n_episodes=1)[0]
    a = _PixelPlannerEpisode(ep, env, _as_float)
    assert a.index == ep.index
    assert np.array_equal(a.goal, np.asarray(ep.goal, dtype=np.float32))
    assert a.o_0.ndim == 1


def test_the_adapter_scales_the_frame_exactly_as_the_dataset_does(env):
    """`_as_float` is documented as "the only place the scaling happens"; this is that place used.

    A second `/255` written in the run path would be invisible until the success rate came back
    low, because the shapes agree either way and the encoder trains happily on either scaling.
    """
    ep = make_pusht_pixel_episodes(env, 7, n_episodes=1)[0]
    a = _PixelPlannerEpisode(ep, env, _as_float)
    want = _as_float(torch.as_tensor(np.asarray(ep.observation(env)))).reshape(-1).numpy()
    assert np.array_equal(a.o_0, want)
    assert a.o_0.min() >= 0.0 and a.o_0.max() <= 1.0, "frames must land in [0, 1]"
    assert a.o_0.max() > 0.0, "an all-zero frame means the render never reached the adapter"


def test_the_adapter_is_the_width_the_encoder_was_built_for(env):
    """`task_dims` gives `obs_dim = res * res * channels`; the flattened frame has to match it."""
    from latentflow.utils.task_dims import task_dims
    dims = task_dims({"task": {"name": "pusht_pixel"}})
    ep = make_pusht_pixel_episodes(env, 7, n_episodes=1)[0]
    assert _PixelPlannerEpisode(ep, env, _as_float).o_0.shape == (dims.obs_dim,)


def test_two_episodes_give_two_frames_and_two_goals(env):
    eps = make_pusht_pixel_episodes(env, 7, n_episodes=2)
    a, b = (_PixelPlannerEpisode(e, env, _as_float) for e in eps)
    assert not np.array_equal(a.o_0, b.o_0)
    assert not np.array_equal(a.goal, b.goal), (
        "two episodes must not share a goal, or ESC-019 would not have been a problem")


# --------------------------------------------------------------- 2. goals and reward together

def _model() -> WorldModel:
    torch.manual_seed(0)
    return WorldModel(WorldModelConfig(obs_dim=32, measure_dim=9, dim_static=8, dim_int=8,
                                       encoder_width=16, predictor_width=16,
                                       action_sizes=(25,), action_embed_dim=8, horizon=2)).eval()


@pytest.mark.parametrize("which", ["goals", "goal_log_r"])
def test_a_goal_pool_without_its_reward_is_refused(which):
    """Either half alone is a silent wrong measurement, so `make_plan_fn` refuses the pair broken."""
    model = _model()
    kw = {"goals": torch.zeros(4, 2), "goal_log_r": object()}
    kw.pop(which)
    with pytest.raises(ValueError, match=r"together or not at all"):
        make_plan_fn("lf_gfn", model, {}, np.zeros(9, dtype=np.float32), torch.zeros(4, 16),
                     2, (25,), 0, "S", torch.Generator().manual_seed(0), **kw)


def test_neither_half_is_the_grn_path_and_still_builds():
    """Every GRN-500 number came through this call with both arguments absent."""
    model = _model()
    _, _, planner, _ = make_plan_fn(
        "lf_gfn", model, {}, np.zeros(9, dtype=np.float32), torch.zeros(4, 16), 2, (25,), 0, "S",
        torch.Generator().manual_seed(0))
    assert planner is not None
    assert planner.cfg.goal_dim == 0, "no goals means a goal-blind planner, as GRN-500 has"


def test_a_goal_pool_builds_a_goal_conditioned_planner():
    from latentflow.planners.interface import goal_conditioned_log_reward
    model = _model()
    log_r = goal_conditioned_log_reward(model, (0, 1), 9, device=torch.device("cpu"))
    _, _, planner, _ = make_plan_fn(
        "lf_gfn", model, {}, np.zeros(9, dtype=np.float32), torch.zeros(4, 16), 2, (25,), 0, "S",
        torch.Generator().manual_seed(0), goals=torch.zeros(4, 2), goal_log_r=log_r)
    assert planner.cfg.goal_dim == 2


# --------------------------------------------------------------- 3. the scored slots

def test_the_run_path_asks_reward_slots_for_a_task_block_not_a_name():
    """A string reaches `reward_slots` only after phase 1 has been paid for, and then raises."""
    assert reward_slots({"name": "pusht_pixel"}) == (0, 1)
    with pytest.raises(AttributeError):
        reward_slots("pusht_pixel")        # the mistake this test exists to keep fixed


def test_the_goal_width_and_the_scored_slot_count_are_one_number(env):
    """D-73: the goal carries the scored slots only, so the data and the mask cannot disagree."""
    slots = reward_slots({"name": "pusht_pixel"})
    ep = make_pusht_pixel_episodes(env, 7, n_episodes=1)[0]
    assert np.asarray(ep.goal).reshape(-1).shape[0] == len(slots)


def test_the_reward_width_is_the_measure_not_the_frame():
    """`D` decodes the latent to PushT-2's 9-float state (D-58), not to 12,288 pixels."""
    model = _model()
    assert model.cfg.x_dim == 9
    from latentflow.utils.task_dims import task_dims
    assert task_dims({"task": {"name": "pusht_pixel"}}).measure_dim == 9

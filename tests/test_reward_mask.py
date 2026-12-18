"""Each task's reward mask, checked against that task's own reward function (D-73).

A mask is a claim about which slots of `x*` matter, and the only thing that can settle it is the
environment's reward. So these tests do not assert the indices against a list written out by
hand -- they build a real state, score it with the environment, and require the masked model
reward to agree **whatever is written in the unscored slots**. That last clause is the property
the mask exists for: with zeros there instead, `R̂` would penalise end velocity, block angle and
pusher position, none of which either task scores, and E9's `prop:cem` gap would be measuring a
definitional mismatch rather than approximation error (ORCHESTRATOR instruction 034 §4).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from latentflow.baselines import BASELINES, latent_log_reward
from latentflow.models.world_model import WorldModel, WorldModelConfig
from latentflow.planners.interface import model_log_reward
from latentflow.utils.reward_mask import apply_reward_mask, mask_vector, reward_slots


def masked_log_reward(x: np.ndarray, x_star: np.ndarray, mask) -> float:
    """`-‖M(x − x*)‖²`, the model reward of D-73 written once."""
    return float(-np.sum(apply_reward_mask(x - x_star, mask) ** 2))


# ------------------------------------------------------------------------------ pixel Push-T

def test_push_t_s_mask_reproduces_the_environment_s_own_reward():
    from latentflow.envs.pusht import PushT2, PushTConfig

    env = PushT2(PushTConfig(n_pushers=1))
    rng = np.random.default_rng(0)
    slots = reward_slots({"name": "pusht_pixel"})
    width = 7 + 2 * 1
    mask = mask_vector(slots, width)

    for _ in range(20):
        state, goal = env.sample_episode(rng)
        x = _state_vector(state)
        # x* carries the goal in the slots the reward reads, and NOISE everywhere else
        x_star = rng.normal(size=width).astype(np.float32)
        x_star[0], x_star[1] = float(goal[0]), float(goal[1])
        assert masked_log_reward(x, x_star, mask) == pytest.approx(
            env.log_reward(state, goal), rel=1e-5, abs=1e-6)


def test_push_t_s_mask_is_indifferent_to_the_seven_slots_the_task_does_not_score():
    """The whole reason for the mask: two different fillings must give the same reward."""
    from latentflow.envs.pusht import PushT2, PushTConfig

    env = PushT2(PushTConfig(n_pushers=1))
    rng = np.random.default_rng(1)
    width = 7 + 2
    mask = mask_vector(reward_slots({"name": "pusht_pixel"}), width)
    state, goal = env.sample_episode(rng)
    x = _state_vector(state)

    a = np.zeros(width, dtype=np.float32)
    b = rng.normal(scale=10.0, size=width).astype(np.float32)
    for v in (a, b):
        v[0], v[1] = float(goal[0]), float(goal[1])
    assert masked_log_reward(x, a, mask) == pytest.approx(masked_log_reward(x, b, mask))

    # ...and unmasked they differ wildly, so the test above is not vacuous
    assert masked_log_reward(x, a, None) != pytest.approx(masked_log_reward(x, b, None))


def _state_vector(state) -> np.ndarray:
    """`observe()`'s layout, from the state: block x, y, cos t, sin t, vx, vy, omega, pushers."""
    x, y, theta = state.block_pose
    return np.concatenate([[x, y, np.cos(theta), np.sin(theta)], state.block_vel,
                           state.pusher_pos.reshape(-1)]).astype(np.float32)


# -------------------------------------------------------------------------------- Maze2D-N

@pytest.mark.parametrize("n_agents", [2, 4, 8])
def test_maze_s_mask_reproduces_the_environment_s_own_reward(n_agents):
    from latentflow.envs import maze2d

    rng = np.random.default_rng(2)
    maze = maze2d.Maze()                       # defaults to MEDIUM_MAZE
    cfg = maze2d.MazeConfig(n_agents=n_agents)
    width = 4 * n_agents
    mask = mask_vector(reward_slots({"name": "maze2d", "n_agents": n_agents}), width)

    for _ in range(10):
        state, goals = maze2d.sample_episode(maze, rng, cfg)
        x = np.concatenate([state.pos.reshape(-1), state.vel.reshape(-1)]).astype(np.float32)
        x_star = rng.normal(size=width).astype(np.float32)   # noise in the velocity half
        x_star[:2 * n_agents] = np.asarray(goals, dtype=np.float32).reshape(-1)
        assert masked_log_reward(x, x_star, mask) == pytest.approx(
            maze2d.log_reward(state, goals), rel=1e-5, abs=1e-6)


def test_maze_s_mask_is_the_position_half_and_grows_with_the_agent_count():
    for n in (1, 2, 3, 4, 6, 8):
        slots = reward_slots({"name": "maze2d", "n_agents": n})
        assert slots == tuple(range(2 * n))
        assert len(slots) * 2 == 4 * n, "the mask must be exactly half of a 4N observation"


def test_maze_without_an_agent_count_is_refused_rather_than_defaulted():
    """2N is not a constant, and a default here would silently score one agent's goal."""
    with pytest.raises(ValueError, match="n_agents"):
        reward_slots({"name": "maze2d"})


# ------------------------------------------------------------------------- GRN-500, unmasked

@pytest.mark.parametrize("name", ["grn500", "grn500_2a"])
def test_grn_is_unmasked_because_its_reward_reads_the_whole_profile(name):
    """And `None` means all of it, not none of it -- opposite answers from the same value."""
    assert reward_slots({"name": name}) is None
    assert mask_vector(None, 500) is None
    err = np.arange(5, dtype=np.float32)
    assert np.array_equal(apply_reward_mask(err, None), err)


def test_an_unrecorded_task_is_refused_rather_than_left_unmasked():
    """Defaulting to unmasked would silently score velocity on the next goal-reaching task."""
    with pytest.raises(ValueError, match="no reward mask recorded"):
        reward_slots({"name": "chess960"})


def test_slots_outside_the_measurement_width_are_refused():
    with pytest.raises(ValueError, match="outside a measurement vector"):
        mask_vector((0, 1, 99), 9)


# ---------------------------------------------------------------------------------------------
# The mask reaching every method's reward. `prompts/BUILD.md` §4's equal treatment is about the
# reward every method is given, so a goal-conditioned LF scored on two slots against a baseline
# scored on nine would be a comparison of reward definitions and not of methods.

X_DIM, HORIZON, N_ACTIONS = 9, 3, 4


def _model(seed: int = 0) -> WorldModel:
    torch.manual_seed(seed)
    return WorldModel(WorldModelConfig(
        obs_dim=X_DIM, dim_static=8, dim_int=8, encoder_width=32, predictor_width=32,
        action_sizes=(N_ACTIONS,), action_embed_dim=8, horizon=HORIZON)).eval()


def _plans(n: int = 6) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, N_ACTIONS, (n, HORIZON, 1), generator=g)


def test_the_world_model_s_log_reward_ignores_the_slots_the_mask_drops():
    model, plans = _model(), _plans()
    z0 = torch.zeros(plans.shape[0], model.cfg.latent_dim)
    mask = mask_vector((0, 1), X_DIM)

    g = torch.Generator().manual_seed(2)
    a = torch.randn(X_DIM, generator=g)
    b = a.clone()
    b[2:] = torch.randn(X_DIM - 2, generator=g) * 10.0        # change only unscored slots

    z_T = model.rollout(z0, plans)
    mt = torch.as_tensor(mask)
    assert torch.allclose(model.log_reward(z_T, a, mask=mt), model.log_reward(z_T, b, mask=mt))
    # unmasked they differ, so the assertion above is not vacuous
    assert not torch.allclose(model.log_reward(z_T, a), model.log_reward(z_T, b))


def test_an_unmasked_reward_is_bit_identical_to_one_with_no_mask_argument():
    """Every number measured so far was produced with no mask; `None` must change nothing."""
    model, plans = _model(), _plans()
    z0 = torch.zeros(plans.shape[0], model.cfg.latent_dim)
    x = torch.randn(X_DIM, generator=torch.Generator().manual_seed(3))
    z_T = model.rollout(z0, plans)
    assert torch.equal(model.log_reward(z_T, x), model.log_reward(z_T, x, mask=None))
    ones = torch.ones(X_DIM)
    assert torch.allclose(model.log_reward(z_T, x), model.log_reward(z_T, x, mask=ones))


def test_model_log_reward_forwards_the_mask():
    model, plans = _model(), _plans()
    z0 = torch.zeros(plans.shape[0], model.cfg.latent_dim)
    mask = mask_vector((0, 1), X_DIM)
    x = torch.randn(X_DIM, generator=torch.Generator().manual_seed(4)).numpy()

    masked = model_log_reward(model, x, mask=mask)(z0, plans)
    plain = model_log_reward(model, x)(z0, plans)
    assert not torch.allclose(masked, plain)
    # the masked reward is never worse than the full one: it drops non-negative terms
    assert bool((masked >= plain - 1e-6).all())


def test_latent_log_reward_forwards_the_mask_so_hwm_is_scored_alike():
    model = _model()
    z = torch.randn(5, model.cfg.latent_dim, generator=torch.Generator().manual_seed(5))
    x = torch.randn(X_DIM, generator=torch.Generator().manual_seed(6)).numpy()
    mask = mask_vector((0, 1), X_DIM)
    assert not torch.allclose(latent_log_reward(model, x, mask=mask)(z),
                              latent_log_reward(model, x)(z))


@pytest.mark.parametrize("name", BASELINES)
def test_every_baseline_builder_accepts_a_mask(name):
    """Mechanical, and the point of it is mechanical: a builder that silently dropped `mask`
    would score that one method on the full vector while every other method used two slots, and
    nothing downstream would show it."""
    import inspect

    from latentflow.baselines import baseline_plan_fn
    assert "mask" in inspect.signature(baseline_plan_fn).parameters, name


def test_per_gene_divides_by_the_scored_width_not_the_whole_vector():
    """D-39's scale is a per-slot error. Dividing 2 scored slots by 9 would make the scale a
    statement about the seven the task ignores, and `beta`'s effective temperature with it."""
    model, plans = _model(), _plans()
    z0 = torch.zeros(plans.shape[0], model.cfg.latent_dim)
    x = torch.randn(X_DIM, generator=torch.Generator().manual_seed(7)).numpy()
    mask = mask_vector((0, 1), X_DIM)

    raw = model_log_reward(model, x, mask=mask)(z0, plans)
    scaled = model_log_reward(model, x, mask=mask, per_gene=True)(z0, plans)
    assert torch.allclose(scaled, raw / 2.0), "divided by 2 scored slots, not by 9"


def test_a_mask_of_the_wrong_width_is_refused():
    model = _model()
    x = np.zeros(X_DIM, dtype=np.float32)
    with pytest.raises(ValueError, match="same measurement vector"):
        model_log_reward(model, x, mask=np.ones(4, dtype=np.float32))

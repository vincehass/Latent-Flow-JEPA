"""PushT-2's widths, reward mask and end-point data (M3.1, `tab:twoagent`'s second group).

Three joins, and one measurement that is the reason a generator statistic exists at all:

* the observation's width and the decoder's are the same number, asked of one resolver;
* the reward's scored slots are the block's `(x, y)` and nothing else, checked against
  `PushT2.log_reward` rather than assumed from pixel Push-T's;
* a goal is 2 floats, not one per pusher -- the pushers have no goal and are not scored;
* `reference_plan` is continuous and the pre-registered action space is a 25-cell grid, so the
  goal-directed half is quantised and the quantisation's cost is recorded, not assumed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.data.pusht2 import (
    GOAL_DIRECTED_FRACTION,
    N_TRAIN_EPISODES,
    N_VAL_EPISODES,
    PushT2EndPointDataset,
    load_pusht2_dataset,
)
from latentflow.envs.pusht import (
    HORIZON,
    N_ACTIONS,
    N_PUSHERS,
    PushT2,
    PushTConfig,
    grid_action,
    grid_index,
)
from latentflow.utils.reward_mask import apply_reward_mask, mask_vector, reward_slots
from latentflow.utils.task_dims import task_dims

sys.path.insert(0, str(ROOT / "scripts"))

TASK = {"name": "pusht2", "n_pushers": N_PUSHERS, "horizon": HORIZON}


def _rows(n=6, n_pushers=N_PUSHERS, **kw):
    base = {"o0": np.zeros((n, 7 + 2 * n_pushers), dtype=np.float32),
            "plans": np.zeros((n, HORIZON, n_pushers), dtype=int),
            "oT": np.zeros((n, 7 + 2 * n_pushers), dtype=np.float32),
            "goals": np.zeros((n, 2), dtype=np.float32),
            "episode_index": np.arange(n), "n_pushers": n_pushers}
    return PushT2EndPointDataset(**{**base, **kw})


# ------------------------------------------------------------------------------- the widths
def test_the_observation_width_comes_from_the_environment_not_from_a_literal():
    env = PushT2(PushTConfig())
    rng = np.random.default_rng(0)
    state, _ = env.sample_episode(rng)
    d = task_dims({"task": TASK})
    assert state.observe().shape == (d.obs_dim,) == (7 + 2 * N_PUSHERS,) == (11,)
    assert d.action_sizes == (N_ACTIONS,) * N_PUSHERS == (25, 25)
    assert d.horizon == HORIZON == 16


def test_the_measurement_is_the_observation_so_measure_dim_stays_unset():
    """Unlike pixel Push-T, there is no image in front of the state here, so `x_T` IS `o_T` and
    the decoder's width is `obs_dim`. Setting `measure_dim` to the same `7 + 2N` would be one
    number arrived at twice and `WorldModel.x_dim` would stop being its single source."""
    from latentflow.models.world_model import WorldModel, WorldModelConfig

    d = task_dims({"task": TASK})
    assert d.measure_dim is None
    m = WorldModel(WorldModelConfig(obs_dim=d.obs_dim, measure_dim=d.measure_dim,
                                    action_sizes=d.action_sizes, horizon=d.horizon))
    assert m.cfg.x_dim == d.obs_dim == 11
    assert _rows().batch(np.arange(6)).xT.shape[1] == d.obs_dim


def test_a_drifted_horizon_is_refused_rather_than_run():
    with pytest.raises(ValueError, match="drifted apart"):
        task_dims({"task": {**TASK, "horizon": HORIZON + 1}})


# ------------------------------------------------------------------------------- the mask
def test_the_mask_is_the_block_position_and_is_read_off_the_environments_own_reward():
    """`PushT2.log_reward` is `-sum((block_pose[:2] - goal)**2)` and `observe()` is
    `[x, y, cos t, sin t, vx, vy, omega, pushers...]`, so the scored slots are (0, 1)."""
    env = PushT2(PushTConfig())
    rng = np.random.default_rng(1)
    state, goal = env.sample_episode(rng)
    slots = reward_slots(TASK)
    assert slots == (0, 1)
    obs = state.observe()
    err = obs[list(slots)] - np.asarray(goal)
    assert float(-np.sum(err ** 2)) == pytest.approx(env.log_reward(state, goal), abs=1e-5)


def test_the_nine_unscored_slots_do_not_move_the_masked_error():
    """Zeros in them would ask both pushers to finish at the origin and the block to finish at
    rest facing a particular way, none of which `success()` scores."""
    d = task_dims({"task": TASK})
    mask = mask_vector(reward_slots(TASK), d.obs_dim)
    err = np.zeros(d.obs_dim)
    err[0], err[1] = 0.3, -0.4
    before = apply_reward_mask(err.copy(), mask)
    err[2:] = 7.0
    after = apply_reward_mask(err, mask)
    assert np.allclose(before, after)
    assert float(np.sum(after ** 2)) == pytest.approx(0.25)


def test_the_pusher_count_does_not_change_the_scored_slots():
    """The block's (x, y) is slots 0 and 1 at every N, because `observe()` puts the block first."""
    for n in (1, 2, 3):
        assert reward_slots({**TASK, "n_pushers": n}) == (0, 1)
        assert task_dims({"task": {**TASK, "n_pushers": n}}).obs_dim == 7 + 2 * n


# ------------------------------------------------------------------------------- the dataset
def test_a_goal_is_two_floats_and_not_one_per_pusher():
    with pytest.raises(ValueError, match="BLOCK's target position"):
        _rows(goals=np.zeros((6, 2 * N_PUSHERS), dtype=np.float32))


def test_an_observation_of_the_wrong_width_is_refused():
    with pytest.raises(ValueError, match=r"7 \+ 2 x 2"):
        _rows(o0=np.zeros((6, 9), dtype=np.float32))


def test_a_plan_with_the_wrong_pusher_count_is_refused():
    with pytest.raises(ValueError, match="pushers, not"):
        _rows(plans=np.zeros((6, HORIZON, 3), dtype=int))


def test_the_rows_are_sorted_by_episode_index_so_a_goal_meets_its_own_start():
    """Two separate properties, and only the second needs the sort.

    PAIRING -- `goals[i]` belongs to `o0[i]` -- holds under *any* consistent permutation of the
    five arrays, including none, so asserting it alone passes with the sort deleted. I found that
    by deleting it: all 17 tests still passed. What the sort is actually for is ORDER, so that the
    dataset does not depend on which shard a glob returned first and `episode_index` is a usable
    row id; that is the second assertion, and it does fail when the sort goes.
    """
    idx = np.array([5, 0, 3, 1, 4, 2])
    d = _rows(o0=np.stack([np.full(11, float(i)) for i in idx]).astype(np.float32),
              goals=np.stack([np.full(2, float(i)) for i in idx]).astype(np.float32),
              oT=np.stack([np.full(11, float(i)) for i in idx]).astype(np.float32),
              episode_index=idx)
    for i in range(len(idx)):
        assert float(d.o0[i][0]) == float(d.goals[i][0]) == float(d.episode_index[i])
    got = d.episode_index.numpy()
    assert np.array_equal(got, np.sort(got)), f"episode_index came out unsorted: {got}"
    assert np.array_equal(got, np.arange(len(idx)))


def test_n_agents_and_n_pushers_are_the_same_number():
    """The planner layer counts agents and does not know this task's agents are pushers."""
    d = _rows()
    assert d.n_agents == d.n_pushers == N_PUSHERS


def test_the_counts_are_d76s_and_the_module_says_so():
    import latentflow.data.pusht2 as mod

    assert (N_TRAIN_EPISODES, N_VAL_EPISODES) == (5_000, 1_000)
    assert GOAL_DIRECTED_FRACTION == 0.5
    assert "D-76" in mod.__doc__, "the module must say whose the counts are"
    assert "D-76" in (mod.N_TRAIN_EPISODES.__doc__ or "") or "D-76" in Path(
        mod.__file__).read_text().split("N_TRAIN_EPISODES")[1][:200]


# ------------------------------------------------------------------------------- the generator
@pytest.fixture(scope="module")
def shard(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pusht2data")
    out = subprocess.run(
        [sys.executable, "scripts/gen_pusht2_data.py", "--n-episodes", "60",
         "--data-root", str(tmp / "data"), "--results-root", str(tmp / "res")],
        check=False, capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    rec = json.loads(next((tmp / "res").rglob("*.json")).read_text())
    return {"root": tmp / "data", "record": rec}


def test_the_generator_writes_a_loadable_shard(shard):
    d = load_pusht2_dataset(str(shard["root"]), N_PUSHERS, "all")
    assert len(d) == 60
    assert d.obs_dim == 11 and d.horizon == HORIZON and d.n_pushers == N_PUSHERS
    assert d.plans.min() >= 0 and d.plans.max() < N_ACTIONS
    assert d.provenance["n_shards"] == 1 and len(d.provenance["shard_sha256"]) == 1


def test_every_episode_of_a_small_shard_is_a_training_episode(shard):
    """The split is by index -- `idx < N_TRAIN_EPISODES` -- so a 60-episode shard is all training
    and the validation split is empty. The same convention as Maze2D-N's, and the reason a usable
    dataset needs more than `N_TRAIN_EPISODES` episodes rather than merely 'enough'."""
    assert len(load_pusht2_dataset(str(shard["root"]), N_PUSHERS, "train")) == 60
    assert len(load_pusht2_dataset(str(shard["root"]), N_PUSHERS, "validation")) == 0


def test_the_record_says_the_counts_are_not_pre_registered(shard):
    assert "D-76" in shard["record"]["config"]["counts_decided_by"]
    assert shard["record"]["config"]["n_train_episodes"] == N_TRAIN_EPISODES
    assert shard["record"]["config"]["n_actions"] == N_ACTIONS


def test_the_record_measures_what_the_grid_costs_rather_than_assuming_it(shard):
    """`reference_plan` is continuous and the action space is 25 cells, so the goal-directed half
    loses whatever the grid cannot express. Both success rates are in the record, on the same
    episodes and the same plans, so the loss is a number a reader can check."""
    m = shard["record"]["metrics"]
    assert m["n_goal_directed"] > 0
    for k in ("success_rate_goal_directed_continuous", "success_rate_goal_directed_quantised",
              "median_quantisation_block_gap"):
        assert k in m, k
    assert 0.0 <= m["success_rate_goal_directed_quantised"] <= 1.0
    # the quantised plan is not BETTER than the plan it quantises, beyond sampling noise on a
    # 30-episode half
    assert (m["success_rate_goal_directed_quantised"]
            <= m["success_rate_goal_directed_continuous"] + 0.2)


def test_quantise_is_the_inverse_of_grid_action_on_the_grids_own_points():
    from gen_pusht2_data import quantise

    plan = np.stack([[grid_action(i), grid_action((i * 7) % N_ACTIONS)]
                     for i in range(HORIZON)])
    assert plan.shape == (HORIZON, 2, 2)
    q = quantise(plan)
    assert q.shape == (HORIZON, 2)
    for t in range(HORIZON):
        assert q[t, 0] == t % N_ACTIONS and q[t, 1] == (t * 7) % N_ACTIONS
        assert grid_index(grid_action(int(q[t, 0]))) == int(q[t, 0])


# ------------------------------------------------------------------- the config mirrors the module
def _config() -> dict:
    import yaml

    with open(ROOT / "configs" / "tasks" / "pusht2.yaml") as fh:
        return yaml.safe_load(fh)


def test_every_number_in_the_config_mirrors_the_module_it_names():
    """The file says each number "mirrors a module" and names which. A config that drifts from the
    environment builds a world model at the wrong width, and nothing downstream would say so."""
    t = _config()["task"]
    assert t["name"] == "pusht2"
    assert t["n_pushers"] == N_PUSHERS
    assert t["horizon"] == HORIZON
    assert t["n_train_episodes"] == N_TRAIN_EPISODES
    assert t["n_val_episodes"] == N_VAL_EPISODES
    assert t["goal_directed_fraction"] == GOAL_DIRECTED_FRACTION


def test_the_config_says_which_numbers_are_not_pre_registered():
    """D-76's three must be labelled in the file, or the next reader takes them for app:tasks's."""
    text = (ROOT / "configs" / "tasks" / "pusht2.yaml").read_text()
    for line_key in ("n_train_episodes", "n_val_episodes", "goal_directed_fraction"):
        line = next(ln for ln in text.splitlines() if ln.strip().startswith(line_key))
        assert "D-76" in line, f"{line_key} does not name D-76: {line!r}"
    assert "NOT app:tasks" in text


def test_the_config_keeps_the_planner_block_instruction_012_asked_for():
    """The file it replaced existed for this one line and said not to drop it while completing the
    task. `per_gene_reward` refuses the run if it goes, but a refusal at run time on LUMI is a
    wasted allocation, so it is checked here too."""
    from latentflow.planners.interface import per_gene_reward

    cfg = _config()
    assert cfg["planner"]["log_reward_per_gene"] is False
    assert per_gene_reward(cfg) is False


def test_the_run_path_can_build_this_tasks_widths_from_the_config_alone():
    d = task_dims(_config())
    assert (d.obs_dim, d.horizon, d.action_sizes, d.measure_dim) == (11, 16, (25, 25), None)

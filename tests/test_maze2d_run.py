"""The test `configs/tasks/maze2d.yaml` cites by name.

That file says of every number in it: "the module is the source of truth and
`tests/test_maze2d_run.py` fails if the two drift apart, because a config that disagrees with the
environment builds a world model at the wrong width." The file did not exist. The citation was not
decoration -- it is the whole argument for writing the numbers down twice, and without the test the
config was a second, unchecked copy of five constants.

Instruction 031 section 4 asks for it to be fixed rather than for the citation to be deleted, which
is the right way round: the duplication is deliberate (a run has to be able to read the counts
without importing an environment), so what is missing is the check, not the copy.
"""
from __future__ import annotations

import pytest
import yaml

from latentflow.data.maze import N_TRAIN_EPISODES, N_VAL_EPISODES
from latentflow.envs.maze2d import GOAL_TOLERANCE, HORIZON, N_AGENTS, MazeConfig
from latentflow.eval.maze2d import maze_config_from
from latentflow.utils.task_dims import task_dims

CONFIG = "configs/tasks/maze2d.yaml"


def _load() -> dict:
    with open(CONFIG) as f:
        return yaml.safe_load(f)


@pytest.fixture
def task() -> dict:
    return _load()["task"]


# ------------------------------------------------- 1. every mirrored number against its module

@pytest.mark.parametrize("key,module_value,where", [
    ("horizon", HORIZON, "latentflow.envs.maze2d.HORIZON"),
    ("goal_tolerance", GOAL_TOLERANCE, "latentflow.envs.maze2d.GOAL_TOLERANCE"),
    ("n_train_episodes", N_TRAIN_EPISODES, "latentflow.data.maze.N_TRAIN_EPISODES"),
    ("n_val_episodes", N_VAL_EPISODES, "latentflow.data.maze.N_VAL_EPISODES"),
])
def test_each_mirrored_number_equals_the_module_it_names(task, key, module_value, where):
    assert key in task, f"{CONFIG} no longer declares `{key}`, which it says mirrors {where}"
    assert task[key] == module_value, (
        f"{CONFIG}'s `{key}` is {task[key]} and {where} is {module_value}. The config's own "
        f"comment makes the module the source of truth, so the config is the one that is wrong -- "
        f"unless the constant moved, in which case both move together with a D-row.")


def test_the_agent_count_is_one_of_the_pre_registered_six(task):
    """E6's curve is read against app:tasks's six points; a seventh is scope (E-5)."""
    assert int(task["n_agents"]) in {int(x) for x in N_AGENTS}, (
        f"task.n_agents {task['n_agents']} is not one of {sorted(N_AGENTS)}")


def test_the_config_is_the_two_agent_column_the_table_reads(task):
    """`tab:twoagent`'s Maze2D column is N = 2, so the committed default has to be 2."""
    assert int(task["n_agents"]) == 2


def test_the_per_gene_division_is_off_for_this_task():
    """D-39/DEV-004's division is by a gene count and is measured on GRN-500 only.

    This layer loads after the method config, so it overrides the `true` every method declares.
    `latentflow.planners.per_gene_reward` refuses the run outright if the line is lost, but by then
    the run has started; the config file carries the line and this is what keeps it there.
    """
    cfg = _load()
    assert cfg["planner"]["log_reward_per_gene"] is False


# ------------------------------------------------- 2. the numbers reach the objects that use them

def test_the_config_builds_the_maze_config_the_evaluation_scores_against(task):
    """The mirrored numbers are not decorative: this is the call site that reads them.

    This one cannot carry the weight on its own, and saying so is the point. While the config and
    the module agree, a `maze_config_from` that ignored `goal_tolerance` entirely would still
    satisfy every line below -- the value it falls back to is the value the config asks for. That
    was checked by sabotage: replacing the lookup with the bare constant leaves this test passing
    and fails only `test_a_mirrored_number_that_has_drifted_is_refused_rather_than_used`, which is
    therefore the test that does the work. Feeding this one a non-default tolerance is not an
    option, because the refusal above is the behaviour that is wanted.
    """
    built = maze_config_from(task)
    assert built.n_agents == int(task["n_agents"])
    assert built.horizon == int(task["horizon"])
    assert built.goal_tolerance == float(task["goal_tolerance"])


def test_an_unset_key_falls_back_to_the_module_default():
    built = maze_config_from({"n_agents": 2})
    assert built.horizon == HORIZON
    assert built.goal_tolerance == GOAL_TOLERANCE


def test_the_built_config_matches_the_dataclass_default_at_the_committed_values(task):
    """While config and module agree the two routes must be indistinguishable.

    If this ever fails while section 1 passes, `maze_config_from` is setting a field the config
    does not mention -- which would make the YAML and the dataclass disagree about a number that
    neither of them names.
    """
    assert maze_config_from(task) == MazeConfig(n_agents=int(task["n_agents"]))


@pytest.mark.parametrize("key,bad", [("horizon", 25), ("goal_tolerance", 0.5)])
def test_a_mirrored_number_that_has_drifted_is_refused_rather_than_used(task, key, bad):
    """A tolerance the environment was never characterised at is not a config change."""
    drifted = {**task, key: bad}
    with pytest.raises(ValueError, match=r"E-5"):
        maze_config_from(drifted)


def test_a_task_block_with_no_agent_count_is_refused():
    with pytest.raises(ValueError, match=r"n_agents"):
        maze_config_from({"horizon": HORIZON})


# ------------------------------------------------- 3. the widths the run path builds a model at

def test_the_observation_width_is_four_per_agent(task):
    """`observe()` is 2N positions then 2N velocities, so a drifted `n_agents` builds a wrong model.

    This is the failure the config file's comment is about: a config that disagrees with the
    environment "builds a world model at the wrong width", which trains and converges and means
    nothing.
    """
    dims = task_dims({"task": {"name": "maze2d", **task}})
    n = int(task["n_agents"])
    assert dims.obs_dim == 4 * n
    assert dims.horizon == HORIZON
    assert len(dims.action_sizes) == n, "one action axis per agent"

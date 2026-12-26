"""Every task config defines the axis `scripts/run.py` reads when it writes a record's `cell`.

`run.py` builds `extra["cell"]` per task, because "each task's axes are its own" -- a pixel record
carrying `n_agents: null` would invite a reader to average over an axis the task does not have.
The cost of dispatching per task is that the dispatch and the configs can drift apart silently,
and they did: the branch read `task["n_agents"]` for every non-GRN, non-pixel task, while only
`configs/tasks/maze2d.yaml` defines `n_agents`. PushT-2 defines `n_pushers`, so every PushT-2 run
raised KeyError *after* phase 1 had been trained and before anything was written -- which is why
no PushT-2 record existed to notice it from. E9's 70 runs are all PushT-2.

These tests read the configs and the dispatch together, so adding a task without its axis, or
renaming an axis in a config, fails here rather than at the end of a trained run.
"""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

# The axis `run.py` reads for each task, mirroring its dispatch. `grn500` has no cell at all --
# its table has one row per method -- and `pusht_pixel`'s axes come from CLI flags, not the
# config, so only its presence in the dispatch is checked, not a config key.
AXIS_BY_TASK = {"maze2d": "n_agents", "pusht2": "n_pushers"}
NO_CELL = {"grn500"}
CELL_FROM_CLI = {"pusht_pixel"}


def _task_block(name):
    with open(ROOT / f"configs/tasks/{name}.yaml") as fh:
        return yaml.safe_load(fh)["task"]


@pytest.mark.parametrize("task,axis", sorted(AXIS_BY_TASK.items()))
def test_task_config_defines_the_axis_the_record_reads(task, axis):
    block = _task_block(task)
    assert axis in block, (
        f"configs/tasks/{task}.yaml defines no {axis!r}, but scripts/run.py reads "
        f"task[{axis!r}] to build the record's cell; the run would raise KeyError after "
        f"phase 1 and write nothing"
    )
    assert int(block[axis]) >= 1


def test_every_task_config_is_covered_by_the_dispatch():
    """A new task config with no branch would fall through to `n_agents` and crash on write."""
    on_disk = {p.stem for p in (ROOT / "configs/tasks").glob("*.yaml")}
    accounted = set(AXIS_BY_TASK) | NO_CELL | CELL_FROM_CLI
    assert on_disk <= accounted, (
        f"task config(s) {sorted(on_disk - accounted)} have no branch in run.py's cell dispatch "
        f"and no entry here; a record write would read task['n_agents'] and raise"
    )


def test_run_py_dispatches_pusht2_before_the_n_agents_fallback():
    """The fix is order-sensitive: `pusht2` must be tested before the `n_agents` default."""
    src = (ROOT / "scripts/run.py").read_text()
    i_pusht2 = src.find('if args.task == "pusht2" else')
    i_fallback = src.find('{"n_agents": int(task["n_agents"]), "measurement": measurement}')
    assert i_pusht2 != -1, "run.py has no pusht2 branch in the cell dispatch"
    assert i_fallback != -1, "run.py's n_agents fallback is gone; update this test"
    assert i_pusht2 < i_fallback, (
        "run.py reaches the n_agents fallback before testing for pusht2, so PushT-2 records "
        "raise KeyError again"
    )

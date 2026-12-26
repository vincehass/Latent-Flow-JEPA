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

**The dispatch is read off the syntax tree, not off the file's text** (VERIFY report 076, and the
second instance of cycle 24's rule). The first version of this file hand-kept a mirror of the
dispatch and checked its order with `str.find` over the whole file, which meant: reverting the fix
failed one of the four tests, not three, because the other two were satisfied by the test's own
mirror and by a config key that was true while the bug existed; and a **comment** above `main()`
carrying the branch text made all four pass with the dispatch genuinely broken, since `find`
searches the whole file and a comment is text. A class of failure that leaves no trace -- the crash
lands after training and before any file appears, which is why no PushT-2 record ever existed to
notice it from -- cannot have a guard that passes on a string.

So `_cell_dispatch` locates the `IfExp` chain that builds `extra["cell"]` and returns its branches
in order, and `AXIS_BY_TASK` is **derived from that chain** rather than mirroring it. Immune to
comments, to a branch of the same text living in another function, and to reformatting.
"""
import ast
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

NO_CELL = {"grn500"}
CELL_FROM_CLI = {"pusht_pixel"}


def _cell_dispatch():
    """The `extra["cell"]` conditional, as `[(task or None for the fallback, {key: axis read})]`.

    `None` marks the final `orelse`, the branch every task without one of its own falls through
    to; that is the branch PushT-2 was reaching.
    """
    tree = ast.parse((ROOT / "scripts/run.py").read_text())
    chains = [v for node in ast.walk(tree) if isinstance(node, ast.Dict)
              for k, v in zip(node.keys, node.values)
              if isinstance(k, ast.Constant) and k.value == "cell" and isinstance(v, ast.IfExp)]
    assert len(chains) == 1, (
        f"expected exactly one conditional building extra['cell'], found {len(chains)}; "
        f"run.py's dispatch has moved and this file must follow it"
    )

    def axes_of(node):
        """`{record key: the task config key it reads}` for a branch's dict literal."""
        out = {}
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                for sub in ast.walk(v):
                    if (isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name)
                            and sub.value.id == "task" and isinstance(sub.slice, ast.Constant)):
                        out[k.value] = sub.slice.value
        return out

    branches, node = [], chains[0]
    while isinstance(node, ast.IfExp):
        test, name = node.test, None
        if (isinstance(test, ast.Compare) and len(test.comparators) == 1
                and isinstance(test.comparators[0], ast.Constant)):
            name = test.comparators[0].value
        branches.append((name, axes_of(node.body)))
        node = node.orelse
    branches.append((None, axes_of(node)))
    return branches


def _axis_by_task():
    """Which config key each task's branch reads, the fallback's named for the task it serves.

    The fallback reads `n_agents`, which only `maze2d` defines, so that is the task it is for.
    Derived, so a renamed axis or a new branch changes this dict without anyone editing it.
    """
    out = {}
    for name, axes in _cell_dispatch():
        if not axes:
            continue
        (axis,) = set(axes.values())
        out["maze2d" if name is None else name] = axis
    return out


AXIS_BY_TASK = _axis_by_task()


def _task_block(name):
    with open(ROOT / f"configs/tasks/{name}.yaml") as fh:
        return yaml.safe_load(fh)["task"]


def test_the_dispatch_was_read_and_is_not_empty():
    """If the chain stopped being found, every test below would pass vacuously."""
    assert AXIS_BY_TASK, "no task branch reads a config key; _cell_dispatch found nothing"
    assert set(AXIS_BY_TASK) == {"maze2d", "pusht2"}, AXIS_BY_TASK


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


def test_pusht2_is_dispatched_before_the_fallback():
    """Order in the chain, not position in the file: `pusht2` must be tested before the default.

    A conditional's fallback is reached by anything no earlier branch claimed, so this asserts a
    `pusht2` branch exists *and* that it is not the fallback -- the two halves of the original bug,
    which was not a missing branch but a branch that came too late to matter.
    """
    branches = _cell_dispatch()
    named = [name for name, _ in branches]
    assert "pusht2" in named, (
        "run.py's cell dispatch has no pusht2 branch, so PushT-2 falls through to the fallback "
        "and raises KeyError after phase 1 has trained"
    )
    assert named.index("pusht2") < named.index(None), (
        "pusht2 is the fallback or sits after it, so PushT-2 records raise KeyError again"
    )


def test_the_fallback_reads_an_axis_no_other_task_defines():
    """Why the fallback is safe *only* for maze2d, stated so the next task does not inherit it.

    The bug was that the fallback looked general and was not. A new task added with no branch of
    its own reaches it and reads a key its config does not define -- after training, writing
    nothing. `test_every_task_config_is_covered_by_the_dispatch` is what catches that, and this
    test is why that one matters.
    """
    fallback_axes = next(axes for name, axes in _cell_dispatch() if name is None)
    (axis,) = set(fallback_axes.values())
    defines = {p.stem for p in (ROOT / "configs/tasks").glob("*.yaml")
               if axis in _task_block(p.stem)}
    assert defines == {"maze2d"}, (
        f"the cell dispatch's fallback reads task[{axis!r}], which is defined by {sorted(defines)}; "
        f"it is only correct as a fallback while maze2d alone defines it"
    )

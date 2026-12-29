"""PushT-2's run path: the split loader, the refusals, and the shape of the record it writes.

`tab:twoagent`'s second group. These tests are about the run path and not about the environment or
the evaluator, which `tests/test_pusht.py` and `tests/test_eval_pusht2.py` cover. Two things here
are easy to get wrong in a way nothing downstream reports:

* **the task label.** `scripts/make_tables.py` looks a summary up by `task="PushT-2"`, so a label
  of `pusht2` would leave the whole group `\\TBD` however many runs had finished -- a silent
  failure, exactly the one the comment in `task_label` warns about for Maze2D-N.
* **the split sizes.** A run that used fewer episodes than the config declares is not comparable
  with the other eight methods, and nothing in the record would say so.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run import TASKS_WITH_A_RUN_PATH, load_pusht2_splits

from latentflow.envs.pusht import HORIZON, N_PUSHERS
from latentflow.utils.results import task_label


class _Args:
    def __init__(self, smoke=False):
        self.smoke = smoke


def _cfg(**over):
    with open(ROOT / "configs" / "tasks" / "pusht2.yaml") as fh:
        cfg = yaml.safe_load(fh)
    cfg["task"].update(over)
    return cfg


def _shard(tmp_path: Path, n: int, n_pushers: int = 2, obs_width: int | None = None) -> Path:
    """A shard in `gen_pusht2_data.py`'s own layout, small enough to write in a test."""
    root = tmp_path / f"n_{n_pushers}"
    root.mkdir(parents=True, exist_ok=True)
    width = 7 + 2 * n_pushers if obs_width is None else obs_width
    rng = np.random.default_rng(0)
    np.savez_compressed(
        root / "shard_0.npz",
        o_0=rng.normal(size=(n, width)).astype(np.float32),
        o_T=rng.normal(size=(n, width)).astype(np.float32),
        plans=rng.integers(0, 25, size=(n, HORIZON, n_pushers)).astype(np.int64),
        goals=rng.normal(size=(n, 2)).astype(np.float32),
        episode_index=np.arange(n, dtype=np.int64),
        is_train=(np.arange(n) < 5000),
    )
    return tmp_path


# --------------------------------------------------------------------------- the task is wired in
def test_the_task_has_a_run_path_now():
    assert "pusht2" in TASKS_WITH_A_RUN_PATH


def test_the_results_are_filed_under_the_name_the_table_reads():
    """`cell_value` looks the summary up by `task="PushT-2"`. Any other spelling leaves the group
    `\\TBD` with every run finished, and nothing reports it."""
    from make_tables import TABLES

    label = task_label({"task": {"name": "pusht2", "n_pushers": 2}})
    assert label == "PushT-2"
    assert label in {c.task for c in TABLES["tab:twoagent"].columns}


def test_the_label_carries_no_pusher_count():
    """Unlike `Maze2D-<N>` and `GRN-<n>`: `app:tasks` fixes two pushers and D-27 calibrated the
    friction around them, so another count is a different task (E-5), not another cell."""
    assert task_label({"task": {"name": "pusht2", "n_pushers": 4}}) == "PushT-2"


def test_the_run_path_refuses_nashconv_on_a_task_with_no_samplers():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run.py"), "--experiment", "_smoke/x",
         "--task", "grn500", "--method", "lf_gfn", "--seed", "0", "--nashconv", "--smoke"],
        check=False, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode != 0
    assert "GRN-500-2A" in out.stdout + out.stderr


# --------------------------------------------------------------------------- the split loader
def test_the_loader_reads_the_split_the_generator_writes(tmp_path):
    root = _shard(tmp_path, 6000)
    said = []
    train, val, split_file = load_pusht2_splits(_Args(), _cfg(), root, said.append)
    assert (len(train), len(val)) == (5000, 1000)
    assert split_file is None, "PushT-2 has no compositional holdout to name"
    assert "5000 train / 1000 validation" in said[0]


def test_a_short_training_split_is_refused_rather_than_run(tmp_path):
    root = _shard(tmp_path, 4000)
    with pytest.raises(SystemExit, match="gen_pusht2_data"):
        load_pusht2_splits(_Args(), _cfg(), root, lambda _m: None)


def test_a_short_validation_split_is_refused_because_selection_stops_being_comparable(tmp_path):
    root = _shard(tmp_path, 5400)
    with pytest.raises(SystemExit, match="not comparable across the nine"):
        load_pusht2_splits(_Args(), _cfg(), root, lambda _m: None)


def test_data_generated_for_another_pusher_count_is_refused(tmp_path):
    """The world model would be built at this run's width and fed the other one.

    Refused by `PushT2EndPointDataset` itself, not by the loader: the loader would check the same
    width against the same `n_pushers`, so its own check would be unreachable and it does not have
    one. This test is here, on the run path, because the run path is what the guarantee protects.
    """
    root = _shard(tmp_path, 6000, n_pushers=2, obs_width=15)
    with pytest.raises(ValueError, match=r"o_0 is 15 wide"):
        load_pusht2_splits(_Args(), _cfg(), root, lambda _m: None)


def test_a_smoke_run_may_use_a_short_split(tmp_path):
    """A smoke exists to prove the path runs; it is never aggregated, and its record goes under
    `results/_smoke/`. Only a FINAL run has to hold the counts the config declares."""
    root = _shard(tmp_path, 400)
    train, _val, _ = load_pusht2_splits(_Args(smoke=True), _cfg(), root, lambda _m: None)
    assert len(train) > 0


# --------------------------------------------------------------------------- the record's shape
def test_the_config_and_the_environment_agree_on_the_widths():
    from latentflow.utils.task_dims import task_dims

    d = task_dims(_cfg())
    assert d.obs_dim == 7 + 2 * N_PUSHERS
    assert d.horizon == HORIZON
    assert d.action_sizes == (25,) * N_PUSHERS


def test_the_run_block_records_the_keys_the_table_and_the_floor_row_read():
    """Read off the source rather than from a run, because a full PushT-2 run is minutes and this
    is a wiring question. `tests/test_run_end_to_end.py` is where a record is actually written."""
    src = (ROOT / "scripts" / "run.py").read_text()
    block = src[src.index('    if args.task == "pusht2":'):src.index('    if args.task == "maze2d":')]
    for key in ("**pusht2_metrics(outcome)", "**nashconv_metrics(nash_per_episode)",
                "**_collapse_metrics(full_run_health)", "plan_seconds_median",
                "counts_decided_by"):
        assert key in block, key
    # the goal is the block's, and the record says which slots were scored
    assert "goal_conditioned_log_reward" in block and "reward_slots(task)" in block


def test_the_record_carries_the_per_episode_log_reward_array():
    """DEV-031: the array the evaluation computes and used to discard reaches the record.

    Read off the source, like its neighbours above, because a full PushT-2 run is minutes. That is
    the weaker half of DEV-031's pass rule and is named as such: what it cannot show is that the
    expression evaluates, which the smoke run in build report 092 section 2 is for. What it does
    show is that the key is in THIS task's block and is the evaluation's own array rather than a
    recomputation -- a second mean taken somewhere else could drift from `mean_log_reward` while
    every assertion about the scalar still passed.
    """
    src = (ROOT / "scripts" / "run.py").read_text()
    block = src[src.index('    if args.task == "pusht2":'):src.index('    if args.task == "maze2d":')]
    assert '"per_episode": {"log_reward": [float(v) for v in outcome["log_reward"]]}' in block
    # Scoped to this task: no other episode-task block gained one (instruction 058 section 3).
    # GRN-500's fall-through has written `extra.per_episode` with every outcome key all along --
    # which is F-22's shape once more, a convention kept on one task and absent on the other three
    # -- so the count over the whole file is not 1 and an assertion that it were would be false
    # about code this item did not touch.
    # Scoped to this task, asserted on the whole file rather than per block: the GRN-500 path is
    # a fall-through with no `if args.task` of its own, so a block-boundary scan puts its
    # `extra.per_episode` inside whichever task block precedes it and the assertion fails about
    # code this item never touched.
    assert src.count('"per_episode": {"log_reward"') == 1


def test_the_record_says_where_this_tasks_noise_is():
    """A reader of a Maze2D-N record knows the dynamics were noisy; a reader of this one would
    assume the same unless the record says otherwise, and the pairing argument differs because of
    it."""
    src = (ROOT / "scripts" / "run.py").read_text()
    block = src[src.index('    if args.task == "pusht2":'):src.index('    if args.task == "maze2d":')]
    assert "observation only" in block


def test_a_committed_smoke_record_is_not_aggregated():
    """Belt and braces: the smoke records this item wrote live outside `results/` in the scratch
    directory, so there is nothing under `results/` claiming to be a PushT-2 run yet."""
    out = sorted((ROOT / "results").rglob("PushT-2/*/seed_*.json"))
    for p in out:
        rec = json.loads(p.read_text())
        assert "_smoke" in str(p) or rec["git_dirty"] is False, p

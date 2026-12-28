"""D-43's selection keys reach the record on **every** task's save path, not just GRN-500's.

`scripts/run.py` writes a record from five places -- one per task branch (`pusht_pixel` twice,
`pusht2`, `maze2d`) plus the GRN-500 fall-through -- and only the fall-through wrote the keys
`scripts/select_config.py` selects on. So a PushT-2 or Maze2D planner sweep produced twenty
records that measured the right thing on the right episodes and could not be selected, and the
refusal said the cause was tau.

That misattribution is the reason this file exists. Tau is real and GRN-500's refusal is correct:
`grn_metrics` leaves `success_rate` out when tau is absent, so the selection key is absent too and
`select_best` refuses by name. PushT-2 never needed tau -- it succeeds on a geometric
`success_radius` -- so `success_rate` is present (measured: 0.0 at all twenty PLDM configurations,
`results/main3_tune/PushT-2/pldm/`), and `val_episode_success_rate` was absent for an unrelated
reason wearing tau's explanation. One blocker hid behind another, and the message named the wrong
one.

Two halves, because either alone passes while the defect is live:

  * the behavioural half calls the writer with each task's real metric shape and asserts the keys
    appear exactly when the quantity they rename exists -- PushT-2 has `success_rate` and no
    `distance_mean`, so it gets the primary key and not the tie-break, and that asymmetry is the
    thing a reader of a PushT-2 tuning cell needs to know;
  * the structural half asserts, off the syntax tree, that `main()` reaches `save_result` through
    **no** direct call. A sixth task added tomorrow cannot forget a step it cannot reach around.
    Parsed rather than grepped for the reason `tests/test_run_cell_axes.py` gives at length: the
    first version of that guard passed on a comment carrying the branch's text.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from latentflow.utils.tuning import (
    PLANNER_SELECTION_METRIC,
    PLANNER_SELECTION_TIEBREAK,
    record_selection_keys,
)

RUN_PY = Path(__file__).resolve().parents[1] / "scripts" / "run.py"

# The metric shapes the four save paths actually produce, read off committed records rather than
# imagined. GRN-500's pair is what `grn_metrics` writes when tau is absent: no `success_rate`.
SHAPES = {
    "pusht2": {"success_rate": 0.0, "median_block_displacement": 0.002075},
    "grn500_without_tau": {"distance_mean": 3.14},
    "grn500_with_tau": {"success_rate": 0.4, "distance_mean": 3.14},
    "maze2d": {"success_rate": 0.0, "success_rate_agent": 0.25},
}


def _tune() -> dict:
    return {"config_index": 3, "selection_metric": PLANNER_SELECTION_METRIC}


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_primary_key_appears_exactly_when_success_rate_was_measured(shape):
    """Present when the task measured a success rate; absent when tau left it out."""
    metrics = dict(SHAPES[shape])
    extra = {"tune": _tune()}
    record_selection_keys(metrics, extra, _tune(), episode_seed=54321, n_episodes=50)
    assert (PLANNER_SELECTION_METRIC in metrics) == ("success_rate" in SHAPES[shape]), (
        f"{shape}: the selector keys on {PLANNER_SELECTION_METRIC}, and this task "
        f"{'measured' if 'success_rate' in SHAPES[shape] else 'did not measure'} a success rate")
    if "success_rate" in SHAPES[shape]:
        assert metrics[PLANNER_SELECTION_METRIC] == SHAPES[shape]["success_rate"]


def test_pusht2_gets_the_primary_key_and_no_tiebreak_because_it_records_no_distance():
    """The asymmetry itself, pinned: PushT-2 has a success rate and no mean final distance.

    D-43's tie-break is `val_episode_distance_mean` and PushT-2 computes no distance to goal, per
    episode or aggregate. Writing the tie-break from `median_block_displacement` would be the
    substitution instruction 089's own withdrawal exists to correct -- displacement is smallest for
    the planner that moves the block least, so on a pushing task that tie-break crowns the no-op.
    """
    metrics = dict(SHAPES["pusht2"])
    record_selection_keys(metrics, {"tune": _tune()}, _tune(), episode_seed=54321, n_episodes=50)
    assert metrics[PLANNER_SELECTION_METRIC] == 0.0
    assert PLANNER_SELECTION_TIEBREAK not in metrics
    assert "median_block_displacement" in metrics      # untouched, not renamed into the tie-break


def test_a_final_run_gets_no_validation_key_at_all():
    """`tune_record is None` is a test-set run: a validation key on it would invite selecting on it."""
    metrics = dict(SHAPES["grn500_with_tau"])
    extra: dict = {}
    record_selection_keys(metrics, extra, None, episode_seed=12345, n_episodes=100)
    assert PLANNER_SELECTION_METRIC not in metrics
    assert PLANNER_SELECTION_TIEBREAK not in metrics
    assert "tune" not in extra


def test_the_episode_set_travels_with_the_record():
    """Which episodes the numbers came from, so a test-set record cannot be selected by accident."""
    extra = {"tune": _tune()}
    record_selection_keys(dict(SHAPES["pusht2"]), extra, extra["tune"],
                          episode_seed=54321, n_episodes=50)
    assert extra["tune"]["episode_set"] == "validation"
    assert extra["tune"]["episode_seed"] == 54321
    assert extra["tune"]["n_episodes"] == 50


def test_main_reaches_save_result_through_no_direct_call():
    """The structural guarantee: a task branch cannot write a record without the keys.

    Four of five branches did exactly that, and nothing failed -- the records were well formed and
    complete except for two names, and the only symptom was a selector that refused for a reason
    belonging to a different task.
    """
    tree = ast.parse(RUN_PY.read_text())
    main = next((n for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    assert main is not None, "scripts/run.py has no main()"
    direct = [n for n in ast.walk(main)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
              and n.func.id == "save_result"]
    assert direct == [], (
        f"main() calls save_result directly at line(s) {[n.lineno for n in direct]}; every record "
        f"must go through the one writer that applies D-43's selection keys, or a task branch can "
        f"omit them and its tuning sweep becomes unselectable without anything failing")

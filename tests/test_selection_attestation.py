"""The selection metric read off a record's own attestation of its episode set.

`record_selection_keys` renames `success_rate` to `val_episode_success_rate` so that a selector
can never rank a test-set record by accident. It reached PushT-2's save path weeks after that
task's 28 planner records were written, so those records hold the quantity and not the name -- and
`scripts/select_config.py` refused them with a message about tau, which is GRN-500's reason.

What the prefix stands for, those records already say in their own words: `extra.episodes` is
`{"n": 50, "seed": 54321, "set": "validation"}`, written by the run. PROTOCOL item 28: require the
content, not the medium. So the selector renames at read time when all three of those agree with
the protocol, and refuses exactly as before when any of them does not.

Every case drives the real CLI. A unit test of `backfill_selection_keys` alone would pass with the
call wired to nothing, which is the hole instruction 031 section 5 exists for.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from latentflow.utils.tuning import (
    PLANNER_SELECTION_METRIC,
    PLANNER_SELECTION_TIEBREAK,
    attests_validation_episodes,
    backfill_selection_keys,
    tuning_seed,
)

VALIDATION = {"n": 50, "noise": "observation only, sd 0.01 (D-40)", "seed": 54321,
              "set": "validation"}


def _record(index: int, log_reward: float, *, episodes: dict | None = VALIDATION,
            success_rate: float | None = 0.0) -> dict:
    """One PushT-2 planner tuning record as instruction 089's twenty were actually written.

    The renamed key is ABSENT and `success_rate` is present, which is the state this file is
    about; `extra.episodes` is copied field for field from `results/main3_tune/PushT-2/pldm/
    seed_100.json`.
    """
    metrics = {"mean_log_reward": log_reward, "mean_log_reward_noop": -0.023048192947911078}
    if success_rate is not None:
        metrics["success_rate"] = success_rate
    extra = {"tune": {"config_index": index, "selection_metric": PLANNER_SELECTION_METRIC,
                      "selection_maximise": True,
                      "selection_tiebreak": PLANNER_SELECTION_TIEBREAK}}
    if episodes is not None:
        extra["episodes"] = episodes
    return {"seed": tuning_seed(index), "metrics": metrics, "extra": extra}


def _write(cell: Path, records: list[dict]) -> None:
    cell.mkdir(parents=True, exist_ok=True)
    for r in records:
        (cell / f"seed_{r['seed']}.json").write_text(json.dumps(r, indent=2, sort_keys=True))


def _select(root: Path, task: str, method: str):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/select_config.py"), "--experiment", "t",
         "--task", task, "--method", method, "--results-root", str(root), "--allow-incomplete"],
        check=False, capture_output=True, text=True, cwd=ROOT)


def _digests(cell: Path) -> dict[str, str]:
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest()
            for p in sorted(cell.glob("seed_*.json"))}


def test_a_record_that_attests_the_validation_set_is_selected_on_its_own_number(tmp_path):
    """The rename happens, is announced, and the value selected on is the record's `success_rate`.

    Announced matters as much as happening: a selector that silently changed which records it
    admits would make two runs of the same command over the same corpus differ with no trace in
    either output.
    """
    cell = tmp_path / "t" / "PushT-2" / "pldm"
    _write(cell, [_record(j, v) for j, v in enumerate([-0.0231, -0.0229, -0.0230, -0.0232])])
    out = _select(tmp_path, "pusht2", "pldm")
    text = out.stdout + out.stderr
    assert out.returncode == 0, text
    assert "4 of 4 records carry no 'val_episode_success_rate'" in text, text
    assert "validation / seed 54321 / 50 episodes" in text, text
    assert "PROTOCOL item 28" in text, text
    assert "nothing is written back" in text, text
    # It selected, and it selected under D-86 -- the metric it read is flat at the value the
    # records carry, so the tie-break decides, exactly as it does for a record carrying the name.
    assert "val_episode_success_rate = 0.000000" in text, text
    assert "decided by mean_log_reward = -0.022900000" in text, text
    assert json.loads((cell / "selected.json").read_text())["selected_config_index"] == 1


def test_the_selector_does_not_write_the_rename_back_to_the_records(tmp_path):
    """The corpus on disk is what the runs wrote, byte for byte, after a selection.

    A selector that persisted its own rename would make the records depend on who read them last,
    and the next reader could not tell a measured key from a backfilled one. The check is on the
    file's digest rather than on its parsed content, because an indent or a key order changing is
    the same defect one notch quieter.
    """
    cell = tmp_path / "t" / "PushT-2" / "pldm"
    _write(cell, [_record(j, -0.023 + 0.0001 * j) for j in range(4)])
    before = _digests(cell)
    assert _select(tmp_path, "pusht2", "pldm").returncode == 0
    assert _digests(cell) == before
    # And the key really is absent from the files, not merely unchanged in a corpus that had it.
    for p in sorted(cell.glob("seed_*.json")):
        assert PLANNER_SELECTION_METRIC not in json.loads(p.read_text())["metrics"], p


def test_a_record_scored_on_the_test_episode_set_is_refused(tmp_path):
    """The thing the prefix exists to prevent, now prevented by the attestation instead.

    `eval_seed` is 12345 and the test set is named `standard`, so a final record fails two of the
    three conditions. It must not be admitted by a route whose whole justification is that the
    record says which episodes it scored.
    """
    cell = tmp_path / "t" / "PushT-2" / "pldm"
    _write(cell, [_record(j, -0.023 + 0.0001 * j,
                          episodes={"n": 100, "seed": 12345, "set": "standard"})
                  for j in range(4)])
    out = _select(tmp_path, "pusht2", "pldm")
    text = out.stdout + out.stderr
    assert out.returncode != 0, text
    assert "The attestation route was tried and did not admit these records" in text, text
    assert "extra.episodes.set is 'standard', not 'validation'" in text, text
    assert "selected:" not in text, text


def test_each_of_the_three_conditions_refuses_on_its_own():
    """A set, a seed and a count: the partition is total and each limb is reached.

    Item 28's coverage half, in the small: a limb is not known to refuse a case it has never been
    given, and a route admitted on "the record says validation" must be checked against a record
    that says validation at the wrong seed or over half the episodes -- the two shapes that make
    numbers incomparable while reading correctly.
    """
    assert attests_validation_episodes(_record(0, -0.023), 54321, 50) is None
    cases = {
        "set": ({"n": 50, "seed": 54321, "set": "mirror-symmetric (E9)"},
                "extra.episodes.set is 'mirror-symmetric (E9)', not 'validation'"),
        "seed": ({"n": 50, "seed": 999, "set": "validation"},
                 "extra.episodes.seed is 999, not the protocol's validation_seed 54321"),
        "count": ({"n": 25, "seed": 54321, "set": "validation"},
                  "extra.episodes.n is 25, not the protocol's validation_episodes 50"),
        "absent": (None,
                   "no extra.episodes block, so the record does not say which episodes it scored"),
    }
    for name, (episodes, expected) in cases.items():
        why = attests_validation_episodes(_record(0, -0.023, episodes=episodes), 54321, 50)
        assert why == expected, (name, why)


def test_a_sweep_with_no_success_rate_at_all_still_refuses_and_still_names_tau():
    """GRN-500's refusal is untouched: there is nothing to rename, whatever the record attests.

    This is the door the route must not open. The two absences are different -- GRN-500 lacks the
    QUANTITY because `success_rate` needs tau and tau needs D-29's oracle, PushT-2 lacked only the
    NAME -- and `record_selection_keys`'s docstring turns on keeping them distinct. Asserted at the
    function rather than through the CLI because the message the CLI prints for this case is
    asserted in `test_degenerate_tiebreak.py`; what is asserted here is that the backfill declines
    to supply the quantity.
    """
    records = [_record(j, -0.3 + 0.01 * j, success_rate=None) for j in range(4)]
    out = backfill_selection_keys(records, 54321, 50)
    assert all(why is not None for _, why in out), out
    assert all("no 'success_rate' to rename" in why for _, why in out), out
    assert all(PLANNER_SELECTION_METRIC not in r["metrics"] for r, _ in out), records


def test_the_whole_committed_pusht2_planner_corpus_is_admitted():
    """All forty of them, measured on the repository rather than on a fixture.

    The fixtures above are hand-written copies of one record's shape, so they cannot show that the
    OTHER 39 agree with it -- `extra.episodes` could have gained its `seed` field partway through
    the sweep, or the SIGReg-WM arm could have been written by a different save path. The figure
    this asserts is the one instruction 105 depends on: every record the finals select from is
    admitted, and none is admitted for a reason other than its attestation.
    """
    cells = sorted((ROOT / "results/main3_tune/PushT-2").glob("*/"))
    records, by_cell, by_arm = [], {}, {}
    for cell in cells:
        if cell.name == "world_model":
            continue                                  # a phase-1 sweep: no episodes to attest
        rs = [json.loads(p.read_text()) for p in sorted(cell.glob("seed_*.json"))]
        by_cell[cell.name] = len(rs)
        by_arm[cell.name] = rs
        records.extend(rs)
    assert by_cell == {"pldm": 20, "sigreg_wm": 20}, by_cell

    # The corpus has two vintages, and the backfill exists for exactly one of them. PLDM's twenty
    # were written at 4bdc7f4, ten first-parent commits before a45368d introduced
    # `record_selection_keys`, so the writer that names the key did not yet exist and none of them
    # carries it. SIGReg-WM's twenty were re-drawn at aa03255, which has that writer, so all
    # twenty carry it natively. Asserting the split -- rather than "none of them carries it" --
    # is what keeps this test honest as the corpus ages: a third sweep run today joins the native
    # side, and a test that demanded the absence would fail for the right code.
    native = {c: sum(1 for r in rs if PLANNER_SELECTION_METRIC in r["metrics"])
              for c, rs in by_arm.items()}
    assert native == {"pldm": 0, "sigreg_wm": 20}, native

    out = backfill_selection_keys(records, 54321, 50)
    assert [why for _, why in out if why is not None] == []
    assert {r["metrics"][PLANNER_SELECTION_METRIC] for r, _ in out} == {0.0}
    # And the quantity renamed is the record's own, not a constant that happens to match. This
    # holds on both vintages at once: on the backfilled side because the rename copies it, and on
    # the native side because the writer wrote the same number under both names.
    assert all(r["metrics"][PLANNER_SELECTION_METRIC] == r["metrics"]["success_rate"]
               for r, _ in out)

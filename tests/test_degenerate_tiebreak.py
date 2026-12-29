"""D-86 in the selector: a saturated selection metric may be broken by `mean_log_reward`.

`scripts/select_config.py` refused two different situations with one message. ESC-008's -- a
planner block ranked on a phase-1 metric, where the metric saw nothing the sweep varied -- stays
refused unconditionally. PushT-2's -- `success_rate` 0.0 at every configuration because none
succeeds -- selects on D-86's tie-break, and only when the tie-break is on every record and has a
unique argmax.

Every case here drives the real CLI rather than `resolve_degenerate_sweep` alone: the refusal and
the selection are both things a reader sees in that script's output, and a unit test of the
decision function would pass with the decision wired to nothing (instruction 031 section 5, and
the hole VERIFY report 127 section 3 found in exactly that shape).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from latentflow.utils.tuning import (
    PLANNER_SELECTION_METRIC,
    PLANNER_SELECTION_TIEBREAK,
    WORLD_MODEL_SELECTION_METRIC,
    tuning_seed,
)


def _record(index: int, metric: str, value: float, *, maximise: bool,
            tiebreak: str | None, log_reward: float | None, noop: float | None = -0.023048193,
            extra_metrics: dict | None = None) -> dict:
    metrics = {metric: value, "n_val_examples": 500}
    if log_reward is not None:
        metrics["mean_log_reward"] = log_reward
    if noop is not None:
        metrics["mean_log_reward_noop"] = noop
    metrics.update(extra_metrics or {})
    return {"seed": tuning_seed(index), "metrics": metrics,
            "extra": {"tune": {"config_index": index, "selection_metric": metric,
                               "selection_maximise": maximise,
                               "selection_tiebreak": tiebreak}}}


def _write(cell: Path, records: list[dict]) -> None:
    cell.mkdir(parents=True, exist_ok=True)
    for r in records:
        (cell / f"seed_{r['seed']}.json").write_text(json.dumps(r))


def _select(root: Path, task: str, method: str, experiment: str = "t"):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/select_config.py"), "--experiment", experiment,
         "--task", task, "--method", method, "--results-root", str(root), "--allow-incomplete"],
        check=False, capture_output=True, text=True, cwd=ROOT)


def _pusht2_sweep(values: list[float | None], noop: float | None = -0.023048193) -> list[dict]:
    """Twenty PushT-2 configurations' shape: the planner metric flat at 0.0, log-reward varying.

    `val_episode_distance_mean` is deliberately absent from the metrics while the records still
    NAME it as their tie-break, because that is what instruction 089's twenty PLDM records do:
    `record_selection_keys` writes the rename only for a quantity the task computes, and PushT-2
    computes no mean distance.
    """
    return [_record(j, PLANNER_SELECTION_METRIC, 0.0, maximise=True,
                    tiebreak=PLANNER_SELECTION_TIEBREAK, log_reward=v, noop=noop,
                    extra_metrics={"success_rate": 0.0})
            for j, v in enumerate(values)]


def test_a_phase_one_metric_on_a_planner_grid_is_still_refused(tmp_path):
    """ESC-008, unweakened: a discriminating `mean_log_reward` must not rescue it.

    This is the case the separation is for. A GRN-500 planner sweep ranked on
    `val_end_point_relative` also carries a `mean_log_reward` that varies across its
    configurations, so the instruction's three conditions all hold -- and selecting on it would be
    exactly the fault ESC-008 was raised about, because the flat metric is one no planner can
    move. What refuses it is the metric's identity, before the three conditions are reached.
    """
    _write(tmp_path / "t" / "GRN-500" / "lf_gfn",
           [_record(j, WORLD_MODEL_SELECTION_METRIC, 0.29459766032660406, maximise=False,
                    tiebreak=None, log_reward=-0.3 + 0.01 * j) for j in range(4)])
    out = _select(tmp_path, "grn500", "lf_gfn")
    text = out.stdout + out.stderr
    assert out.returncode != 0, text
    assert "ESC-008" in text, text
    assert "which a planner grid cannot move" in text, text
    assert "selected:" not in text, text


def test_a_saturated_planner_metric_selects_on_the_ruled_tiebreak(tmp_path):
    """PushT-2's case: it selects, names the tie-break, and prints D-86's three caveats."""
    cell = tmp_path / "t" / "PushT-2" / "pldm"
    _write(cell, _pusht2_sweep([-0.0231, -0.0229, -0.0230, -0.0232]))
    out = _select(tmp_path, "pusht2", "pldm")
    text = out.stdout + out.stderr
    assert out.returncode == 0, text
    assert "mean_log_reward, highest wins" in text, text
    assert "4 distinct values across 4 configurations" in text, text
    assert "unique argmax" in text, text
    # The three caveats, each on the quantity that makes it checkable rather than as a phrase.
    assert "mean SQUARED end-state distance" in text, text
    assert "mean_log_reward_noop = -0.023048" in text, text
    assert "2 of 4 configurations beat their own no-op" in text, text
    assert "spans 0.0003" in text and "at one seed each" in text, text
    assert "decided by mean_log_reward = -0.022900000" in text, text
    assert "beats doing nothing" in text, text
    written = json.loads((cell / "selected.json").read_text())
    assert written["selected_config_index"] == 1, written      # -0.0229 is the highest
    assert written["metric"] == PLANNER_SELECTION_METRIC, written


def test_a_tiebreak_missing_from_some_records_refuses_rather_than_selecting(tmp_path):
    """Selection over the subset that carries the tie-break is not a selection over the sweep."""
    records = _pusht2_sweep([-0.0231, -0.0229, None, -0.0232])
    _write(tmp_path / "t" / "PushT-2" / "pldm", records)
    out = _select(tmp_path, "pusht2", "pldm")
    text = out.stdout + out.stderr
    assert out.returncode != 0, text
    assert "1 of 4 records have no finite 'mean_log_reward'" in text, text
    assert "not a selection over the sweep" in text, text
    assert "selected:" not in text, text


def test_a_tiebreak_without_a_unique_argmax_refuses(tmp_path):
    """The bar is a unique argmax, not "more than one value".

    Three values across four configurations satisfies "it discriminates" and still leaves the
    winner to sort order, which is the fault the guard exists for. Not load-bearing on either
    committed sweep (20 of 20 and 8 of 8 distinct values); the bar is.
    """
    _write(tmp_path / "t" / "PushT-2" / "pldm",
           _pusht2_sweep([-0.0229, -0.0229, -0.0230, -0.0232]))
    out = _select(tmp_path, "pusht2", "pldm")
    text = out.stdout + out.stderr
    assert out.returncode != 0, text
    assert "2 of 4 records tie at the best mean_log_reward" in text, text
    assert "no unique argmax" in text, text
    assert "selected:" not in text, text


def test_the_noop_caveat_says_so_when_the_reference_is_absent(tmp_path):
    """A caveat that cannot be computed is printed as uncomputable, not omitted.

    PROTOCOL item 21's shape: the three caveats are what makes the number honest, and a cell
    selected from records with no no-op reference has one fewer of them -- which the output has to
    say, because a reader who sees two caveats cannot tell a missing one from a satisfied one.
    """
    _write(tmp_path / "t" / "PushT-2" / "pldm",
           _pusht2_sweep([-0.0231, -0.0229, -0.0230, -0.0232], noop=None))
    out = _select(tmp_path, "pusht2", "pldm")
    text = out.stdout + out.stderr
    assert out.returncode == 0, text
    assert "CANNOT be made here" in text, text
    assert "beat their own no-op" not in text, text

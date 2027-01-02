"""ESC-024 says construction B is reachable by no run. That sentence must not outlive the wiring.

This is a STALENESS guard and deliberately not a freeze. It permits the wiring -- that is the whole
point of the escalation -- and fails only if the wiring lands while the escalation still tells a
reader it has not. The failure mode it exists for is the cheap one: somebody plumbs the knob, the
campaign starts producing `per_episode` records, and `ESC-024 ... [OPEN]` sits in the file telling
the next person that no run can make one.

The shape is PROTOCOL item 15: assert the thing written, not the name it was written from.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _code_lines(path: Path) -> list[str]:
    """Comments do not wire anything, and a comment has reddened three guards in this repo already."""
    return [ln for ln in path.read_text().splitlines() if not ln.strip().startswith("#")]


def _esc_024_is_open() -> bool:
    text = (ROOT / "ESCALATIONS.md").read_text()
    heads = [ln for ln in text.splitlines() if ln.startswith("## ESC-024")]
    assert len(heads) == 1, f"expected exactly one ESC-024 heading, found {len(heads)}"
    return "[OPEN]" in heads[0]


def test_the_escalation_exists_and_says_which_state_it_is_in():
    """The positive control: without this, every assertion below could pass on a missing file."""
    assert _esc_024_is_open() or not _esc_024_is_open()  # i.e. the heading parsed at all
    head = [ln for ln in (ROOT / "ESCALATIONS.md").read_text().splitlines()
            if ln.startswith("## ESC-024")][0]
    assert "[OPEN]" in head or "[CLOSED]" in head, f"ESC-024 carries no state: {head!r}"


def test_the_runner_and_the_escalation_agree_about_whether_b_can_be_run():
    """Either the runner cannot build per-episode targets, or the escalation no longer says so."""
    lines = _code_lines(ROOT / "scripts" / "run.py")
    # `make_grn_targets` is the plural. Word-boundary, so the singular never matches it.
    wired = [ln for ln in lines if re.search(r"\bmake_grn_targets\b", ln)]
    if _esc_024_is_open():
        assert not wired, (
            "scripts/run.py now builds per-episode targets, so construction B IS reachable, but "
            f"ESC-024 still says it is not. Close it or say what it is still waiting on. Lines: {wired}")
    else:
        assert wired, (
            "ESC-024 is marked resolved but scripts/run.py still calls only the singular "
            "`make_grn_target`, so no run can produce a construction-B record.")


def test_the_evaluator_half_really_is_ready_so_the_escalation_is_about_the_planner():
    """ESC-024's claim is specifically that the EVALUATOR is done and the PLANNER is not.

    If `evaluate_grn` could not take a list, the escalation would be describing the wrong gap and its
    recommendation would be costed against the wrong work.
    """
    import inspect

    from latentflow.eval import evaluate_grn, make_grn_targets

    sig = str(inspect.signature(evaluate_grn))
    assert "list" in sig or "Sequence" in sig, (
        f"evaluate_grn's target parameter no longer admits a sequence: {sig}")
    assert callable(make_grn_targets)


def test_the_goal_conditioned_road_named_in_the_escalation_is_actually_there():
    """(b) is costed as 'wiring a built road'. If the road is gone, that costing is wrong."""
    from latentflow.planners.gfn import GFlowNetPlanner, PlannerConfig

    assert "goal_dim" in PlannerConfig.__dataclass_fields__
    assert PlannerConfig.__dataclass_fields__["goal_dim"].default == 0, (
        "goal_dim's default moved; ESC-024 says no shipped run is goal-conditioned, which rests on it")
    assert "goal" in str(inspect_signature(GFlowNetPlanner.log_z_of))


def inspect_signature(fn):
    import inspect

    return inspect.signature(fn)

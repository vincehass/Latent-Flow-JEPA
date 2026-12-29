"""Instruction 106 §1.3's pass rule, tested on the thing it will be used on.

The rule was fixed before stage A ran, so these tests were written before its records existed. They
assert what the rule *does*, not what it is called: that the primary quantity is a difference and
that asking for a ratio raises; that a seed without its own control is refused rather than dropped;
that the three-seed range says of itself that it is not a second condition; and -- the limb this
instruction actually needed -- that a record under `results/_smoke/` is refused however sound it is
in every other respect.
"""

import json
import pathlib

import pytest

from latentflow.utils.rollout_budget import (
    CONTROL_ETA,
    ROLLOUT_PRIMARY,
    aggregation_violations,
    paired_differences,
    rank_credit,
    ratio_against_control,
    stage_a_verdict,
    three_seed_range,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEEDS = (107, 116, 119)


def _cells(control, low, high):
    """`(seed, eta) -> value` from three triples, in the shape the rule consumes."""
    out = {}
    for seed, c, lo, hi in zip(SEEDS, control, low, high):
        out[(seed, CONTROL_ETA)] = c
        out[(seed, 1.0)] = lo
        out[(seed, 10.0)] = hi
    return out


def _record(steps=40000, fraction=1.0, dirty=False):
    return {"metrics": {"wm_steps": steps, ROLLOUT_PRIMARY: 0.1},
            "extra": {"tune": {"budget_fraction": fraction}}, "git_dirty": dirty}


def test_the_primary_quantity_is_a_difference_and_the_ratio_raises():
    with pytest.raises(NotImplementedError) as exc:
        ratio_against_control(0.12, 0.03)
    assert "DIFFERENCE" in str(exc.value)
    # and the reason names the thing that makes a ratio meaningless here
    assert "both sides of zero" in str(exc.value)


def test_a_seed_without_its_own_control_is_refused_not_dropped():
    cells = _cells([0.01, 0.02, 0.03], [0.05, 0.06, 0.07], [0.08, 0.09, 0.10])
    del cells[(116, CONTROL_ETA)]
    with pytest.raises(ValueError) as exc:
        paired_differences(cells)
    assert "[116]" in str(exc.value) and "must not be dropped" in str(exc.value)


def test_one_arm_clearing_all_three_seeds_passes_and_names_the_arm():
    # eta = 1.0 clears at every seed; eta = 10.0 does not.
    v = stage_a_verdict(_cells([0.01, 0.02, 0.03], [0.05, 0.06, 0.07], [0.00, 0.09, 0.10]))
    assert v["passed"] is True
    assert v["passing_arms"] == [1.0]
    assert v["per_arm_all_seeds_positive"] == {1.0: True, 10.0: False}
    assert v["grants_eligibility"] is False


def test_the_arm_wise_and_per_seed_readings_are_reported_apart():
    """The case the two readings disagree on, which is why both are returned.

    Neither arm clears all three on its own -- eta = 1.0 fails at seed 107 and eta = 10.0 fails at
    seed 119 -- but at each seed one of them does. The arm-wise reading rules and fails; the
    lenient reading passes, and is reported rather than hidden.
    """
    v = stage_a_verdict(_cells([0.05, 0.05, 0.05], [0.01, 0.09, 0.09], [0.09, 0.09, 0.01]))
    assert v["passed"] is False
    assert v["passing_arms"] == []
    assert v["passed_lenient"] is True


def test_the_three_seed_range_declares_that_it_is_not_a_second_condition():
    r = three_seed_range({107: 0.04, 116: 0.01, 119: 0.09})
    assert (r["low"], r["high"]) == (0.01, 0.09)       # the min and max, not a bootstrap
    assert r["all_positive"] is True
    assert r["is_not_a_second_condition"] is True
    assert "adds no evidence" in r["note"]


def test_rank_credit_is_the_excess_over_the_controls_own_rise():
    # control rose to 20 at every seed; eta = 1.0 reaches 22 and eta = 10.0 reaches 18.
    credit = rank_credit(_cells([20.0, 20.0, 20.0], [22.0, 22.0, 22.0], [18.0, 18.0, 18.0]))
    assert credit[1.0] == {107: 2.0, 116: 2.0, 119: 2.0}
    assert credit[10.0] == {107: -2.0, 116: -2.0, 119: -2.0}


@pytest.mark.parametrize("path,why", [
    ("results/_smoke/esc016_decode_rollout_fullbudget/x/seed_107.json", "_smoke"),
    ("results/i106_rollout_40k/decode_rollout_eta1.0/x/seed_107.json", None),
])
def test_the_path_decides_whether_a_record_may_be_read(path, why):
    problems = aggregation_violations(path, _record(), 40000)
    if why is None:
        assert problems == []
    else:
        assert len(problems) == 1 and "D-88" in problems[0]


def test_a_smoke_record_is_refused_even_though_nothing_else_about_it_is_wrong():
    """The twelve records instruction 106 reasons from, in the shape they are actually in.

    Clean tree, full budget fraction, a real 20,000-step run -- and unreadable, because of where it
    sits. A guard that checked only the budget and the dirty flag would admit all twelve, which is
    the failure this limb exists for.
    """
    path = "results/_smoke/esc016_decode_rollout_fullbudget/GRN-500/world_model/seed_107.json"
    problems = aggregation_violations(path, _record(steps=20000), 20000)
    assert [p for p in problems if "_smoke" in p], problems
    assert not [p for p in problems if "budget_fraction" in p or "git_dirty" in p], problems


def test_the_twelve_existing_records_are_all_under_the_excluded_path():
    """Measured on the repository: every committed `decode_rollout_eta` record is a smoke record.

    This is the finding, asserted rather than described. If a non-smoke one ever lands, this test
    fails and the report that quotes the rule has to be re-read -- which is the right trigger.

    The twelve are **not** one budget, which is the second thing this asserts. Instruction 106
    describes them as "at 20,000 world-model steps"; six of them ran at **10,000** under
    `tuning_budget_fraction = 0.5`, which is report 080 §2's half-budget trap, and only the six
    under `_fullbudget/` reached 20,000. Both halves are refused by the path limb either way, so
    nothing in the rule turns on it -- but a report quoting "the twelve records at 20,000 steps"
    would be quoting a population that does not exist, and the count is the qualifier (PROTOCOL
    item 27).
    """
    found = sorted(ROOT.glob("results/**/esc016_decode_rollout*/**/seed_*.json"))
    assert len(found) == 12, [str(p) for p in found]
    by_steps = {}
    for p in found:
        rel = str(p.relative_to(ROOT))
        rec = json.loads(p.read_text())
        assert rec["git_dirty"] is False, rel          # sound in every other respect
        steps = rec["metrics"]["wm_steps"]
        by_steps[steps] = by_steps.get(steps, 0) + 1
        # The path limb fires on every one of them, whatever its budget.
        assert [v for v in aggregation_violations(rel, rec, steps) if "_smoke" in v], rel
    assert by_steps == {10000: 6, 20000: 6}, by_steps

"""`scripts/calibrate_pusht_pixel.py`: the selection rule and the guard, ESC-015 / instruction 019 §4.

The measurement itself is tested in `tests/test_pusht_pixel.py`, against the committed records. What
is tested here is the part of the script that encodes Vincent's ruling rather than the physics:

* `choose` takes the **largest** friction reaching SR 0.5, not the best one. That distinction is the
  ruling -- it keeps pixel Push-T's physics as close to PushT-2's as solvability allows -- and it is
  exactly the kind of line that gets "simplified" into `max(..., key=sr)` by someone reading it as a
  search for the best configuration.
* It reports whether the floor was reached at all, because §4's fallback ("if no value reaches 0.5,
  take the value with the highest SR and say so in the build report") is a different claim about the
  task and must not be silently presented as a calibration.
* `check_held_fixed` refuses to calibrate if any other D-27 constant has moved, so a friction chosen
  against some other environment can never be adopted.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibrate_pusht_pixel import (
    FRICTIONLOSSES,
    HELD_FIXED,
    SR_FLOOR,
    check_held_fixed,
    choose,
    pixel_env,
)

from latentflow.envs.pusht import PushTConfig


def rows(*pairs):
    """`(frictionloss, sr)` pairs as the rows `choose` consumes."""
    return [{"block_frictionloss": k, "sr_1_pusher": sr, "demo_sr": 0.0} for k, sr in pairs]


def test_the_grid_is_instruction_019s_and_not_a_range_to_widen():
    assert FRICTIONLOSSES == (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
    assert SR_FLOOR == 0.5


def test_choose_takes_the_largest_value_reaching_the_floor_and_not_the_best():
    """The ruling, in one assertion: 0.5 scores far better and must not be chosen.

    These are the measured shape of the real grid -- SR falls as friction rises -- so a rule that
    maximised SR would pick the loosest, easiest physics every time.
    """
    got, reached = choose(rows((0.5, 0.867), (1.0, 0.733), (1.5, 0.683), (2.0, 0.567),
                               (2.5, 0.200), (3.0, 0.0), (3.5, 0.0)))
    assert got["block_frictionloss"] == 2.0
    assert reached is True


def test_a_value_exactly_at_the_floor_counts_as_reaching_it():
    got, reached = choose(rows((1.0, 0.9), (2.0, 0.5)))
    assert got["block_frictionloss"] == 2.0 and reached is True


def test_a_value_just_under_the_floor_does_not():
    got, reached = choose(rows((1.0, 0.9), (2.0, 0.49)))
    assert got["block_frictionloss"] == 1.0 and reached is True


def test_when_nothing_reaches_the_floor_choose_says_so_and_returns_the_best():
    """§4's fallback. `reached` is what the build report has to print, so it must be false here."""
    got, reached = choose(rows((0.5, 0.3), (1.0, 0.4), (2.0, 0.2)))
    assert got["block_frictionloss"] == 1.0
    assert reached is False


def test_a_tie_under_the_floor_breaks_towards_the_looser_physics():
    """Two values with the same SR and neither reaching the floor: report the smaller friction.

    Arbitrary either way, but it has to be decided somewhere rather than left to dict order, and
    the smaller value is the one more likely to be solvable with a better search.
    """
    got, reached = choose(rows((1.0, 0.3), (2.0, 0.3)))
    assert got["block_frictionloss"] == 1.0 and reached is False


def test_the_guard_passes_on_pusht2s_own_constants():
    check_held_fixed(pixel_env(2.0).base.cfg)


@pytest.mark.parametrize("field", sorted(HELD_FIXED))
def test_the_guard_refuses_a_run_in_which_any_other_d27_constant_has_moved(field):
    """One parametrisation per held constant, so none of them can quietly stop being checked."""
    from dataclasses import replace
    cfg = replace(PushTConfig(n_pushers=1), **{field: HELD_FIXED[field] + 1})
    with pytest.raises(SystemExit, match="019"):
        check_held_fixed(cfg)


def test_the_held_constants_are_the_ones_instruction_019_names():
    assert HELD_FIXED == {"block_mass": 1.8, "pusher_force": 4.0, "horizon": 16,
                          "goal_min": 0.13, "goal_max": 0.17, "success_radius": 0.05}

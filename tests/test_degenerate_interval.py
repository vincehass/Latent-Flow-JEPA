"""F-33: a bootstrap interval of width zero is a constant input, not a precise null.

The hazard is not arithmetical -- the bootstrap is doing exactly what it is defined to do. It is
**typographical**: `0.0 [0.0, 0.0]` and `+0.1957 [+0.0761, +0.3152]` in the same table tell a reader
the first is the better-determined measurement, when the first determined nothing at all.

So this file asserts two things and deliberately not a third. It asserts that the collapse really is
a property of a constant input (so the row is describing the cause correctly), and that a
non-constant input of the same shape does NOT collapse (so the claim is not about small samples or
about this seed). It does **not** assert that any particular caller formats it a certain way: there
is no central table renderer in this repo, and a guard pointed at a renderer that does not exist
would pass forever while the hazard sat in whichever script printed the cell.
"""
from __future__ import annotations

import numpy as np

from latentflow.eval.norman_inverse import bootstrap_ci


def test_a_constant_input_collapses_the_interval_to_zero_width():
    """The exact case in instruction 111's record: every episode's difference is zero."""
    lo, hi = bootstrap_ci(np.zeros(50), seed=0)
    assert lo == 0.0 and hi == 0.0
    assert hi - lo == 0.0, "the record's [0.0, 0.0] must be reproducible, or F-33 describes nothing"


def test_it_is_the_CONSTANCY_and_not_the_value_zero():
    """A constant seven collapses identically. If this failed, the row would be about zeros."""
    lo, hi = bootstrap_ci(np.full(50, 7.0), seed=0)
    assert lo == hi == 7.0


def test_the_same_shape_with_any_variation_does_not_collapse():
    """The control that stops the row being read as 'bootstraps collapse at n = 50'.

    One episode differing is enough to give the interval width, so the collapse cannot be blamed on
    the sample size, on the resample count, or on the seed.
    """
    x = np.zeros(50)
    x[0] = 1.0
    lo, hi = bootstrap_ci(x, seed=0)
    assert hi > lo, "a vector with one non-zero entry still gave a zero-width interval"


def test_a_near_constant_input_gives_a_width_that_is_small_but_not_zero():
    """The boundary, measured rather than asserted: the width degrades continuously.

    This is what makes zero width diagnostic. A genuinely tight measurement is tight by a *small*
    width, never by an exactly zero one, so a reader who sees 0.0 is not looking at precision.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1e-9, size=50)
    lo, hi = bootstrap_ci(x, seed=0)
    assert 0.0 < (hi - lo) < 1e-8, f"width {hi - lo!r} is not in the expected band"


def test_an_all_nan_input_is_not_reported_as_a_zero_width_interval():
    """The adjacent trap: an empty or all-NaN input must not be mistaken for a constant one.

    `bootstrap_ci` drops non-finite values, so this reaches the same `size == 0` branch as an empty
    vector. It returns NaN rather than 0.0, which is the right answer -- a NaN cell is visibly
    missing, while a 0.0 cell is a number a table will print.
    """
    lo, hi = bootstrap_ci(np.full(10, np.nan), seed=0)
    assert np.isnan(lo) and np.isnan(hi)

"""`scripts/fig_penalty_scale.py` -- the claim the figure is allowed to carry.

ESC-022 says our SIGReg-WM applies "essentially no penalty" below the weight function's
bandwidth, and calls the statistic there a data-independent constant. Computing the curve
shows that **the constancy is true of both bandwidths and therefore discriminates
nothing**: at a latent scale below ~0.1 the penalty value is flat to four significant
figures at 0.00129 for the shipped bandwidth and at 52.3 for the repaired one. What
separates them is the **gradient**, which is what a training term is for. These tests pin
that, so a later reader cannot restore the weaker claim from the escalation's wording.
"""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.baselines.sigreg import N_NODES, N_PROJECTIONS
from scripts.fig_penalty_scale import (
    CORPUS_SCALES, COLLAPSED_SCALE, OPERATING_BAND, curve,
)

DIM, BATCH, SEED = 128, 256, 0


@pytest.fixture(scope="module")
def curves():
    # index 0 a collapsed latent, 1 inside the flat region, 2-3 the measured band, 4 unit scale
    scales = np.asarray([COLLAPSED_SCALE, 1e-2, *OPERATING_BAND, 1.0])
    return scales, curve(scales, 0.1, DIM, BATCH, SEED), curve(scales, 1.0, DIM, BATCH, SEED)


def test_the_operating_band_is_the_one_measured_from_the_records():
    """The band is read from `val_per_dim_std_median`, not chosen. An earlier version of
    the script asserted (1e-2, 1e0) and was wrong at the low end by four decades."""
    assert OPERATING_BAND == (0.120, 0.290)
    assert COLLAPSED_SCALE == pytest.approx(1.5e-6)


def test_the_marked_scales_are_labelled_as_populations_and_not_as_collapse():
    """`val_per_dim_std_median` is a SCALE; collapse in this project is low effective rank.

    The corpus proves they are independent: at essentially one scale (1.23e-4) the
    SIGReg-WM tuning sweep holds effective ranks from 1.59 to 112.8. An earlier version of
    this script marked these groups "collapsed" and said the ten SIGReg-WM finals were in
    a collapsed regime -- they are rank 111.1 of 128 and trained under the REPAIRED
    bandwidth. This test exists so that the word cannot come back.
    """
    assert len(CORPUS_SCALES) == 3
    scales = [x for x, _ in CORPUS_SCALES]
    assert scales == sorted(scales)
    labels = " ".join(name for _, name in CORPUS_SCALES).lower()
    assert "collaps" not in labels
    assert "rank" in labels                       # every marker states the rank it carries
    assert any("finals" in name and "111" in name for _, name in CORPUS_SCALES)


def test_value_flatness_does_not_discriminate_the_two_bandwidths(curves):
    """Both are flat below the band, so flatness of the VALUE is not the finding."""
    _, shipped, repaired = curves
    for values in (shipped[0], repaired[0]):
        assert values[0] == pytest.approx(values[1], rel=1e-3)
    # Non-vacuous: the flat region ends BELOW the band, which is why index 1 is 1e-2 and
    # not the band's lower edge. At 0.12 the shipped value has already begun to move.
    assert shipped[0][2] != pytest.approx(shipped[0][1], rel=1e-3)


def test_the_gradient_is_what_separates_them(curves):
    """At the scale our encoders occupy the repaired gradient is ~10^4 times the shipped
    one, and at a collapsed latent ~10^4 again. This is the figure's claim."""
    _, shipped, repaired = curves
    for i in (2, 3):                                   # the two band edges
        assert repaired[1][i] / shipped[1][i] > 1e3
    assert repaired[1][0] / shipped[1][0] > 1e3

    assert shipped[1][0] < 1e-9                        # inert at a collapsed latent
    assert repaired[1][0] > 1e-7

    # The finals' own scale. The gradient there is real, but the SHIPPED column is
    # counterfactual for those ten records: they trained under bandwidth 1.0. Nothing in
    # this file may be read as explaining their behaviour.
    finals = CORPUS_SCALES[1][0]
    sh = curve(np.asarray([finals]), 0.1, DIM, BATCH, SEED)
    rp = curve(np.asarray([finals]), 1.0, DIM, BATCH, SEED)
    assert sh[1][0] < 1e-8
    assert rp[1][0] / sh[1][0] > 1e3


def test_both_bandwidths_put_their_minimum_at_the_standard_normal(curves):
    """A sanity check on the statistic itself: the penalty measures distance from N(0, I),
    so a unit-scale standard sample must score lower than any other scale tested."""
    _, shipped, repaired = curves
    for values in (shipped[0], repaired[0]):
        assert values[4] == min(values)


def test_the_curve_is_deterministic_at_a_fixed_seed():
    """The projections are redrawn at every `sigreg` call, so the figure pins a generator;
    without that the two bandwidths would be compared on different directions."""
    scales = np.asarray([0.25])
    a = curve(scales, 1.0, DIM, BATCH, SEED)
    b = curve(scales, 1.0, DIM, BATCH, SEED)
    assert a[0][0] == b[0][0] and a[1][0] == b[1][0]
    c = curve(scales, 1.0, DIM, BATCH, SEED + 7)
    assert c[0][0] != a[0][0]                          # non-vacuous: the seed does matter


def test_the_constants_come_from_the_module_under_test():
    assert N_NODES > 1 and N_PROJECTIONS > 0

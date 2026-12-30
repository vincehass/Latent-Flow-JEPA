"""What `effective_rank` can and cannot see, pinned because an audit asserted the opposite.

Two claims reached this project on 30 Dec 2026: that the missing centring inflates our
ranks, and that noise scoring 125.9 is a fact about a standard deviation of 1e-4. Both are
wrong in a way these tests make permanent, and the second conclusion -- that a high rank is
not evidence of a useful representation -- is right for the reason asserted here instead.

See F-26 and F-27.
"""
from __future__ import annotations

import numpy as np

from latentflow.eval.metrics import effective_rank

DIM = 128


def test_effective_rank_is_scale_invariant_to_floating_point_precision() -> None:
    """The latent's SPREAD cannot enter its rank: the singular values are normalised.

    So "noise at a standard deviation of 1e-4 scores 125.9" is true at every standard
    deviation, and a scale quoted beside such a figure implies a dependence that is not there.

    Invariant by construction, not bit-exact in practice: the SVD of a scaled matrix differs
    in the last two of fourteen digits. The first version of this test asserted equality and
    failed at a factor of 1e-3 by 1.1e-13, which is why the tolerance is stated rather than
    assumed.
    """
    sample = np.random.default_rng(0).normal(0.0, 1.0, size=(4096, DIM))
    base = effective_rank(sample)
    for factor in (1e-9, 1e-3, 1.0, 1e3, 1e9):
        assert abs(effective_rank(sample * factor) - base) < 1e-9 * base


def test_the_missing_centring_biases_rank_DOWNWARD() -> None:
    """A non-zero mean is one dominant singular value, so it LOWERS the uncentred result.

    The absent centring therefore cannot inflate a collapsed latent into a healthy-looking
    one. It is the opposite error: an offset makes a healthy latent read as collapsed.

    One exception, found by this test failing: at an offset of exactly zero the uncentred
    value sits 6e-5 ABOVE the centred one, because subtracting an estimated mean from
    already-centred data costs a degree of freedom. The effect is four orders of magnitude
    smaller than the smallest offset that matters, and it is stated here rather than hidden
    by a tolerance that would also hide a real inversion.
    """
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 1.0, size=(4096, DIM))
    previous = None
    for offset in (0.0, 0.1, 1.0, 10.0):
        shifted = noise + offset
        uncentred = effective_rank(shifted)
        centred = effective_rank(shifted - shifted.mean(axis=0, keepdims=True))
        # Centring removes the offset's effect entirely.
        assert abs(centred - effective_rank(noise)) < 0.5
        # Uncentred falls as the offset grows, and never rises meaningfully above centred.
        if offset > 0.0:
            assert uncentred < centred
        if previous is not None:
            assert uncentred < previous
        previous = uncentred
    assert previous < 30.0, "an offset of 10 should read as near-collapse uncentred"


def test_isotropic_noise_attains_nearly_the_maximum_rank() -> None:
    """The reason a high rank is not evidence of a useful representation.

    This is what F-26 rests on: the statistic detects confinement to a subspace and nothing
    else, so a 12.8 floor at d=128 rejects only near-total collapse.
    """
    rng = np.random.default_rng(2)
    for rows, lower in ((512, 120.0), (4096, 126.0)):
        rank = effective_rank(rng.normal(0.0, 1.0, size=(rows, DIM)))
        assert lower < rank <= DIM, (rows, rank)


def test_a_rank_one_batch_scores_one() -> None:
    """The other end, so the three tests above are not all measuring the same regime."""
    direction = np.random.default_rng(3).normal(size=(1, DIM))
    weights = np.random.default_rng(4).normal(size=(4096, 1))
    assert abs(effective_rank(weights @ direction) - 1.0) < 1e-6

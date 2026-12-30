"""The Push-T-2 floor asks for more effective directions than the observation has.

`0.1 * d` was set as a fraction of the LATENT width (128) with no reference to the
dimension of the data being encoded. The two-pusher observation is `(7 + 2N,)` --
eleven numbers at N=2 (`latentflow/envs/pusht.py:146`) -- and its distribution
concentrates to about seven effective directions.

**A LINEAR encoder therefore cannot clear the floor at all. A nonlinear one clears it
trivially**, and the first version of this file said the stronger, false thing about any
encoder. Effective rank measures LINEAR spread, so a nonlinear map can carry eleven
numbers onto a curved surface spanning many more latent directions while keeping every
bit of the information -- which the random-lift test below demonstrates with no training
at all. The floor is thus badly set in both directions: it rejects our most informative
arm and a random projection passes it while reconstructing the observation exactly.
See F-29.

This is measured from the environment rather than from `data/pusht2`, which is
git-ignored. The proxy uses the environment's own episode sampler with uniform random
plans; the recorded corpus is generated from a narrower plan distribution, so the true
figure is expected at or below this one -- the bias runs toward the floor being even
further out of reach, not closer.
"""
from __future__ import annotations

import numpy as np

from latentflow.envs.pusht import PushT2, PushTConfig
from latentflow.eval.metrics import effective_rank

LATENT_FLOOR = 12.8          # 0.1 * 128, D-53(b) as D-92 settled it
OBSERVATION_DIM = 11         # 7 + 2N at N = 2


def _observations(n_episodes: int = 600, horizon: int = 5) -> np.ndarray:
    cfg = PushTConfig()
    env = PushT2(cfg)
    rows = []
    for i in range(n_episodes):
        rng = np.random.default_rng(10_000 + i)
        state, _ = env.sample_episode(rng)
        plan = rng.uniform(-1.0, 1.0, size=(horizon, cfg.n_pushers, 2))
        _, trajectory = env.rollout_states(state, plan)
        rows.append(state.observe())
        rows.extend(s.observe() for s in trajectory)
    return np.asarray(rows, dtype=float)


def test_the_observation_has_eleven_dimensions() -> None:
    assert PushTConfig().n_pushers == 2
    assert _observations(n_episodes=5).shape[1] == OBSERVATION_DIM


def test_the_floor_exceeds_the_observation_dimension_outright() -> None:
    """Before any distributional argument: 12.8 > 11.

    This bounds a LINEAR read of the observation, which is the only thing it bounds: a
    nonlinear encoder is not limited by the input's column count, as the test below shows.
    """
    assert LATENT_FLOOR > OBSERVATION_DIM


def test_a_random_untrained_nonlinear_lift_clears_the_floor_while_losing_nothing() -> None:
    """The floor is not impossible -- it is free, which is the sharper fault.

    The claim asserted here is deliberately an EXISTENCE claim over a bandwidth sweep, not a
    rank at one bandwidth. Two correct implementations of this lift disagree on the rank by
    twenty at the low end while agreeing on the recovered R-squared to the third decimal, so
    the rank at a given bandwidth is a property of the construction -- feature count, and
    whether both cos and sin are taken -- and not of the task. An earlier version of this test
    asserted rank > 2 * floor at bandwidth 0.05, which holds for the construction below and
    fails for the other one. What survives either construction is that SOME untrained
    bandwidth clears the floor while reconstructing the observation almost exactly.
    """
    x = _observations()
    scaled = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)
    rng = np.random.default_rng(7)
    total = ((x - x.mean(axis=0)) ** 2).sum()

    cleared = []
    for bandwidth in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        projection = rng.normal(scale=bandwidth, size=(OBSERVATION_DIM, 64))
        phase = rng.uniform(0.0, 2.0 * np.pi, size=64)
        angles = scaled @ projection + phase
        latent = np.hstack([np.cos(angles), np.sin(angles)])

        rank = effective_rank(latent - latent.mean(axis=0))
        design = np.hstack([latent, np.ones((len(latent), 1))])
        weights, *_ = np.linalg.lstsq(design, x, rcond=None)
        r2 = 1.0 - ((x - design @ weights) ** 2).sum() / total
        if rank > LATENT_FLOOR and r2 > 0.99:
            cleared.append((bandwidth, rank, r2))

    assert cleared, "no untrained bandwidth cleared the floor at R-squared above 0.99"
    # And the trade-off exists, so this is not a statement about one lucky point: pushing the
    # bandwidth up buys rank and spends information.
    projection = rng.normal(scale=3.0, size=(OBSERVATION_DIM, 64))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=64)
    angles = scaled @ projection + phase
    wide = np.hstack([np.cos(angles), np.sin(angles)])
    design = np.hstack([wide, np.ones((len(wide), 1))])
    weights, *_ = np.linalg.lstsq(design, x, rcond=None)
    assert effective_rank(wide - wide.mean(axis=0)) > LATENT_FLOOR
    assert 1.0 - ((x - design @ weights) ** 2).sum() / total < 0.5


def test_the_observations_effective_rank_is_about_seven() -> None:
    x = _observations()
    centred = x - x.mean(axis=0, keepdims=True)
    rank = effective_rank(centred)
    assert 6.0 < rank < 8.0, rank
    # Centring is immaterial here, so this is not an artefact of F-27's missing centring.
    assert abs(effective_rank(x) - rank) < 0.01
    # And the gap is the finding, not the value.
    assert rank < LATENT_FLOOR / 1.5


def test_the_trajectory_distribution_is_the_right_population() -> None:
    """Initial states alone would understate it: three columns are then identically zero.

    The block's three velocity components are zero at rest, so an initial-state-only
    measurement reads 6.48 over 8 non-zero directions. Along a trajectory nothing is
    degenerate and the figure rises to about 7 -- which is the number the floor should
    be compared against, and quoting the lower one would overstate the finding.
    """
    start = np.asarray([PushT2(PushTConfig()).sample_episode(np.random.default_rng(i))[0].observe()
                        for i in range(2000)], dtype=float)
    assert int((start.std(axis=0) < 1e-12).sum()) == 3
    trajectory = _observations()
    assert int((trajectory.std(axis=0) < 1e-12).sum()) == 0
    assert effective_rank(trajectory) > effective_rank(start)

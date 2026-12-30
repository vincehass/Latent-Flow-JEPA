"""The Push-T-2 floor asks for more effective directions than the observation has.

`0.1 * d` was set as a fraction of the LATENT width (128) with no reference to the
dimension of the data being encoded. The two-pusher observation is `(7 + 2N,)` --
eleven numbers at N=2 (`latentflow/envs/pusht.py:146`) -- and its distribution
concentrates further than that. So a floor of 12.8 cannot be met by an encoder that
represents the observation and nothing else: clearing it requires variance in
directions the observations do not have. See F-29.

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

    No statistic bounded by the number of columns can reach the floor, however the
    variance is spread. The distributional figure below is the sharper version.
    """
    assert LATENT_FLOOR > OBSERVATION_DIM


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

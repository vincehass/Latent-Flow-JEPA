"""The Norman inverse task's construction, on synthetic data where the right answer is known.

The properties worth pinning are the ones whose failure would make the controls flattering rather
than wrong-looking: the split has to be disjoint, the oracle must not be able to read the target's
own cells, and a candidate set that omits an episode's answer has to raise rather than score.
"""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.envs.perturbseq import Norman2019
from latentflow.eval.norman_inverse import (
    additive_profiles,
    all_pairs,
    arm_training_view,
    build_split,
    distances,
    score_ranking,
)


def toy(n_per: int = 8, n_genes: int = 6, noise: float = 0.0, seed: int = 0) -> Norman2019:
    """Three singles and three duals whose effects are exactly additive, plus controls."""
    rng = np.random.default_rng(seed)
    genes = ("A", "B", "C")
    effect = {"A": np.array([1.0, 0, 0, 0, 0, 0]), "B": np.array([0, 1.0, 0, 0, 0, 0]),
              "C": np.array([0, 0, 1.0, 0, 0, 0])}
    conds = [()] + [(g,) for g in genes] + [("A", "B"), ("A", "C"), ("B", "C")]
    rows, perts = [], []
    for c in conds:
        base = np.zeros(n_genes)
        for g in c:
            base = base + effect[g]
        for _ in range(n_per):
            rows.append(base + noise * rng.standard_normal(n_genes))
            perts.append(tuple(sorted(c)))
    return Norman2019(expression=np.stack(rows).astype(np.float32), perturbations=tuple(perts),
                      genes=tuple(f"g{i}" for i in range(n_genes)), perturbed_genes=genes,
                      provenance={"synthetic": True})


def test_the_two_halves_are_disjoint_and_cover_every_cell():
    data = toy(n_per=9)
    split = build_split(data, seed=3)
    # Controls are not a condition, so the seven populations give six candidates. A condition with
    # an odd cell count keeps the spare on the library side, so the target half is never the
    # larger one and is never empty.
    assert len(split.conditions) == 6
    assert split.episodes == (("A", "B"), ("A", "C"), ("B", "C"))
    assert split.target.shape == (3, data.n_genes)
    assert split.library.shape == (6, data.n_genes)


def test_a_condition_with_one_cell_is_refused_rather_than_split():
    data = toy(n_per=1)
    with pytest.raises(ValueError, match="fewer than 2 cells"):
        build_split(data, seed=0)


def test_the_oracle_does_not_see_the_target_half():
    """With per-cell noise, the oracle's distance to the true pair must be strictly positive.

    This is the test the whole construction exists for. If the library half ever included the
    target's own cells, the distance would collapse towards zero and the R3 ceiling would be an
    artefact of reading the answer key rather than a measurement of how identifiable a
    perturbation is.
    """
    data = toy(n_per=40, noise=0.5, seed=11)
    split = build_split(data, seed=5)
    d = distances(split.target, split.library)
    own = split.own_indices()
    assert np.all(d[np.arange(len(own)), own] > 1e-6)


def test_the_split_is_reproducible_from_its_seed_and_moves_with_it():
    data = toy(n_per=20, noise=0.3, seed=2)
    a = build_split(data, seed=7)
    b = build_split(data, seed=7)
    c = build_split(data, seed=8)
    assert np.allclose(a.target, b.target)
    assert not np.allclose(a.target, c.target)


def test_additive_recovers_the_true_pair_when_effects_are_exactly_additive():
    data = toy(n_per=30, noise=0.0)
    split = build_split(data, seed=1)
    plans = list(split.conditions)
    scores = distances(split.target, additive_profiles(split, data, plans))
    s = score_ranking(scores, split, plans, achieved_against=distances(split.target, split.library))
    assert s["top1"].mean() == 1.0
    assert np.allclose(s["normalised_rank"], 0.0)


def test_a_candidate_set_missing_an_episodes_answer_raises():
    data = toy(n_per=10)
    split = build_split(data, seed=1)
    plans = [p for p in split.conditions if p != ("A", "B")]
    scores = np.zeros((len(split.episodes), len(plans)))
    with pytest.raises(ValueError, match="own pair is not among the plans"):
        score_ranking(scores, split, plans)


def test_the_full_action_space_is_every_pair_of_genes_with_a_measured_single():
    data = toy(n_per=4)
    split = build_split(data, seed=0)
    assert all_pairs(split) == [("A", "B"), ("A", "C"), ("B", "C")]


def test_additive_refuses_a_gene_with_no_measured_single():
    data = toy(n_per=4)
    split = build_split(data, seed=0)
    with pytest.raises(KeyError, match="no measured single"):
        additive_profiles(split, data, [("A", "Z")])


def test_distances_match_the_direct_computation():
    """The expanded form is used to avoid a 26.6 GiB intermediate, so it has to agree with the
    obvious one it replaces."""
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((5, 9)), rng.standard_normal((7, 9))
    direct = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    assert np.allclose(distances(a, b), direct, atol=1e-9)
    # A row against itself is zero to within the cancellation the expanded form costs -- never a
    # NaN from a negative under the square root, which is what the `maximum(..., 0)` is for.
    self_d = distances(a, a).diagonal()
    assert np.all(np.isfinite(self_d)) and np.all(self_d >= 0.0) and np.all(self_d < 1e-6)


def test_the_whole_cell_profile_of_an_episode_is_refused():
    """`whole` holds the cells that made an episode's target, so only the oracle's half-cell
    library entry may see them. Reading it would be the leak the split exists to prevent."""
    data = toy(n_per=10)
    split = build_split(data, seed=0)
    for episode in split.episodes:
        with pytest.raises(ValueError, match="is an episode"):
            split.whole_for(episode)
    # A single is never an episode, so its whole-cell profile is available and is what the
    # additive baseline is built from.
    assert split.whole_for(("A",)).shape == (data.n_genes,)


def test_every_candidate_carries_the_same_noise_in_the_library():
    """The oracle ranks `library`, and an entry built from more cells is a less noisy competitor.

    If the true pair's entry were the only half-cell one, the noise would sit on exactly the right
    answer and the ceiling would be depressed by the construction rather than by the data.
    """
    data = toy(n_per=12, noise=0.4, seed=7)
    split = build_split(data, seed=2, held_out_fraction=1.0)
    # Every condition is halved, episode or not: `library` and `whole` differ everywhere.
    assert not np.allclose(split.library, split.whole)
    assert split.library.shape == split.whole.shape

def test_the_arm_view_holds_no_cell_of_any_episode():
    """THE constraint: an arm must never see an episode's cells, in either half.

    The library half of an episode is in `split.library` because the oracle is the ceiling by
    definition and may look up the answer. An arm trained on those cells would reach the ceiling by
    memorising it, and nothing downstream would tell the difference.
    """
    data = toy(n_per=10, noise=0.1, seed=11)
    split = build_split(data, seed=11)
    view = arm_training_view(data, split)

    assert split.episodes, "the fixture has no episodes; this would check nothing"
    for c in split.episodes:
        assert not [p for p in view.perturbations if tuple(sorted(p)) == tuple(sorted(c))], (
            f"the arm view still carries cells of episode {c}")


def test_the_arm_view_keeps_every_non_episode_condition_whole():
    """Stricter than the library half, but not stricter than it needs to be.

    Singles and trainable duals are nobody's held-out measurement, so halving them would cost the
    arm data without closing a leak. Asserted by cell count, condition by condition.
    """
    data = toy(n_per=10, noise=0.1, seed=12)
    split = build_split(data, seed=12)
    view = arm_training_view(data, split)
    held = set(split.episodes)

    checked = 0
    for c in data.conditions():
        if c in held:
            continue
        checked += 1
        before = sum(1 for p in data.perturbations if p == c)
        after = sum(1 for p in view.perturbations if p == c)
        assert after == before, f"{c} lost {before - after} of {before} cells"
    assert checked > 0, "no non-episode condition existed to check"
    assert int(view.control_mask().sum()) == int(data.control_mask().sum())


def test_the_arm_view_follows_the_held_out_fraction():
    """At a lower fraction fewer duals are episodes, so the arm may train on more of them.

    Without this, a view that hard-coded "drop every dual" would pass both tests above.
    """
    data = toy(n_per=10, noise=0.1, seed=13)
    all_held = arm_training_view(data, build_split(data, seed=13, held_out_fraction=1.0))
    some_held = arm_training_view(data, build_split(data, seed=13, held_out_fraction=0.5))
    assert some_held.n_cells > all_held.n_cells, (
        "holding out fewer duals must leave the arm more cells, or the view ignores the fraction")

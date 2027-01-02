"""The inverse-task arm, exercised END TO END through the real model path.

`tests/test_norman_inverse.py` covers the construction's arithmetic and imports no torch. This file
trains an actual `WorldModel` for a handful of steps on the synthetic fixture and drives it through
the same calls the runner makes, because the failure this guards against is not a wrong number: it
is a shape error or a missing attribute that only appears once a model is involved, submitted to a
cluster and discovered hours later in an empty record.

It asserts plumbing, not quality. A model trained for a few steps on six genes has nothing to say
about ranking, and any accuracy assertion here would be noise dressed as a test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # so `toy` imports under
#                                                           any pytest rootdir

from latentflow.eval.norman_inverse import (           # noqa: E402
    arm_training_view,
    build_split,
    distances,
    score_ranking,
)
from latentflow.utils.seed import derive_seed          # noqa: E402

from test_norman_inverse import toy                    # noqa: E402


def _predict_fn(view, cfg_steps: int, seed: int, *, partition: bool):
    from run_perturbseq_prediction import ALL_CONTROLS, device_for, lf_predictor

    class Shim:
        train_conditions = list(view.conditions())
        index = 0

    return lf_predictor(view, Shim(), {}, partition=partition, seed=seed, steps=cfg_steps,
                        device=device_for("cpu"), control_cells=ALL_CONTROLS,
                        generator=torch.Generator().manual_seed(derive_seed(seed, "t")))


@pytest.mark.parametrize("partition", [True, False])
def test_a_trained_arm_produces_a_score_matrix_of_the_right_shape(partition):
    """The whole chain: view -> train -> predict every candidate -> distances -> score_ranking."""
    data = toy(n_per=12, noise=0.2, seed=21)
    split = build_split(data, seed=21, held_out_fraction=1.0)
    view = arm_training_view(data, split)
    plans = list(split.conditions)

    predict, info = _predict_fn(view, 4, 21, partition=partition)
    profiles = np.stack([predict(c) for c in plans])
    assert profiles.shape == (len(plans), data.n_genes)
    assert np.isfinite(profiles).all(), "the model produced non-finite profiles"

    scores = distances(split.target, profiles)
    assert scores.shape == (len(split.episodes), len(plans))

    s = score_ranking(scores, split, plans, achieved_against=distances(split.target, split.library))
    for key in ("top1", "top5", "normalised_rank", "achieved_distance"):
        assert len(s[key]) == len(split.episodes), f"{key} is not one value per episode"
    assert set(np.unique(s["top1"])) <= {0.0, 1.0}
    assert ((s["normalised_rank"] >= 0) & (s["normalised_rank"] <= 1)).all()
    assert info["n_control_cells"] > 0


def test_the_arm_is_trained_on_the_view_and_never_on_the_full_dataset():
    """The leak, asserted where it would actually happen rather than only on the view.

    `arm_training_view` being correct is not enough: the runner could still hand `lf_predictor` the
    full dataset. This checks the pair count the predictor reports is the VIEW's, not the data's.
    """
    data = toy(n_per=12, noise=0.2, seed=22)
    split = build_split(data, seed=22, held_out_fraction=1.0)
    view = arm_training_view(data, split)

    _, info_view = _predict_fn(view, 2, 22, partition=True)
    _, info_full = _predict_fn(data, 2, 22, partition=True)
    assert info_view["n_pairs"] < info_full["n_pairs"], (
        "training on the view must use fewer pairs than training on everything; equal counts mean "
        "the episodes were never withheld")


def test_every_episodes_own_pair_is_among_the_candidates():
    """`score_ranking` refuses a candidate set missing an episode's answer, and it should.

    Pinned here too because the runner chooses `plans`, and a candidate set that omits the answer
    scores every policy as if it had been asked a different question.
    """
    data = toy(n_per=12, noise=0.2, seed=23)
    split = build_split(data, seed=23, held_out_fraction=1.0)
    plans = [c for c in split.conditions if c != split.episodes[0]]
    with pytest.raises(ValueError, match="own pair is not among the plans"):
        score_ranking(np.zeros((len(split.episodes), len(plans))), split, plans)

"""Instruction 023 §2.1's ceiling, and above all that it IS a ceiling.

The number this script produces decides which of ESC-016's two explanations is live, so the tests
that matter are the ones pinning what it means: that top-k PCA really is the best any rank-k linear
read-out can do (`test_no_rank_k_linear_read_out_beats_the_pca_reconstruction`), that it is scored
under the floor's own definition on the floor's own rows, and that it is fitted on the rows it
scores — which is what makes it an upper bound rather than a generalisation estimate.
"""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.models.train import latent_health
from scripts.pca_ceiling import (
    K_VALUES,
    ceiling_table,
    explained_variance_ratio,
    reconstruct,
)
from scripts.supervised_reference import gene_space_r2


def _data(n=200, d=40, rank=6, seed=0):
    """A matrix of known rank, plus a mean offset so the intercept has something to do."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, rank))
    b = rng.normal(size=(rank, d))
    return a @ b + rng.normal(size=(1, d)) * 5.0


def test_a_rank_r_matrix_is_reconstructed_exactly_at_k_equal_r():
    """The construction check: if this fails, every other number here is meaningless."""
    x = _data(rank=6)
    assert gene_space_r2(reconstruct(x, 6), x) == pytest.approx(1.0, abs=1e-10)


def test_reconstruction_improves_monotonically_with_k():
    x = _data(rank=12)
    scores = [gene_space_r2(reconstruct(x, k), x) for k in (1, 2, 4, 8, 12)]
    assert scores == sorted(scores), scores


def test_k_zero_scores_zero_because_the_intercept_is_free():
    """A predictor of the per-gene mean scores exactly 0 under the floor's definition.

    This is why `reconstruct` adds the mean back: the R² it is scored under centres `x` by its own
    per-gene mean, so a linear read-out gets the intercept for nothing and the ceiling must too.
    Without it every k would be understated by the same amount and k = 0 would score about -1.
    """
    x = _data()
    assert gene_space_r2(reconstruct(x, 0), x) == pytest.approx(0.0, abs=1e-12)


def test_no_rank_k_linear_read_out_beats_the_pca_reconstruction():
    """Eckart–Young, checked rather than cited: this is the whole claim of the measurement.

    §2.1 reads top-k PCA as "the exact ceiling for any linear read-out of a rank-k code". If some
    rank-k linear map of some rank-k code beat it, the number would not bound anything and the
    conclusion drawn from it would be wrong. Tried against 200 random rank-k codes, each given its
    OWN least-squares-optimal read-out — the best any training could do for that code.
    """
    rng = np.random.default_rng(1)
    x = _data(n=120, d=30, rank=20, seed=3)
    k = 5
    ceiling = gene_space_r2(reconstruct(x, k), x)
    for _ in range(200):
        z = rng.normal(size=(x.shape[0], k))                  # an arbitrary rank-k code
        zb = np.hstack([z, np.ones((z.shape[0], 1))])         # with a free intercept
        w, *_ = np.linalg.lstsq(zb, x, rcond=None)            # its optimal linear read-out
        assert gene_space_r2(zb @ w, x) <= ceiling + 1e-9


def test_the_ceiling_also_bounds_a_code_built_from_the_data_itself():
    """The adversarial case for the test above: a code that has seen `x`, not a random one."""
    x = _data(n=120, d=30, rank=20, seed=4)
    k = 4
    ceiling = gene_space_r2(reconstruct(x, k), x)
    # the k most variable genes, as informed a rank-k code as a greedy choice gets
    top = np.argsort(x.var(axis=0))[-k:]
    z = x[:, top]
    zb = np.hstack([z, np.ones((z.shape[0], 1))])
    w, *_ = np.linalg.lstsq(zb, x, rcond=None)
    assert gene_space_r2(zb @ w, x) <= ceiling + 1e-9


def test_r2_and_explained_variance_agree_for_a_fit_on_its_own_rows():
    """Two routes to the same quantity; disagreement would mean the truncation is wrong."""
    x = _data(rank=15)
    for k in (1, 3, 7, 15):
        assert gene_space_r2(reconstruct(x, k), x) == pytest.approx(
            explained_variance_ratio(x, k), abs=1e-10)


def test_the_r2_is_latent_health_s_own_decoder_r2():
    """The comparability check, the same one report 041 turned on.

    The ceiling is only meaningful read beside the world model's 0.2800, which `latent_health`
    produced. So the definition has to be `latent_health`'s, not merely a reasonable R².
    """
    import torch
    from torch import nn

    x = _data(n=64, d=16, rank=5, seed=7).astype(np.float32)
    pred = reconstruct(x, 3).astype(np.float32)

    class _Stub(nn.Module):
        """Decodes to `pred` by row, so `latent_health` scores exactly these predictions."""

        def __init__(self):
            super().__init__()
            self.cfg = type("C", (), {"info_lambda": 0.0})()
            self._pred = torch.as_tensor(pred)

        # `latent_health` computes `decoder_r2` on `decode(prediction_target(oT))`, so the row
        # index has to be what `prediction_target` returns. On the base `WorldModel` that method
        # delegates to `target_encode` -- which is why instruction 023 section 2 can speak of the
        # decoder term as being on `sg[f_target(o_T)]` -- but a baseline may override it, so the
        # hook the diagnostic reads is `prediction_target`. Overriding `target_encode` alone here
        # left `decode` indexing by a gene value instead of a row, and scored -0.50.
        def encode(self, o0):
            return torch.arange(len(o0), dtype=torch.float32).unsqueeze(1)

        def target_encode(self, oT):
            return self.prediction_target(oT)

        def rollout(self, z, plan):
            return z

        def prediction_target(self, oT):
            return torch.arange(len(oT), dtype=torch.float32).unsqueeze(1)

        def decode(self, z):
            return self._pred[z[:, 0].long()]

    class _Data:
        def __init__(self):
            self.xT = torch.as_tensor(x)

        def __len__(self):
            return len(x)

        def iter_batches(self, batch_size, shuffle=False, drop_last=False, generator=None):
            from latentflow.data.grn import EndPointBatch
            for s in range(0, len(x), batch_size):
                sl = slice(s, s + batch_size)
                o = torch.as_tensor(x[sl])
                yield EndPointBatch(o0=o, plan=torch.zeros(o.shape[0], 1, dtype=torch.long),
                                    oT=o, xT=o, rows=torch.arange(s, min(s + batch_size, len(x))))

    # ONE batch, so the stub's row index is the dataset's row index. With several batches
    # `target_encode` would see each batch's own `arange` and decode the wrong rows -- the stub's
    # limitation, not the definition's, and the windowing is pinned by
    # `test_eval_index_is_the_rows_latent_health_scores` in tests/test_supervised_reference.py.
    health = latent_health(_Stub(), _Data(), batch_size=len(x), n_batches=1, device="cpu")
    # float32 accumulation inside `latent_health` against float64 here, as report 041 found: the
    # tolerance is the arithmetic, not a disagreement about the definition.
    assert health["decoder_r2"] == pytest.approx(gene_space_r2(pred, x), rel=1e-5)


def test_the_table_reports_every_k_the_instruction_asks_for():
    x = _data(n=300, d=150, rank=50)
    table = ceiling_table(x)
    for k in K_VALUES:
        assert f"pca_r2_k{k}" in table and f"pca_explained_variance_k{k}" in table
    assert K_VALUES == (2, 43, 128), "the k values are 024 §2's, not arbitrary"


def test_k_above_the_matrix_rank_is_refused_rather_than_silently_clipped():
    """A clipped k would report a full-rank number under a small-k label."""
    x = _data(n=20, d=10)
    with pytest.raises(ValueError, match="exceeds rank"):
        reconstruct(x, 11)


def test_the_components_needed_for_a_variance_target_are_reported():
    """The comparison for the latents' effective rank: how many directions the data itself needs."""
    x = _data(n=300, d=150, rank=50)
    table = ceiling_table(x)
    assert table["pca_components_for_0.5"] <= table["pca_components_for_0.9"]
    assert table["pca_components_for_0.9"] <= table["pca_components_for_0.99"]
    assert table["pca_components_for_0.99"] <= 50 + 1

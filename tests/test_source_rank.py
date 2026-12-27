"""`source_effective_rank`: whether a rank drop belongs to the encoder or to the rollout.

Why this metric exists, and why the two that were already there could not answer it. On
2026-12-27 the 49 `method=world_model` records were read as a set for the first time: the
rolled-out latent's effective rank is below the EMA target's in **47 of 49** runs, median ratio
0.486, and the same decoder `D` scores a median R² of 0.1807 on a real embedding against 0.0118 on
the predicted one. That pattern is `latent_health`'s own stated diagnostic -- "the decoder is fine
and the predictor cannot reach the right latent" -- but `effective_rank` and
`target_effective_rank` differ in **two** respects at once, with and without the rollout AND the
online encoder versus the EMA target, so the gap between them cannot be charged to the predictor.

`source_effective_rank` is the rank of `f(o_0)`, the same tensor the rollout consumed, on the same
batch and through the same encoder. It differs from `effective_rank` in exactly one respect. These
tests pin that: a contracting predictor must show a high source rank and a low rolled-out one, and
an identity predictor must show them equal -- the positive control, without which "the ranks agree"
is a claim no case has ever made fail.
"""
import numpy as np
import pytest
import torch
from torch import nn

from latentflow.models.train import latent_health


def _batches(x: np.ndarray, x_end: np.ndarray | None = None):
    """`o_0` and `o_T` are deliberately DIFFERENT, and that is load-bearing.

    With `o0 = oT` and an identity encoder, `f(o_0)` and `f_target(o_T)` are the same tensor, so a
    `source_effective_rank` wrongly computed on the target agrees with the right answer on every
    input and no test can fail. Found by sabotage: substituting `effective_rank(y)` for
    `effective_rank(z0_all)` left the file at 4 passed. `x_end` is therefore given a lower rank
    than `x`, which makes the two ranks different numbers.
    """
    end = x if x_end is None else x_end

    class _Data:
        def __len__(self):
            return len(x)

        def iter_batches(self, batch_size, shuffle=False, drop_last=False, generator=None):
            from latentflow.data.grn import EndPointBatch
            for s in range(0, len(x), batch_size):
                sl = slice(s, s + batch_size)
                o = torch.as_tensor(x[sl])
                oT = torch.as_tensor(end[sl])
                yield EndPointBatch(o0=o, plan=torch.zeros(o.shape[0], 2, dtype=torch.long),
                                    oT=oT, xT=oT,
                                    rows=torch.arange(s, min(s + batch_size, len(x))))
    return _Data()


class _Model(nn.Module):
    """Encoder is the identity on the observation; the rollout is what varies between tests."""

    def __init__(self, contract: float):
        super().__init__()
        self.cfg = type("C", (), {"info_lambda": 0.0})()
        self.contract = contract
        # `latent_health` reads `next(model.parameters()).device` when no device is passed, so a
        # stub with no parameters raises StopIteration before any metric is computed.
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode(self, o0):
        return o0

    def target_encode(self, oT):
        return oT

    def prediction_target(self, oT):
        return oT

    def rollout(self, z, plan):
        # Each of the `plan.shape[1]` steps multiplies every coordinate but the first by
        # `contract`, which is what a contraction map does to the spread of a batch: the rank
        # falls while the encoder that produced `z` is untouched.
        out = z.clone()
        for _ in range(plan.shape[1]):
            out[:, 1:] = out[:, 1:] * self.contract
        return out

    def decode(self, z):
        return z


def _rank_r(rng, n: int, d: int, rank: int) -> np.ndarray:
    return (rng.standard_normal((n, rank)) @ rng.standard_normal((rank, d))).astype(np.float32)


def _health(contract: float, rank: int = 12, d: int = 16, n: int = 256, end_rank: int = 3):
    rng = np.random.default_rng(3)
    x = _rank_r(rng, n, d, rank)
    x_end = _rank_r(rng, n, d, end_rank)
    return latent_health(_Model(contract), _batches(x, x_end), batch_size=64, n_batches=10)


def test_a_contracting_rollout_shows_a_high_source_rank_and_a_low_rolled_out_one():
    """The attribution this metric exists for: the encoder is fine, the predictor is not."""
    h = _health(contract=0.05)
    # The end observation is rank 3 by construction, so a source rank read off the target would
    # land near 3 and fail this -- which is the sabotage that passed before `_batches` separated
    # `o_0` from `o_T`.
    assert h["target_effective_rank"] < 4.0, h["target_effective_rank"]
    assert h["source_effective_rank"] > 10.0, h["source_effective_rank"]
    assert h["effective_rank"] < 2.0, h["effective_rank"]
    assert h["effective_rank"] < h["source_effective_rank"] / 5


def test_an_identity_rollout_leaves_the_two_ranks_equal():
    """The positive control. Without it, "the ranks agree" is a claim nothing has made fail.

    `test_a_contracting_rollout_...` alone passes for a `source_effective_rank` hard-wired to any
    large constant; this is the case that such an implementation fails.
    """
    h = _health(contract=1.0)
    assert h["source_effective_rank"] == pytest.approx(h["effective_rank"], rel=1e-9)
    # ...and not equal to the target's, which is the other quantity it could have been.
    assert h["source_effective_rank"] > 3 * h["target_effective_rank"]


def test_the_source_rank_is_measured_on_the_tensor_the_rollout_consumed():
    """Not on a second `encode` call, and not on a different batch.

    A re-encode would agree here, because this encoder is deterministic and stateless. The reason
    to pin the tensor anyway is that an encoder with dropout or a running statistic would give two
    different answers to one question, and the one worth recording is the input the rollout had.
    """
    seen: list[int] = []

    class _Counting(_Model):
        def encode(self, o0):
            seen.append(1)
            return super().encode(o0)

    rng = np.random.default_rng(1)
    x = (rng.standard_normal((128, 8)) @ rng.standard_normal((8, 16))).astype(np.float32)
    latent_health(_Counting(0.5), _batches(x), batch_size=64, n_batches=10)
    assert len(seen) == 2, f"encode called {len(seen)} times for 2 batches"


def test_the_rolled_out_rank_is_still_the_one_the_floor_reads():
    """`source_effective_rank` is a diagnostic and must not quietly become the eligibility limb.

    D-53(b) and D-56 rule on `val_effective_rank` and `val_target_effective_rank`. Adding a third
    rank beside them is exactly the kind of change that invites a later reader to apply the floor
    to whichever one is at hand, so the key set the floor reads is asserted here, beside the new
    metric, rather than only in the floor's own file.
    """
    from latentflow.utils.tuning import LATENT_FLOOR_KEYS

    assert "val_source_effective_rank" not in LATENT_FLOOR_KEYS
    assert set(LATENT_FLOOR_KEYS) == {"val_effective_rank", "val_decoder_r2", "val_latent_dim",
                                      "val_target_effective_rank"}

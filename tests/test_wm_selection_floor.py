"""ORCHESTRATOR instruction 018 section 4: the amended selection metric and the validity floor.

VERIFY report 033 found that `val_end_point_relative` divided the error by the target's **second
moment** `sum ||y||^2`, which rewards a latent with a large constant offset: the offset inflates
the denominator without improving the prediction. On Main-1's 20-configuration sweep that let
configuration 3 win with `E||y||^2` near 86,485 against roughly 35 for the others, 9th of 20 on
absolute error and 2nd-worst on the decoder loss. The selection was withdrawn.

Two changes are tested here, and both are about a selection that *looked* right:

1. the metric divides by the target's variance about its own mean, so a constant offset cannot
   buy a better score and a constant encoder cannot win;
2. a configuration must clear a floor on effective rank and decoder R-squared **before** it is
   ranked at all, because a collapsed encoder also scores a low relative error.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from test_data_and_wm_training import _tiny_model, learnable

from latentflow.models import end_point_metrics, latent_health
from latentflow.utils.tuning import (
    DECODER_R2_FLOOR,
    LATENT_RANK_FRACTION,
    NoEligibleConfiguration,
    latent_floor_violations,
    partition_by_latent_floor,
    select_world_model,
)

# --------------------------------------------------------------------------------------------
# item 1 -- the metric
# --------------------------------------------------------------------------------------------


class _ConstantTarget(torch.nn.Module):
    """A target encoder that maps every observation to the same point: the collapsed case."""

    def __init__(self, dim: int, value: float = 3.0):
        super().__init__()
        self.dim, self.value = dim, value

    def forward(self, obs):
        return torch.full((obs.shape[0], self.dim), self.value, dtype=torch.float32)


def _constant_target_model(value: float = 3.0):
    model = _tiny_model()
    dim = model.cfg.dim_static + model.cfg.dim_int
    model.target_encoder = _ConstantTarget(dim, value)
    return model


def test_a_constant_encoder_scores_at_least_one():
    """Instruction 018 section 4 item 1, first test.

    With a constant target the variance is zero, so there is nothing to predict and no predictor
    can do better than the trivial one. The score must not come out small and win the sweep.
    """
    torch.manual_seed(0)
    val = learnable(64, 1, start=256)
    m = end_point_metrics(_constant_target_model(), val, 32, 10)
    assert m["target_var"] == pytest.approx(0.0, abs=1e-6)
    assert m["end_point_relative"] >= 1.0


def _perfectly_collapsed(value: float = 30.0):
    """A model that predicts its own constant target exactly: error 0 over variance 0."""
    model = _constant_target_model(value)
    dim = model.cfg.dim_static + model.cfg.dim_int
    model.rollout = lambda z, plan: torch.full((z.shape[0], dim), value)
    return model


def test_the_worst_possible_model_scored_best_under_the_withdrawn_metric():
    """Non-vacuity, and the reason a floor on the denominator is not enough.

    A model whose target encoder is constant and whose rollout predicts that constant has zero
    error and zero variance. Under the withdrawn metric -- error over the **second moment** -- it
    scores exactly 0.0, the best score obtainable, while predicting nothing whatsoever. The
    amended metric has to rank it last, which means `inf` rather than a ratio against a small
    floor: dividing 0 by a floor of 1e-12 would also give 0.0 and reward the same model.
    """
    torch.manual_seed(0)
    val = learnable(64, 1, start=256)
    m = end_point_metrics(_perfectly_collapsed(), val, 32, 10)
    assert m["end_point"] == pytest.approx(0.0, abs=1e-9)
    assert m["end_point"] / m["target_sq_norm"] == pytest.approx(0.0, abs=1e-12)  # withdrawn: best
    assert m["end_point_relative"] == math.inf                                    # amended: last


def test_a_degenerate_score_ranks_last_in_an_actual_selection():
    """`inf` is only the right answer if the selection then puts it last, so that is checked too."""
    collapsed = _record(3, math.inf)
    honest = _record(7, 0.9)
    assert select_world_model([collapsed, honest])["extra"]["tune"]["config_index"] == 7


def test_the_degeneracy_test_is_scale_free():
    """A target of 1e-8 +- 1e-20 is as constant as one of 30 +- 0, so the test is relative."""
    torch.manual_seed(0)
    val = learnable(64, 1, start=256)
    for value in (1e-8, 1.0, 30.0, 1e4):
        assert end_point_metrics(_perfectly_collapsed(value), val, 32, 10)[
            "end_point_relative"] == math.inf


def test_a_constant_offset_in_the_latent_leaves_the_score_unchanged():
    """Instruction 018 section 4 item 1, second test.

    Shifting the target encoder's output by a constant shifts the prediction target and the
    rollout alike, so neither the error nor the variance moves. Under the withdrawn metric the
    same shift changed the score by orders of magnitude, which is what it was being gamed with.
    """
    torch.manual_seed(0)
    val = learnable(64, 1, start=256)
    model = _tiny_model()
    base = end_point_metrics(model, val, 32, 10)

    class _Shifted(torch.nn.Module):
        def __init__(self, inner, shift):
            super().__init__()
            self.inner, self.shift = inner, shift

        def forward(self, obs):
            return self.inner(obs) + self.shift

    plain_target = model.target_encoder
    plain_rollout = model.rollout
    model.target_encoder = _Shifted(plain_target, 50.0)
    model.rollout = lambda z, plan: plain_rollout(z, plan) + 50.0
    shifted = end_point_metrics(model, val, 32, 10)

    assert shifted["end_point"] == pytest.approx(base["end_point"], rel=1e-5)
    assert shifted["target_var"] == pytest.approx(base["target_var"], rel=1e-4)
    assert shifted["end_point_relative"] == pytest.approx(base["end_point_relative"], rel=1e-4)
    # the withdrawn denominator moved by orders of magnitude on the very same model
    assert shifted["target_sq_norm"] > 50 * base["target_sq_norm"]


def test_the_variance_denominator_is_the_one_in_the_record():
    torch.manual_seed(0)
    val = learnable(64, 1, start=256)
    m = end_point_metrics(_tiny_model(), val, 32, 10)
    assert m["end_point_relative"] == pytest.approx(
        m["end_point"] / m["target_var"], rel=1e-9)
    assert m["target_var"] <= m["target_sq_norm"] + 1e-9      # variance never exceeds the moment


# --------------------------------------------------------------------------------------------
# item 2 -- the validity floor
# --------------------------------------------------------------------------------------------


def _record(index: int, relative: float, rank: float | None = 40.0,
            r2: float | None = 0.8, dim: int = 128, target_rank: float = 40.0) -> dict:
    metrics = {"val_end_point_relative": relative, "n_val_examples": 64}
    if rank is not None:
        metrics |= {"val_effective_rank": rank, "val_decoder_r2": r2, "val_latent_dim": dim,
                    "val_target_effective_rank": target_rank}
    return {"seed": 100 + index, "metrics": metrics,
            "extra": {"tune": {"config_index": index}}}


def test_a_healthy_record_clears_the_floor():
    assert latent_floor_violations(_record(0, 0.2)) == []


def test_a_collapsed_latent_is_not_eligible():
    why = latent_floor_violations(_record(0, 0.001, rank=5.0))
    assert len(why) == 1
    assert "effective rank" in why[0]


def test_the_rank_floor_is_a_tenth_of_the_latent_dimension():
    """**12.8** at d = 128 (D-92), and it scales with d rather than being hard-coded.

    This docstring read ">= 13" until 2026-12-29 while the body below asserted that **12.9 is
    eligible** at d = 128 -- which is only true under 12.8. So the test has been refuting its own
    docstring, green, on every CI run since instruction 021. D-92 rules the fraction operative; the
    body is unchanged because it was always right.
    """
    assert latent_floor_violations(_record(0, 0.2, rank=12.7, dim=128))
    assert latent_floor_violations(_record(0, 0.2, rank=12.9, dim=128)) == []
    assert latent_floor_violations(_record(0, 0.2, rank=12.9, dim=256))     # floor is 25.6 here
    assert LATENT_RANK_FRACTION == 0.1


def test_exactly_the_rank_floor_is_eligible():
    """D-53(b) reads ">= 0.1 d", so the floor is non-strict and 12.8 at d = 128 PASSES.

    Pinned because `rollout_bar_violations` four lines away is deliberately the other way (D-64's
    "<= 0.3 => not a pass"), and without a test at the exact value the two can be normalised for
    consistency with nothing going red. Measured: flipping all three floor comparisons to `<=`
    leaves this file, the rollout-bar file and the selection-rule file green at 66 passed.
    """
    assert latent_floor_violations(_record(0, 0.2, rank=12.8, dim=128)) == []
    assert latent_floor_violations(_record(0, 0.2, rank=25.6, dim=256)) == []


def test_exactly_the_decoder_floor_is_eligible():
    """D-53(b) reads ">= 0.5", so an R^2 of exactly 0.5 clears it."""
    assert latent_floor_violations(_record(0, 0.2, r2=DECODER_R2_FLOOR)) == []


def test_exactly_the_target_rank_floor_is_eligible():
    """D-56 reads ">= 0.1 d" too, and it is a separate comparison that can be flipped alone."""
    assert latent_floor_violations(_record(0, 0.2, target_rank=12.8, dim=128)) == []


def test_a_latent_that_decodes_to_nothing_is_not_eligible():
    why = latent_floor_violations(_record(0, 0.001, r2=0.49))
    assert len(why) == 1
    assert "R^2" in why[0]
    assert DECODER_R2_FLOOR == 0.5


def test_a_record_without_the_diagnostics_is_not_eligible():
    """"Not measured" must not read as "fine": that is how the withdrawn selection happened."""
    why = latent_floor_violations(_record(0, 0.001, rank=None))
    assert len(why) == 1
    assert "predates" in why[0]


@pytest.mark.parametrize("bad", [float("nan"), float("-inf")])
def test_a_non_finite_diagnostic_is_not_eligible(bad):
    assert latent_floor_violations(_record(0, 0.2, rank=bad))
    assert latent_floor_violations(_record(0, 0.2, r2=bad))
    assert latent_floor_violations(_record(0, 0.2, target_rank=bad))


# --------------------------------------------------------------------------------------------
# D-56 (instruction 021 section 2) -- the floor applies to the EMA target as well
# --------------------------------------------------------------------------------------------


def test_a_collapsed_target_is_not_eligible():
    """D-56's own test. A constant target has effective rank 1 and must be refused.

    This is the configuration the metric cannot see: `val_end_point_relative` divides by the
    target's variance, so when the target collapses the denominator collapses with the numerator
    and the ratio stops being evidence about the prediction. Every other quantity in the record
    can look healthy -- here rank(z_T) is 40 and the decoder R^2 is 0.8 -- and the score still
    means nothing.
    """
    why = latent_floor_violations(_record(0, 0.001, target_rank=1.0))
    assert len(why) == 1
    assert "target effective rank" in why[0]
    assert "divides by this target" in why[0]


def test_the_target_floor_is_the_same_floor_as_the_latent_one():
    """D-56 says the same floor, not a looser one: 0.1 x d, scaling with d."""
    assert latent_floor_violations(_record(0, 0.2, target_rank=12.7, dim=128))
    assert latent_floor_violations(_record(0, 0.2, target_rank=12.9, dim=128)) == []
    assert latent_floor_violations(_record(0, 0.2, target_rank=12.9, dim=256))


def test_a_record_written_before_D56_is_not_eligible_rather_than_assumed_fine():
    """The same rule the other three keys get: not measured is not a pass.

    Report 032's twenty records DO carry `val_target_effective_rank`, so this is not about them;
    it is about any record written by code that predates the key.
    """
    r = _record(0, 0.001)
    del r["metrics"]["val_target_effective_rank"]
    why = latent_floor_violations(r)
    assert len(why) == 1
    assert "val_target_effective_rank" in why[0]
    assert "predates the validity floor" in why[0]


def test_a_collapsed_target_and_a_collapsed_latent_are_reported_separately():
    """Two independent failures, two reasons: the rejection list has to say which floor bit."""
    why = latent_floor_violations(_record(0, 0.001, rank=2.0, r2=0.9, target_rank=1.1))
    assert len(why) == 2
    assert any(w.startswith("effective rank") for w in why)
    assert any(w.startswith("target effective rank") for w in why)


def test_the_target_floor_removes_a_winner_the_other_two_floors_would_have_passed():
    """The whole point of D-56, as a selection and not as a predicate.

    Config 0 wins on the metric by a factor of ten and clears both 018 floors; its target has
    collapsed, so its score is not interpretable and config 1 must be selected instead.
    """
    best = select_world_model([_record(0, 0.01, rank=40.0, r2=0.8, target_rank=1.0),
                               _record(1, 0.10, rank=40.0, r2=0.8, target_rank=40.0)])
    assert best["extra"]["tune"]["config_index"] == 1


def test_every_target_collapsed_refuses_rather_than_selecting():
    with pytest.raises(NoEligibleConfiguration):
        select_world_model([_record(i, 0.01 * (i + 1), target_rank=1.0) for i in range(3)])


def test_the_floor_is_applied_before_ranking_so_a_collapsed_winner_loses():
    """The withdrawn selection in one test: the best score belongs to the collapsed configuration.

    Config 3 scores ten times better than config 7 and is collapsed; the floor must hand back
    config 7 rather than the better number.
    """
    collapsed = _record(3, 0.001, rank=2.0)
    honest = _record(7, 0.01)
    best = select_world_model([collapsed, honest])
    assert best["extra"]["tune"]["config_index"] == 7


def test_nothing_eligible_refuses_to_select_rather_than_taking_the_least_collapsed():
    """Instruction 018 section 4 item 2: do not lower the floors -- escalate."""
    rows = [_record(i, 0.001 * (i + 1), rank=2.0 + i) for i in range(3)]
    with pytest.raises(NoEligibleConfiguration, match="do not lower the floors"):
        select_world_model(rows)


def test_the_rejected_configurations_come_back_with_their_reasons():
    rows = [_record(0, 0.2), _record(1, 0.001, rank=1.0), _record(2, 0.001, r2=0.1)]
    eligible, rejected = partition_by_latent_floor(rows)
    assert [r["extra"]["tune"]["config_index"] for r in eligible] == [0]
    assert {r["extra"]["tune"]["config_index"] for r, _ in rejected} == {1, 2}
    assert all(why for _, why in rejected)


def test_the_floor_does_not_change_the_ranking_among_eligible_configurations():
    """It is a filter, not a second metric: the survivors are still ranked on the metric alone."""
    rows = [_record(0, 0.5), _record(1, 0.2), _record(2, 0.3)]
    assert select_world_model(rows)["extra"]["tune"]["config_index"] == 1


# --------------------------------------------------------------------------------------------
# the diagnostics themselves
# --------------------------------------------------------------------------------------------


def test_latent_health_reports_the_three_quantities_the_floor_needs():
    torch.manual_seed(0)
    val = learnable(64, 1, start=256)
    model = _tiny_model()
    h = latent_health(model, val, 32, 10)
    assert h["latent_dim"] == model.cfg.dim_static + model.cfg.dim_int
    assert 1.0 <= h["effective_rank"] <= h["latent_dim"] + 1e-9
    assert math.isfinite(h["decoder_r2"])
    assert len(h["per_dim_std"]) == h["latent_dim"]
    assert h["per_dim_std_min"] <= h["per_dim_std_median"] <= h["per_dim_std_max"]
    assert h["n"] == len(val)


def test_effective_rank_falls_when_the_rollout_collapses():
    """Non-vacuity for the rank floor: a rank-one latent must score near 1, not near d."""
    torch.manual_seed(0)
    val = learnable(64, 1, start=256)
    model = _tiny_model()
    dim = model.cfg.dim_static + model.cfg.dim_int
    healthy = latent_health(model, val, 32, 10)["effective_rank"]
    model.rollout = lambda z, plan: torch.ones(z.shape[0], dim) * 2.0
    collapsed = latent_health(model, val, 32, 10)["effective_rank"]
    assert collapsed == pytest.approx(1.0, abs=1e-6)
    assert healthy > collapsed


def test_the_decoder_r2_is_negative_when_the_decoding_is_worse_than_the_mean():
    torch.manual_seed(0)
    val = learnable(64, 1, start=256)
    model = _tiny_model()
    model.decode = lambda z: torch.full((z.shape[0], model.cfg.x_dim), 1e3)
    h = latent_health(model, val, 32, 10)
    assert h["decoder_r2"] < 0.0
    assert h["decoder_r2_rollout"] < 0.0


def test_the_decoder_r2_scores_the_quantity_the_decoder_is_trained_on():
    """`world_model.loss` fits `D sg[f_target(o_T)]` to `x_T`, NOT `D z_hat_T`.

    Scoring the rollout and calling it "the decoder's R^2" conflates two different failures: a
    decoder that cannot read the latent, and a predictor that cannot reach the right latent. This
    pins `decoder_r2` to the trained read-out by making the two disagree -- the rollout is sent to
    a constant while the target read-out is left alone.
    """
    torch.manual_seed(0)
    val = learnable(64, 1, start=256)
    model = _tiny_model()
    both = latent_health(model, val, 32, 10)
    plain_rollout = model.rollout
    model.rollout = lambda z, plan: plain_rollout(z, plan) * 0.0 + 7.0
    broken = latent_health(model, val, 32, 10)
    # the decoder's own score is untouched by a broken predictor
    assert broken["decoder_r2"] == pytest.approx(both["decoder_r2"], rel=1e-9)
    # while the rollout read-out collapses, which is the number the planner's reward depends on
    assert broken["decoder_r2_rollout"] < both["decoder_r2_rollout"]


def test_the_floor_screens_on_the_trained_read_out_not_the_rollout():
    """A configuration is not ruled ineligible for a failure that belongs to the predictor.

    `val_end_point_relative` already ranks on how well the rollout reaches the target; the floor
    asks the separate question of whether the code is readable at all.
    """
    assert latent_floor_violations(_record(0, 0.2, r2=0.9)) == []
    assert "R^2" in latent_floor_violations(_record(0, 0.2, r2=0.1))[0]


def test_latent_health_refuses_an_empty_split():
    from latentflow.data import GRNEndPointDataset
    empty = GRNEndPointDataset(np.zeros((0, 6), dtype=np.float32),
                               np.zeros((0, 5, 1), dtype=np.int64),
                               np.zeros((0, 6), dtype=np.float32), np.arange(0))
    with pytest.raises(ValueError, match="no examples"):
        latent_health(_tiny_model(), empty, 32, 10)


def test_training_raises_the_decoder_r2_so_the_floor_is_reachable():
    """The positive case, without which the floor could be unreachable and nobody would know.

    Every other test here drives the R-squared **down**. If the measurement were wrong -- the
    wrong target, the wrong normalisation, a transposed array -- it would sit near zero for a good
    model too, every configuration would fail the floor, and that would look exactly like a real
    finding about the objective. So: a model that has actually been trained has to score better
    than an untrained one, and better than predicting the mean.
    """
    from latentflow.models import WMTrainConfig, train_world_model

    torch.manual_seed(0)
    train, val = learnable(256, 0), learnable(64, 1, start=256)
    model = _tiny_model()
    before = latent_health(model, val, 32, 10)["decoder_r2"]
    train_world_model(model, train, WMTrainConfig(steps=400, batch_size=32, lr=3e-3),
                      val_data=val, generator=torch.Generator().manual_seed(1))
    after = latent_health(model, val, 32, 10)["decoder_r2"]
    assert before < 0.0 < after                       # measured: -1.86 -> 0.45
    assert after > before + 1.0

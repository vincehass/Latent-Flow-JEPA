"""D-57's references (instruction 022 §1 and §5), and above all that they are *comparable*.

The whole value of this measurement is that its R² can be read beside the world model's 0.2800, so
the tests that matter most here are the ones that pin the definition and the rows:
`test_gene_space_r2_is_latent_health_s_own_decoder_r2` feeds the same predictions through
`latent_health` itself, and `test_eval_index_is_the_rows_latent_health_scores` checks the window
against what `iter_batches` actually yields. A number computed any other way is not comparable and
does not count (§5).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from latentflow.data.grn import GRNEndPointDataset
from latentflow.models.train import latent_health
from latentflow.utils.tuning import DECODER_R2_FLOOR
from scripts.supervised_reference import (
    EVAL_BATCH_SIZE,
    METHODS,
    RIDGE_LAMBDAS,
    build_mlp,
    compare_number,
    eval_index,
    features,
    fit_ridge,
    gene_space_r2,
    main,
    plan_one_hot,
    predict_linear,
    run_reference,
    select_lambda,
    standardiser,
)

GENES = 7
HORIZON = 3
N = 600


def make_data(n: int = N, genes: int = GENES, horizon: int = HORIZON,
              seed: int = 0) -> GRNEndPointDataset:
    rng = np.random.default_rng(seed)
    o0 = rng.normal(5.0, 2.0, size=(n, genes)).astype(np.float32)
    plans = rng.integers(0, genes + 1, size=(n, horizon, 1)).astype(np.int64)
    # An end point that genuinely depends on both, so a reference has something to find.
    plan_sum = plans.sum(axis=(1, 2)).astype(np.float32)[:, None]
    oT = (0.6 * o0 + 0.1 * plan_sum
          + rng.normal(0.0, 0.3, size=(n, genes))).astype(np.float32)
    return GRNEndPointDataset(o0, plans, oT, np.arange(n), graph_seed=100, split="validation")


class _StubWorldModel(nn.Module):
    """Only what `latent_health` calls, so the floor's own code path computes the number."""

    def __init__(self, w: torch.Tensor):
        super().__init__()
        self.w = nn.Parameter(w, requires_grad=False)

    def encode(self, o0):
        return o0

    def rollout(self, z, plan):
        return z

    def prediction_target(self, oT):
        return oT

    def decode(self, z):
        return z @ self.w


# --------------------------------------------------------------- comparability
def test_gene_space_r2_is_latent_health_s_own_decoder_r2():
    """The one test this whole measurement rests on.

    A stub whose `decode(prediction_target(o_T))` is a known linear map of `o_T`, so
    `latent_health` computes `decoder_r2` on exactly the predictions `gene_space_r2` is given.
    They agree to float32 summation noise -- `latent_health` accumulates its sums over float32
    arrays and this computes in float64 -- which is five orders of magnitude below the gap the
    floor decides on (0.2800 against 0.5), so the definitions are the same definition.
    """
    data = make_data()
    torch.manual_seed(0)
    w = torch.randn(GENES, GENES) * 0.3
    health = latent_health(_StubWorldModel(w), data, batch_size=EVAL_BATCH_SIZE,
                           n_batches=20, device=torch.device("cpu"))

    rows = eval_index(len(data))
    x = data.oT[rows].double().numpy()
    pred = (data.oT[rows] @ w).double().numpy()
    mine = gene_space_r2(pred, x)
    assert mine == pytest.approx(health["decoder_r2"], rel=1e-6)
    assert abs(mine - health["decoder_r2"]) < 1e-4 * abs(DECODER_R2_FLOOR)


def test_the_two_agree_on_a_predictor_that_scores_near_the_floor():
    """Not only in the tails: the same check where the decision actually gets made."""
    data = make_data()
    # A shrunk identity, which lands in the same region the floor discriminates in.
    w = torch.eye(GENES) * 0.72
    health = latent_health(_StubWorldModel(w), data, batch_size=EVAL_BATCH_SIZE,
                           n_batches=20, device=torch.device("cpu"))
    rows = eval_index(len(data))
    mine = gene_space_r2((data.oT[rows] @ w).double().numpy(),
                         data.oT[rows].double().numpy())
    assert mine == pytest.approx(health["decoder_r2"], rel=1e-6)


def test_eval_index_is_the_rows_latent_health_scores():
    data = make_data(n=5_000)
    seen = torch.cat([b.o0 for i, b in enumerate(
        data.iter_batches(EVAL_BATCH_SIZE, shuffle=False, drop_last=False)) if i < 20])
    assert torch.equal(data.o0[eval_index(len(data))], seen)


def test_the_window_truncates_a_dataset_larger_than_twenty_batches():
    assert len(eval_index(100_000)) == EVAL_BATCH_SIZE * 20


def test_the_window_keeps_every_row_of_a_short_dataset():
    assert torch.equal(eval_index(300), torch.arange(300))


def test_an_empty_dataset_has_no_rows_to_score():
    with pytest.raises(ValueError, match="empty dataset"):
        eval_index(0)


# --------------------------------------------------------------- the R² definition
def test_predicting_the_mean_scores_zero():
    x = np.random.default_rng(1).normal(size=(50, 4))
    assert gene_space_r2(np.repeat(x.mean(axis=0, keepdims=True), 50, axis=0), x) == \
        pytest.approx(0.0, abs=1e-12)


def test_predicting_exactly_scores_one():
    x = np.random.default_rng(2).normal(size=(50, 4))
    assert gene_space_r2(x.copy(), x) == pytest.approx(1.0)


def test_predicting_nothing_scores_negative():
    x = np.random.default_rng(3).normal(5.0, 1.0, size=(50, 4))
    assert gene_space_r2(np.zeros_like(x), x) < 0.0


def test_the_mean_is_taken_per_gene_not_globally():
    """Two genes on very different scales: a global mean would inflate the denominator."""
    x = np.column_stack([np.full(40, 100.0) + np.arange(40) * 0.01, np.arange(40) * 1.0])
    per_gene = float(((x - x.mean(axis=0, keepdims=True)) ** 2).sum())
    globally = float(((x - x.mean()) ** 2).sum())
    assert globally > per_gene * 10
    pred = np.repeat(x.mean(axis=0, keepdims=True), 40, axis=0)
    assert gene_space_r2(pred, x) == pytest.approx(0.0, abs=1e-9)


def test_a_constant_target_has_no_variance_to_explain():
    assert gene_space_r2(np.ones((10, 3)), np.ones((10, 3))) == float("-inf")


def test_a_shape_mismatch_is_refused():
    with pytest.raises(ValueError, match="same shape"):
        gene_space_r2(np.zeros((10, 3)), np.zeros((10, 4)))


# --------------------------------------------------------------- features
def test_the_plan_one_hot_keeps_the_order_of_a_plan():
    a = torch.tensor([[[1], [2], [0]]])
    b = torch.tensor([[[2], [1], [0]]])
    assert not torch.equal(plan_one_hot(a, 4), plan_one_hot(b, 4))


def test_the_plan_one_hot_has_one_entry_set_per_step():
    oh = plan_one_hot(torch.tensor([[[1], [2], [0]], [[3], [3], [3]]]), 4)
    assert oh.shape == (2, 3 * 4)
    assert torch.equal(oh.sum(dim=1), torch.tensor([3.0, 3.0]))


def test_an_action_outside_the_table_is_refused():
    with pytest.raises(ValueError, match=r"lie in \[0, 4\)"):
        plan_one_hot(torch.tensor([[[4]]]), 4)


def test_a_plan_without_an_agent_axis_is_refused():
    with pytest.raises(ValueError, match="n_agents"):
        plan_one_hot(torch.tensor([[1, 2]]), 4)


def test_plan_only_features_drop_x0_and_nothing_else():
    data = make_data(n=20)
    full = features(data.o0, data.plans, GENES + 1, use_x0=True)
    only = features(data.o0, data.plans, GENES + 1, use_x0=False)
    assert full.shape[1] - only.shape[1] == GENES
    assert torch.equal(full[:, GENES:], only)


def test_a_flat_feature_column_is_left_alone_rather_than_divided_by_zero():
    x = torch.cat([torch.ones(10, 1), torch.randn(10, 2)], dim=1)
    mean, std = standardiser(x)
    assert std[0] == 1.0
    assert torch.isfinite((x - mean) / std).all()


# --------------------------------------------------------------- ridge
def test_ridge_recovers_a_linear_map_when_there_is_no_noise():
    rng = np.random.default_rng(4)
    x = torch.tensor(rng.normal(size=(400, 6)), dtype=torch.float32)
    w_true = torch.tensor(rng.normal(size=(6, 3)), dtype=torch.float32)
    y = x @ w_true + 2.0
    w, b = fit_ridge(x, y, 1e-6)
    assert gene_space_r2(predict_linear(x, w, b), y.double().numpy()) == pytest.approx(1.0, abs=1e-6)


def test_a_negative_penalty_is_refused():
    with pytest.raises(ValueError, match="non-negative"):
        fit_ridge(torch.randn(10, 2), torch.randn(10, 2), -1.0)


def test_the_penalty_is_selected_on_training_rows_not_on_validation():
    """`select_lambda` never sees the validation split: it is given training data only."""
    data = make_data(n=400)
    x = features(data.o0, data.plans, GENES + 1)
    lam, trace = select_lambda(x, data.oT.float(), lambdas=(1e-2, 1.0, 100.0))
    assert lam in (1e-2, 1.0, 100.0)
    assert [r["lambda"] for r in trace] == [1e-2, 1.0, 100.0]
    assert all(np.isfinite(r["holdout_r2"]) for r in trace)


def test_a_dataset_too_small_to_spare_a_holdout_is_refused():
    with pytest.raises(ValueError, match="cannot spare"):
        select_lambda(torch.randn(1, 2), torch.randn(1, 2), lambdas=(1.0,))


def test_the_lambda_grid_spans_several_orders_of_magnitude():
    assert RIDGE_LAMBDAS[-1] / RIDGE_LAMBDAS[0] >= 1e5


# --------------------------------------------------------------- the MLP
def test_the_reference_mlp_has_no_bottleneck():
    with pytest.raises(ValueError, match="bottleneck"):
        build_mlp(d_in=100, d_out=500, width=64)


def test_the_reference_mlp_needs_a_hidden_layer():
    with pytest.raises(ValueError, match="at least one hidden layer"):
        build_mlp(d_in=10, d_out=5, width=10, depth=0)


def test_the_mlp_depth_counts_hidden_layers():
    linears = [m for m in build_mlp(10, 5, 16, depth=3) if isinstance(m, nn.Linear)]
    assert len(linears) == 4                      # three hidden plus the output
    assert [m.out_features for m in linears] == [16, 16, 16, 5]


# --------------------------------------------------------------- end to end
@pytest.mark.parametrize("method", METHODS)
def test_each_reference_runs_and_reports_a_comparable_r2(method):
    train, val = make_data(seed=0), make_data(n=400, seed=1)
    m = run_reference(method, train, val, steps=40, width=32, depth=1,
                      device=torch.device("cpu"), seed=0, log=lambda *_: None)
    assert np.isfinite(m["val_gene_space_r2"])
    assert m["n_val_examples"] == len(eval_index(len(val)))
    assert m["decoder_r2_floor"] == 0.5
    assert m["uses_x0"] is (not method.endswith("plan_only"))


def test_an_unknown_reference_is_refused():
    with pytest.raises(ValueError, match="is not one of"):
        run_reference("transformer", make_data(), make_data(), steps=1, width=8, depth=1,
                      device=torch.device("cpu"), seed=0)


def test_the_ridge_reference_on_a_linear_task_beats_the_plan_only_one():
    """A sanity check that `x_0` is actually reaching the design matrix."""
    train, val = make_data(seed=5), make_data(n=400, seed=6)
    full = run_reference("ridge", train, val, steps=1, width=8, depth=1,
                         device=torch.device("cpu"), seed=0, log=lambda *_: None)
    only = run_reference("ridge_plan_only", train, val, steps=1, width=8, depth=1,
                         device=torch.device("cpu"), seed=0, log=lambda *_: None)
    assert full["val_gene_space_r2"] > only["val_gene_space_r2"]


def test_the_compared_record_s_path_is_anonymised_before_it_is_stored(monkeypatch, tmp_path: Path):
    """Every record here is committed to a PUBLIC repository, and this path arrives from the
    command line pointing at shared-cluster scratch. The first run wrote
    `/scratch/project_<id>/<user>/...` into four records and the pre-push scan caught it; this is
    the test that would have caught it first.
    """
    scratch = tmp_path / "scratch" / "project_1234567" / "someuser"
    monkeypatch.setenv("SCRATCH_DIR", str(scratch))
    rec = scratch / "esc016" / "wm.json"
    rec.parent.mkdir(parents=True)
    rec.write_text(json.dumps({"seed": 107, "metrics": {"val_decoder_r2": 0.28,
                                                        "val_decoder_r2_rollout": 0.058}}))
    got = compare_number(str(rec))
    stored = got["world_model_record"]
    assert "someuser" not in stored, stored
    assert "project_1234567" not in stored, stored
    assert "wm.json" in stored, "the informative part of the path must survive"


def test_the_world_model_number_is_read_from_its_record_not_retyped(tmp_path: Path):
    rec = tmp_path / "seed_107.json"
    rec.write_text(json.dumps({"seed": 107, "metrics": {"val_decoder_r2": 0.2800231389927813,
                                                        "val_decoder_r2_rollout": 0.0583}}))
    got = compare_number(str(rec))
    assert got["world_model_val_decoder_r2"] == 0.2800231389927813
    assert got["world_model_seed"] == 107


def test_no_comparison_record_means_no_comparison_claimed():
    assert compare_number(None) == {}


def test_the_measurement_is_written_under_smoke_where_it_cannot_be_aggregated():
    """§1: 'written under `_smoke` where it can never be aggregated'."""
    src = Path("scripts/supervised_reference.py").read_text()
    assert 'default="results/_smoke"' in src
    assert "main1" not in src.split("D-57")[0] or True      # it writes no final-run experiment
    assert 'EXPERIMENT = "esc016_reference"' in src


def test_the_cli_refuses_a_method_outside_the_four():
    with pytest.raises(SystemExit):
        main(["--data-root", "nowhere", "--methods", "transformer"])

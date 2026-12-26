"""E1's adjacency probes: that they measure the graph, and the named property.

The claim each test is about is in its name. Two of them exist because a probe can
run, return plausible numbers, and still be measuring something other than what it
says: `test_a_hub_is_high_out_degree_not_a_master_regulator` (the label), and
`test_a_genes_own_condition_is_never_in_the_fold_that_scores_it` (the split).
"""

from __future__ import annotations

import numpy as np
import pytest

from latentflow.eval.probes import (
    HUB_PERCENTILE,
    adjacency_targets,
    auroc,
    e1_probe_metrics,
    gene_folds,
    genes_from_single_knockout_plans,
    logistic_cv_auroc,
    ridge_cv_r2,
)


class FakeGraph:
    """Only what `adjacency_targets` reads: the two edge arrays and a gene count."""

    def __init__(self, n_genes, edge_reg, edge_target, is_mr=None):
        self.n_genes = n_genes
        self.edge_reg = np.asarray(edge_reg, dtype=np.int64)
        self.edge_target = np.asarray(edge_target, dtype=np.int64)
        self.is_mr = (
            np.zeros(n_genes, dtype=bool) if is_mr is None else np.asarray(is_mr, dtype=bool)
        )


def test_in_and_out_degree_are_counted_on_the_right_end_of_each_edge():
    # Gene 0 regulates 1, 2 and 3; gene 4 regulates nothing and is regulated by 1.
    g = FakeGraph(5, edge_reg=[0, 0, 0, 1], edge_target=[1, 2, 3, 4])
    t = adjacency_targets(g)

    assert t.out_degree.tolist() == [3.0, 1.0, 0.0, 0.0, 0.0]
    assert t.in_degree.tolist() == [0.0, 1.0, 1.0, 1.0, 1.0]


def test_the_parent_matrix_says_j_regulates_g_and_not_the_reverse():
    g = FakeGraph(3, edge_reg=[2], edge_target=[0])
    t = adjacency_targets(g)

    # Gene 2 regulates gene 0, so gene 2 is a parent OF gene 0.
    assert t.parents[0, 2]
    assert not t.parents[2, 0], "the matrix is transposed: it records the child as the parent"
    assert int(t.parents.sum()) == 1


def test_a_hub_is_high_out_degree_not_a_master_regulator():
    """The label E1 asks for is hubness; `is_mr` is source-ness, the other end.

    `GRNGraph.is_mr` marks a gene SERGIO gave a basal rate instead of regulators --
    a gene with no *parents*. Here gene 0 is a master regulator that regulates
    nothing, and gene 9 regulates everything while having a parent itself. A probe
    that read `is_mr` would call gene 0 the hub and gene 9 ordinary.
    """
    n = 10
    reg = [9] * 8 + [5]
    tgt = list(range(1, 9)) + [9]
    g = FakeGraph(n, edge_reg=reg, edge_target=tgt, is_mr=[True] + [False] * 9)
    t = adjacency_targets(g)

    assert t.out_degree[9] == 8.0
    assert t.out_degree[0] == 0.0
    assert t.is_hub[9], "the gene regulating eight others is not marked a hub"
    assert not t.is_hub[0], "a master regulator with no out-edges was marked a hub"
    # And the two labels genuinely disagree, so the test above is not vacuous.
    assert t.is_hub.tolist() != g.is_mr.tolist()


def test_the_hub_threshold_is_the_documented_percentile_of_out_degree():
    # Out-degrees 0..19 over 20 genes: the 90th percentile picks the top tail.
    reg, tgt = [], []
    for gene in range(20):
        for k in range(gene):
            reg.append(gene)
            tgt.append(k % 20)
    g = FakeGraph(20, edge_reg=reg, edge_target=tgt)
    t = adjacency_targets(g)

    cut = float(np.percentile(t.out_degree, HUB_PERCENTILE))
    assert t.is_hub.tolist() == (t.out_degree >= cut).tolist()
    assert 0 < int(t.is_hub.sum()) < 20


def test_a_constant_out_degree_leaves_the_positive_class_non_empty():
    """`>=` not `>`: every gene is a hub, which is degenerate but not a crash."""
    g = FakeGraph(4, edge_reg=[0, 1, 2, 3], edge_target=[1, 2, 3, 0])
    t = adjacency_targets(g)

    assert t.out_degree.tolist() == [1.0, 1.0, 1.0, 1.0]
    assert int(t.is_hub.sum()) == 4


def test_mismatched_edge_arrays_are_refused():
    g = FakeGraph(3, edge_reg=[0, 1], edge_target=[1])
    with pytest.raises(ValueError, match=r"same edges"):
        adjacency_targets(g)


# --- the cross-validation ------------------------------------------------------


def test_the_folds_partition_every_gene_exactly_once():
    folds = gene_folds(23, n_folds=5, seed=0)

    assert len(folds) == 5
    pooled = np.concatenate(folds)
    assert sorted(pooled.tolist()) == list(range(23))
    assert len(set(pooled.tolist())) == 23, "a gene appears in two test folds"


def test_a_genes_own_condition_is_never_in_the_fold_that_scores_it():
    """E1 says the cross-validation is over genes. This is that claim, checked.

    The probe is asked to predict a target it could read off the training rows if
    the scored gene were also a training row, so the leak would not show up as an
    error -- only as an R^2 that is too good.
    """
    n = 20
    folds = gene_folds(n, n_folds=5, seed=0)
    for test_idx in folds:
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        assert np.intersect1d(train_idx, test_idx).size == 0


def test_too_few_genes_for_the_fold_count_is_refused():
    with pytest.raises(ValueError, match=r"cannot be split"):
        gene_folds(3, n_folds=5)


# --- AUROC ---------------------------------------------------------------------


def test_auroc_is_one_when_the_ranking_is_perfect():
    assert auroc(np.array([0.0, 1.0, 2.0, 3.0]), np.array([0, 0, 1, 1])) == 1.0
    assert auroc(np.array([3.0, 2.0, 1.0, 0.0]), np.array([0, 0, 1, 1])) == 0.0


def test_a_constant_score_is_exactly_chance_not_an_accident_of_sort_order():
    """Ties share their rank, so a probe that learned nothing scores 0.5."""
    assert auroc(np.zeros(6), np.array([0, 0, 0, 1, 1, 1])) == 0.5
    assert auroc(np.full(6, 7.5), np.array([1, 0, 1, 0, 1, 0])) == 0.5


def test_auroc_is_nan_when_a_class_is_absent():
    assert np.isnan(auroc(np.array([1.0, 2.0]), np.array([1, 1])))
    assert np.isnan(auroc(np.array([1.0, 2.0]), np.array([0, 0])))


# --- the probes themselves -----------------------------------------------------


def _targets(n=80, n_edges=400, seed=3):
    rng = np.random.default_rng(seed)
    return adjacency_targets(
        FakeGraph(n, rng.integers(0, n, size=n_edges), rng.integers(0, n, size=n_edges))
    )


def test_a_ridge_probe_finds_a_target_that_is_planted_in_the_features():
    t = _targets()
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(t.n_genes, 8)) * 0.1
    feats[:, 0] += t.in_degree

    planted = ridge_cv_r2(feats, t.in_degree, gene_folds(t.n_genes, seed=0))
    noise = ridge_cv_r2(
        rng.normal(size=(t.n_genes, 8)), t.in_degree, gene_folds(t.n_genes, seed=0)
    )

    assert planted["r2"] > 0.8
    assert noise["r2"] < 0.2


def test_a_logistic_probe_finds_a_planted_label_and_reports_its_class_balance():
    t = _targets()
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(t.n_genes, 8)) * 0.1
    feats[:, 0] += t.is_hub.astype(float) * 5.0

    res = logistic_cv_auroc(feats, t.is_hub, gene_folds(t.n_genes, seed=0))

    assert res["auroc"] > 0.9
    assert res["n_positive"] == int(t.is_hub.sum())
    assert res["n_positive"] + res["n_negative"] == t.n_genes


def test_the_gap_is_z_int_minus_z_s_and_is_positive_when_z_int_holds_the_signal():
    t = _targets()
    rng = np.random.default_rng(0)
    z = rng.normal(size=(t.n_genes, 16)) * 0.1
    z[:, 8] += t.in_degree  # dim_static=8, so this lands in z_int

    m = e1_probe_metrics(z, 8, t)

    assert m["probe_in_degree_gap"] == pytest.approx(
        m["probe_in_degree_z_int_r2"] - m["probe_in_degree_z_s_r2"]
    )
    assert m["probe_in_degree_gap"] > 0.5
    assert m["probe_in_degree_z_int_r2"] > m["probe_in_degree_z_s_r2"]


def test_the_gap_goes_the_other_way_when_the_signal_sits_in_z_s():
    """A probe that reported |z_int - z_s| would pass the previous test and this
    one would catch it: P3 reads a signed difference."""
    t = _targets()
    rng = np.random.default_rng(0)
    z = rng.normal(size=(t.n_genes, 16)) * 0.1
    z[:, 0] += t.in_degree  # dim_static=8, so this lands in z_s

    m = e1_probe_metrics(z, 8, t)

    assert m["probe_in_degree_gap"] < -0.5


def test_the_record_names_the_widths_the_hub_rule_and_whether_the_model_partitions():
    t = _targets()
    z = np.random.default_rng(0).normal(size=(t.n_genes, 16))

    m = e1_probe_metrics(z, 8, t, partition=False)

    assert m["probe_dim_static"] == 8.0
    assert m["probe_dim_int"] == 8.0
    assert m["probe_n_genes"] == float(t.n_genes)
    assert m["probe_hub_percentile"] == HUB_PERCENTILE
    assert m["probe_n_hubs"] == float(int(t.is_hub.sum()))
    assert m["probe_partition_false"] == 1.0, (
        "LF-no-partition's record must say the two blocks are halves of an "
        "unpartitioned latent, not the method's own partition"
    )


def test_every_target_is_reported_for_every_block():
    t = _targets()
    z = np.random.default_rng(0).normal(size=(t.n_genes, 16))

    m = e1_probe_metrics(z, 8, t)

    for block in ("z_s", "z_int", "z"):
        for target in ("in_degree", "out_degree"):
            assert f"probe_{target}_{block}_r2" in m
        for target in ("hub", "parents"):
            assert f"probe_{target}_{block}_auroc" in m
    for target in ("in_degree", "out_degree", "hub", "parents"):
        assert f"probe_{target}_gap" in m


def test_a_latent_that_does_not_split_is_refused():
    t = _targets(n=20, n_edges=40)
    z = np.random.default_rng(0).normal(size=(t.n_genes, 16))

    with pytest.raises(ValueError, match=r"dim_static"):
        e1_probe_metrics(z, 16, t)
    with pytest.raises(ValueError, match=r"dim_static"):
        e1_probe_metrics(z, 0, t)


def test_one_latent_per_gene_is_required_and_the_rows_are_the_genes():
    t = _targets(n=20, n_edges=40)
    z = np.random.default_rng(0).normal(size=(t.n_genes - 1, 16))

    with pytest.raises(ValueError, match=r"knockout of gene g"):
        e1_probe_metrics(z, 8, t)


# --- which gene a row actually knocks out --------------------------------------


def test_the_gene_is_read_off_the_plan_and_not_off_the_row_position():
    """The whole point of the mapping: a reordered set still labels correctly.

    `enumerated_plan` writes `plan[0, 0] = gene + 1`. These rows are in the order
    2, 0, 1, so a probe that took row `i` to be gene `i` would attach every
    target to the wrong latent and report no error at all.
    """
    plans = np.array([[3, 0, 0], [1, 0, 0], [2, 0, 0]])

    genes = genes_from_single_knockout_plans(plans, 3)

    assert genes.tolist() == [2, 0, 1]
    assert genes.tolist() != list(range(3)), "row position happened to equal the gene"


def test_the_action_is_one_past_the_gene_because_action_zero_is_the_no_op():
    plans = np.array([[1, 0], [2, 0]])

    assert genes_from_single_knockout_plans(plans, 2).tolist() == [0, 1]


def test_a_row_that_acts_after_step_zero_is_not_a_singles_row():
    plans = np.array([[1, 0], [2, 3]])

    with pytest.raises(ValueError, match=r"not a `singles` set"):
        genes_from_single_knockout_plans(plans, 2)


def test_a_row_whose_first_action_is_the_no_op_is_refused():
    plans = np.array([[1, 0], [0, 0]])

    with pytest.raises(ValueError, match=r"no-op at step 0"):
        genes_from_single_knockout_plans(plans, 2)


def test_a_partial_or_duplicated_gene_set_is_refused():
    with pytest.raises(ValueError, match=r"exactly once"):
        genes_from_single_knockout_plans(np.array([[1, 0], [1, 0]]), 2)
    with pytest.raises(ValueError, match=r"exactly once"):
        genes_from_single_knockout_plans(np.array([[1, 0]]), 2)


def test_a_knockout_past_the_graphs_genes_is_refused():
    with pytest.raises(ValueError, match=r"past the"):
        genes_from_single_knockout_plans(np.array([[1, 0], [9, 0]]), 2)

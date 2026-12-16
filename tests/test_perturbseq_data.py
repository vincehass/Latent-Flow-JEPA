"""The `(o_0, plan, o_T)` pairing for Main-5's Perturb-seq prediction split (item M4.2).

The pairing is the one thing a CRISPRa dataset does not hand over: there is no cell observed before
and after, so a pair is a control cell and a *different* perturbed cell, and the claim is about the
population shift rather than about a trajectory. These tests pin the three things that can go wrong
quietly -- an encoding that collapses two different perturbations onto one plan, a split that leaves
a condition out of validation, and a pairing that lets a cell be its own input.

The synthetic dataset is `tests/test_perturbseq.py`'s, reused rather than reinvented so the two
modules cannot disagree about what a `Norman2019` looks like.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from latentflow.data.perturbseq import (
    HORIZON,
    LATENT_DIM,
    NOOP,
    PerturbSeqEndPointDataset,
    action_sizes,
    build_split_datasets,
    decode_plan,
    encode_condition,
    make_pairs,
    split_pairs,
)
from latentflow.envs.perturbseq import MAX_PERTURBED_GENES, prediction_splits
from tests.test_perturbseq import PERTURBED, make_data

GENE_INDEX = {g: j for j, g in enumerate(PERTURBED)}


# --------------------------------------------------------------------------------------------
# the action encoding
# --------------------------------------------------------------------------------------------


def test_the_horizon_and_the_latent_dim_are_the_appendix_s():
    assert HORIZON == MAX_PERTURBED_GENES == 2
    assert LATENT_DIM == 128          # app:tasks: "128 for Perturb-seq"
    # One table per AGENT, not per step: a plan is (T, n_agents) and both steps of the one agent
    # index the same table. Two tables would be built and then indexed at i = 1, which raises.
    assert action_sizes(105) == (106,)


def test_a_set_has_exactly_one_encoding_whatever_order_it_is_written_in():
    """`{A,B}` and `{B,A}` are the same experiment; two encodings would be two actions."""
    assert encode_condition(("A", "B"), GENE_INDEX) == encode_condition(("B", "A"), GENE_INDEX)


def test_a_single_puts_the_gene_at_step_0_and_the_noop_at_step_1():
    """So that a single and a double agree on what step 0 did."""
    assert encode_condition(("B",), GENE_INDEX) == [1 + GENE_INDEX["B"], NOOP]


def test_the_control_is_all_noop():
    assert encode_condition((), GENE_INDEX) == [NOOP] * HORIZON


def test_every_condition_gets_its_own_plan():
    conds = [(), *[(g,) for g in PERTURBED],
             *[(a, b) for i, a in enumerate(PERTURBED) for b in PERTURBED[i + 1:]]]
    plans = {tuple(encode_condition(c, GENE_INDEX)) for c in conds}
    assert len(plans) == len(conds)


def test_an_unknown_gene_is_refused_rather_than_encoded_as_noop():
    """NOOP would teach the model that perturbing it leaves the cells unperturbed."""
    with pytest.raises(KeyError, match="not a safe stand-in"):
        encode_condition(("NOT_A_GENE",), GENE_INDEX)


def test_a_set_larger_than_the_horizon_is_refused():
    with pytest.raises(ValueError, match="at most 2"):
        encode_condition(("A", "B", "C"), GENE_INDEX)


@pytest.mark.parametrize("cond", [(), ("A",), ("C",), ("A", "D"), ("B", "C")])
def test_encode_and_decode_round_trip(cond):
    assert decode_plan(encode_condition(cond, GENE_INDEX), PERTURBED) == tuple(sorted(cond))


# --------------------------------------------------------------------------------------------
# the pairing
# --------------------------------------------------------------------------------------------


def test_every_perturbed_cell_appears_exactly_once_as_an_end():
    """The pair count is the dataset's own cell count, so the dataset's weighting is the one used."""
    data = make_data(n_per_condition=7)
    conds = [c for c in data.conditions()]
    pairs = make_pairs(data, conds, seed=0)
    perturbed_rows = np.flatnonzero(~data.control_mask())
    control_rows = np.flatnonzero(data.control_mask())
    ends = pairs.end_row[pairs.condition_index != len(pairs.conditions) - 1]
    assert sorted(set(pairs.end_row.tolist())) == sorted(
        set(perturbed_rows.tolist()) | set(control_rows.tolist()))
    assert len(ends) == len(set(ends.tolist()))


def test_a_start_is_always_a_control_cell():
    data = make_data()
    pairs = make_pairs(data, data.conditions(), seed=0)
    control = set(np.flatnonzero(data.control_mask()).tolist())
    assert set(pairs.start_row.tolist()) <= control


def test_no_pair_is_a_cell_with_itself():
    """Including the NOOP rows, which are the only place this could happen."""
    data = make_data()
    pairs = make_pairs(data, data.conditions(), seed=0)
    assert not np.any(pairs.start_row == pairs.end_row)


def test_the_control_population_is_included_as_noop_pairs_by_default():
    """Without them the model never sees the empty plan, which the planner may propose."""
    data = make_data()
    pairs = make_pairs(data, data.doubles(), seed=0)
    assert () in pairs.conditions
    noop = pairs.plans[pairs.condition_index == pairs.conditions.index(())]
    assert noop.size and np.all(noop == NOOP)


def test_the_control_rows_can_be_left_out():
    data = make_data()
    pairs = make_pairs(data, data.doubles(), seed=0, include_control=False)
    assert () not in pairs.conditions
    assert not np.any(np.all(pairs.plans == NOOP, axis=1))


def test_the_pairing_is_a_function_of_the_seed():
    data = make_data()
    a = make_pairs(data, data.conditions(), seed=3)
    b = make_pairs(data, data.conditions(), seed=3)
    c = make_pairs(data, data.conditions(), seed=4)
    assert np.array_equal(a.start_row, b.start_row)
    assert not np.array_equal(a.start_row, c.start_row)
    assert np.array_equal(a.end_row, c.end_row)       # the ends are the data, not a draw


def test_a_condition_the_dataset_does_not_hold_is_refused():
    data = make_data()
    with pytest.raises(KeyError, match="cannot contribute pairs"):
        make_pairs(data, [("A", "B"), ("D", "A")], seed=0)


def test_the_plan_of_a_pair_is_the_plan_of_its_condition():
    data = make_data()
    pairs = make_pairs(data, data.conditions(), seed=0)
    for i in range(0, len(pairs), 7):
        cond = pairs.conditions[int(pairs.condition_index[i])]
        assert list(pairs.plans[i]) == encode_condition(cond, GENE_INDEX)
        assert decode_plan(pairs.plans[i], PERTURBED) == cond


# --------------------------------------------------------------------------------------------
# the train / validation split over cells
# --------------------------------------------------------------------------------------------


def test_the_split_is_a_partition():
    data = make_data(n_per_condition=20)
    pairs = make_pairs(data, data.conditions(), seed=0)
    tr, va = split_pairs(pairs, seed=0)
    assert set(tr.tolist()).isdisjoint(va.tolist())
    assert sorted(tr.tolist() + va.tolist()) == list(range(len(pairs)))


def test_every_condition_reaches_validation():
    """A flat split can drop a small condition from validation entirely, and the selection metric
    is read there -- so the split is stratified by condition."""
    data = make_data(n_per_condition=4)
    pairs = make_pairs(data, data.conditions(), seed=0)
    _tr, va = split_pairs(pairs, seed=0, val_fraction=0.1)
    seen = set(pairs.condition_index[va].tolist())
    assert seen == set(range(len(pairs.conditions)))


def test_no_condition_is_moved_entirely_into_validation():
    """A condition with two pairs gives one to each side, never both to validation."""
    data = make_data(n_per_condition=2)
    pairs = make_pairs(data, data.conditions(), seed=0)
    tr, va = split_pairs(pairs, seed=0, val_fraction=0.9)
    assert set(pairs.condition_index[tr].tolist()) == set(range(len(pairs.conditions)))
    assert len(va) == len(pairs.conditions)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_an_impossible_validation_fraction_is_refused(bad):
    data = make_data()
    pairs = make_pairs(data, data.conditions(), seed=0)
    with pytest.raises(ValueError, match="val_fraction"):
        split_pairs(pairs, seed=0, val_fraction=bad)


# --------------------------------------------------------------------------------------------
# the dataset object
# --------------------------------------------------------------------------------------------


def test_a_batch_carries_the_cells_the_indices_name():
    data = make_data()
    pairs = make_pairs(data, data.conditions(), seed=0)
    ds = PerturbSeqEndPointDataset(data, pairs)
    idx = torch.arange(5)
    b = ds.batch(idx)
    assert b.o0.shape == (5, data.n_genes) and b.oT.shape == (5, data.n_genes)
    assert b.plan.shape == (5, HORIZON, 1)
    assert torch.allclose(b.o0[0], torch.as_tensor(data.expression[pairs.start_row[0]]))
    assert torch.allclose(b.oT[0], torch.as_tensor(data.expression[pairs.end_row[0]]))
    assert torch.equal(b.xT, b.oT)             # the measurement IS the end profile here


def test_two_datasets_over_one_matrix_do_not_copy_it():
    """2.2 GB. Train and validation must cost two index arrays, not two matrices."""
    data = make_data()
    pairs = make_pairs(data, data.conditions(), seed=0)
    tr_idx, va_idx = split_pairs(pairs, seed=0)
    a = PerturbSeqEndPointDataset(data, pairs, tr_idx)
    b = PerturbSeqEndPointDataset(data, pairs, va_idx)
    assert a.data is b.data is data
    assert len(a) == len(tr_idx) and len(b) == len(va_idx)


def test_an_out_of_range_index_is_refused():
    data = make_data()
    pairs = make_pairs(data, data.conditions(), seed=0)
    with pytest.raises(IndexError, match="out of range"):
        PerturbSeqEndPointDataset(data, pairs, np.array([len(pairs)]))


def test_the_batches_of_one_epoch_cover_the_split_once():
    data = make_data(n_per_condition=20)
    pairs = make_pairs(data, data.conditions(), seed=0)
    ds = PerturbSeqEndPointDataset(data, pairs)
    gen = torch.Generator().manual_seed(0)
    seen = torch.cat([b.plan.reshape(len(b.plan), -1) for b in
                      ds.iter_batches(8, generator=gen, drop_last=False)])
    assert len(seen) == len(ds)


def test_the_shuffle_is_driven_by_the_generator_and_not_global_state():
    """`app:common`: "a seed fixes network initialisation, data shuffling ..."."""
    data = make_data(n_per_condition=20)
    pairs = make_pairs(data, data.conditions(), seed=0)
    ds = PerturbSeqEndPointDataset(data, pairs)

    def first(seed):
        g = torch.Generator().manual_seed(seed)
        return next(ds.iter_batches(8, generator=g)).o0.clone()

    torch.manual_seed(999)
    a = first(1)
    torch.manual_seed(1234)
    assert torch.equal(a, first(1))
    assert not torch.equal(a, first(2))


def test_the_rho_negatives_are_drawn_over_the_whole_action_table():
    data = make_data(n_per_condition=20)
    pairs = make_pairs(data, data.conditions(), seed=0)
    ds = PerturbSeqEndPointDataset(data, pairs)
    g = torch.Generator().manual_seed(0)
    n_actions = ds.action_sizes[0]
    out = ds.rho_samples(torch.arange(16), n_actions, info_k=8, generator=g)
    assert out["rho_action"].shape == (16, 1)
    assert out["rho_negatives"].shape == (16, 7, 1)
    assert int(out["rho_negatives"].max()) < n_actions
    assert torch.equal(out["rho_action"], ds.batch(torch.arange(16)).plan[:, 0, :])


def test_build_split_datasets_reports_what_it_built():
    data = make_data(n_per_condition=10)
    split = prediction_splits(data, n_splits=1)[0]
    tr, va, pairs = build_split_datasets(data, split.train_conditions, seed=0)
    assert len(tr) + len(va) == len(pairs)
    assert tr.provenance["n_pairs"] == len(pairs)
    assert tr.provenance["n_train_pairs"] == len(tr)
    assert tr.provenance["n_val_pairs"] == len(va)
    assert tr.provenance["pair_seed"] == 0
    assert tr.split == "train" and va.split == "val"


def test_a_held_out_double_contributes_no_pair():
    """The whole point of the split: the model must not see the condition it is scored on."""
    data = make_data(n_per_condition=10)
    split = prediction_splits(data, n_splits=1)[0]
    tr, va, pairs = build_split_datasets(data, split.train_conditions, seed=0)
    held = {tuple(sorted(c)) for c in split.all_held_out()}
    assert held
    assert held.isdisjoint(pairs.conditions)
    for ds in (tr, va):
        for i in range(0, len(ds), max(1, len(ds) // 20)):
            assert ds.condition_of(i) not in held


def test_the_action_table_is_the_one_the_world_model_will_index():
    """The defect this pins: `action_sizes` once returned one entry per step, and
    `ActionEmbedding` indexes per agent -- so a 1-agent plan would index table 1 and raise."""
    from latentflow.models.world_model import ActionEmbedding
    data = make_data(n_per_condition=6)
    pairs = make_pairs(data, data.conditions(), seed=0)
    ds = PerturbSeqEndPointDataset(data, pairs)
    emb = ActionEmbedding(ds.action_sizes, embed_dim=8)
    plan = ds.batch(torch.arange(4)).plan           # (4, T, 1)
    assert len(ds.action_sizes) == ds.n_agents == 1
    assert emb(plan).shape == (4, ds.horizon, 8 * ds.n_agents)
    assert emb(plan[:, 0, :]).shape == (4, 8)


def test_every_action_index_fits_the_table():
    """An out-of-range index is a silent wrong embedding on some backends, not an error."""
    data = make_data(n_per_condition=6)
    pairs = make_pairs(data, data.conditions(), seed=0)
    ds = PerturbSeqEndPointDataset(data, pairs)
    plan = ds.batch(torch.arange(len(ds))).plan
    assert int(plan.min()) >= 0
    assert int(plan.max()) < ds.action_sizes[0]
    assert ds.action_sizes[0] == len(data.perturbed_genes) + 1

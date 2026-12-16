"""`(o_0, a_{0:T-1}, o_T)` pairs for Main-5's Perturb-seq prediction split (item M4.2).

The world model is the same one as everywhere else -- `app:tasks` gives Perturb-seq
`dim(z_s) = dim(z_i) = 128` and nothing else different -- so what this module supplies is the
*pairing*, which is the one thing a transcriptomics dataset does not hand over ready-made.

**What a pair is here.** `o_0` is an unperturbed (control) cell, `o_T` is a cell from the perturbed
population, and the plan is the perturbation. The two cells are **different cells**: CRISPRa is not
measured longitudinally, so there is no cell that was observed before and after. Pairing a perturbed
cell with a control cell drawn at random is therefore not an approximation of a trajectory -- it is
the statement that the model predicts the *population* shift, which is exactly what `app:metrics`
measures it on (MAE and PDS on pseudobulk, DE-gene F1 on a population). D-38 option (a) already
settled the other half of this: the model emits one profile, and
`metrics.predicted_population_from_mean` turns it into a population with the control residuals.

**Nothing is copied.** The processed matrix is 111,445 x 5,000 float32 = 2.2 GB. Building 100,000
pairs by materialising `o_0` and `o_T` would cost 4 GB more for data that is already in memory, so
a pair is stored as two **row indices** into `Norman2019.expression` and the gather happens per
batch. That is also why this dataset does not subclass `GRNEndPointDataset`, which holds its arrays.

**The action encoding is the planning task's, not a new one.** T = 2 steps, one gene a step, index 0
is NOOP and index `1 + j` is `perturbed_genes[j]`. A set is written in **sorted** order, which is
the order `Norman2019.conditions()` uses, so `{A,B}` has exactly one encoding; a single is
`[idx(A), 0]` -- the gene first and the NOOP second, so that a single and a double agree on what
step 0 did.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from latentflow.data.grn import EndPointBatch
from latentflow.envs.perturbseq import MAX_PERTURBED_GENES, Norman2019, load_norman2019
from latentflow.utils.seed import make_rng

HORIZON = MAX_PERTURBED_GENES          # "choose <=2 of the perturbed genes (T=2)"
NOOP = 0
LATENT_DIM = 128                       # app:tasks: "dim z_s = dim z_i = 64 (128 for Perturb-seq)"
VAL_CELL_FRACTION = 0.1                # cells held out per training condition, for selection


def action_sizes(n_perturbed_genes: int) -> tuple[int, ...]:
    """One discrete table per **agent**, NOOP included -- so one table, not one per step.

    `models.world_model.ActionEmbedding` indexes `actions[..., i]` over agents and a plan is
    `(T, n_agents)`: the two steps of a Perturb-seq plan are two *rows* of one agent's plan and
    share its table, exactly as GRN-500's T knockouts do. Returning `(n+1, n+1)` would build two
    tables and then index a 1-agent action with `i = 1`.
    """
    return (int(n_perturbed_genes) + 1,)


def encode_condition(condition, gene_index: dict) -> list[int]:
    """A perturbation set as a `(T,)` list of action indices, genes first and NOOP last.

    Refuses an unknown gene rather than encoding it as NOOP: a typo'd symbol would otherwise train
    the model that the control population is the outcome of perturbing that gene.
    """
    genes = sorted(condition)
    if len(genes) > HORIZON:
        raise ValueError(f"{tuple(condition)} names {len(genes)} genes; the action space holds at "
                         f"most {HORIZON} (app:tasks, T={HORIZON})")
    out = []
    for g in genes:
        if g not in gene_index:
            raise KeyError(f"{g!r} is not one of the perturbed genes. The encoding has no slot for "
                           f"it, and NOOP is not a safe stand-in: it would teach the model that "
                           f"perturbing {g!r} leaves the cells unperturbed.")
        out.append(1 + gene_index[g])
    return out + [NOOP] * (HORIZON - len(out))


def decode_plan(plan, genes) -> tuple[str, ...]:
    """The inverse: a `(T,)` plan back to a sorted gene tuple, NOOPs dropped."""
    names = [str(genes[int(a) - 1]) for a in np.asarray(plan).reshape(-1) if int(a) != NOOP]
    return tuple(sorted(names))


@dataclass(frozen=True)
class PerturbSeqPairs:
    """The pairs of one split, as indices into one `Norman2019.expression`.

    `condition_index` says which entry of `conditions` each pair came from, so a metric can be
    computed per condition without re-deriving the grouping.
    """

    start_row: np.ndarray                  # (n,) int64, rows of the control population
    end_row: np.ndarray                    # (n,) int64, rows of the perturbed population
    plans: np.ndarray                      # (n, T) int64
    condition_index: np.ndarray            # (n,) int64 into `conditions`
    conditions: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        n = len(self.start_row)
        if not (len(self.end_row) == len(self.plans) == len(self.condition_index) == n):
            raise ValueError("start_row, end_row, plans and condition_index must agree in length")

    def __len__(self) -> int:
        return len(self.start_row)


def make_pairs(data: Norman2019, conditions, seed: int, *,
               include_control: bool = True) -> PerturbSeqPairs:
    """One `(control cell, perturbed cell)` pair per perturbed cell, controls drawn with `seed`.

    Every perturbed cell appears exactly once, so the pair count is the condition's cell count and a
    condition with more cells carries more weight -- which is the dataset's own weighting, not a
    choice made here. The control is drawn **with replacement**: there are 11,855 controls and about
    100,000 perturbed cells, so sampling without replacement is not available and pretending
    otherwise would silently cap the dataset at 11,855 pairs.

    `include_control` adds the control population itself as NOOP pairs -- a control cell paired with
    a *different* control cell. Without them the model never sees the empty plan, which is one of
    the `n_candidate_plans` actions the planner may propose and the row the prediction task's
    baseline is defined against.
    """
    gene_index = {g: j for j, g in enumerate(data.perturbed_genes)}
    control_rows = np.flatnonzero(data.control_mask())
    if control_rows.size == 0:
        raise ValueError("no control cells: there is nothing to pair a perturbed cell with")
    rng = make_rng(int(seed), "perturbseq-pairs")

    conds = tuple(tuple(sorted(c)) for c in conditions)
    starts, ends, plans, which = [], [], [], []
    all_conditions = list(conds)
    if include_control and () not in all_conditions:
        all_conditions.append(())

    for k, cond in enumerate(all_conditions):
        if cond == ():
            rows = control_rows
            # A control cell is paired with a different control cell: pairing it with itself would
            # make the NOOP row the one case where the model is handed its own answer as input.
            if len(rows) < 2:
                continue
            offset = rng.integers(1, len(rows), size=len(rows))
            start = rows[(np.arange(len(rows)) + offset) % len(rows)]
        else:
            rows = np.flatnonzero(np.array([p == cond for p in data.perturbations], dtype=bool))
            if rows.size == 0:
                raise KeyError(f"{cond} is not a measured perturbation; it cannot contribute pairs")
            start = rng.choice(control_rows, size=rows.size, replace=True)
        plan = encode_condition(cond, gene_index)
        starts.append(np.asarray(start, dtype=np.int64))
        ends.append(np.asarray(rows, dtype=np.int64))
        plans.append(np.repeat(np.asarray(plan, dtype=np.int64)[None, :], rows.size, axis=0))
        which.append(np.full(rows.size, k, dtype=np.int64))

    if not starts:
        raise ValueError("no pairs: every condition asked for is absent from the dataset")
    return PerturbSeqPairs(start_row=np.concatenate(starts), end_row=np.concatenate(ends),
                           plans=np.concatenate(plans), condition_index=np.concatenate(which),
                           conditions=tuple(all_conditions))


def split_pairs(pairs: PerturbSeqPairs, seed: int,
                val_fraction: float = VAL_CELL_FRACTION) -> tuple[np.ndarray, np.ndarray]:
    """`(train_idx, val_idx)` over pairs, stratified by condition.

    Stratified, not a flat random split: the selection metric is read on the validation half, and a
    flat split of a dataset whose conditions range from tens to thousands of cells can leave a small
    condition out of validation entirely. Every condition contributes at least one validation pair
    where it has at least two pairs.
    """
    if not 0.0 < float(val_fraction) < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    rng = make_rng(int(seed), "perturbseq-cell-split")
    train, val = [], []
    for k in range(len(pairs.conditions)):
        idx = np.flatnonzero(pairs.condition_index == k)
        if idx.size == 0:
            continue
        order = rng.permutation(idx.size)
        n_val = min(idx.size - 1, max(1, round(float(val_fraction) * idx.size))) \
            if idx.size >= 2 else 0
        val.append(idx[order[:n_val]])
        train.append(idx[order[n_val:]])
    return (np.sort(np.concatenate(train)) if train else np.zeros(0, dtype=np.int64),
            np.sort(np.concatenate(val)) if val else np.zeros(0, dtype=np.int64))


class PerturbSeqEndPointDataset:
    """The pairs of one split as minibatches, gathering rows out of the shared matrix.

    `o_0` and `o_T` are views built per batch, so two datasets over the same `Norman2019` (train and
    validation) cost two index arrays, not two copies of a 2.2 GB matrix.
    """

    def __init__(self, data: Norman2019, pairs: PerturbSeqPairs,
                 index: np.ndarray | None = None, split: str = "train",
                 provenance: dict | None = None):
        self.data = data
        self.pairs = pairs
        sel = (np.arange(len(pairs), dtype=np.int64) if index is None
               else np.asarray(index, dtype=np.int64))
        if sel.size and (sel.min() < 0 or sel.max() >= len(pairs)):
            raise IndexError(f"index out of range for {len(pairs)} pairs")
        self.index = sel
        self.split = str(split)
        self.provenance = dict(provenance or {})
        self._expression = torch.as_tensor(np.ascontiguousarray(data.expression),
                                           dtype=torch.float32)
        self._start = torch.as_tensor(pairs.start_row[sel], dtype=torch.long)
        self._end = torch.as_tensor(pairs.end_row[sel], dtype=torch.long)
        # (n, T) -> (n, T, 1): one agent, as every single-agent dataset here stores it.
        self._plans = torch.as_tensor(pairs.plans[sel], dtype=torch.long)[:, :, None]
        self._condition = torch.as_tensor(pairs.condition_index[sel], dtype=torch.long)

    def __len__(self) -> int:
        return int(self._start.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self._expression.shape[1])

    @property
    def horizon(self) -> int:
        return int(self._plans.shape[1])

    @property
    def n_agents(self) -> int:
        return int(self._plans.shape[2])

    @property
    def action_sizes(self) -> tuple[int, ...]:
        return action_sizes(len(self.data.perturbed_genes))

    def condition_of(self, i: int) -> tuple[str, ...]:
        return self.pairs.conditions[int(self._condition[int(i)])]

    def batch(self, idx: torch.Tensor) -> EndPointBatch:
        o0 = self._expression[self._start[idx]]
        oT = self._expression[self._end[idx]]
        return EndPointBatch(o0=o0, plan=self._plans[idx], oT=oT, xT=oT,
                             rows=torch.as_tensor(idx, dtype=torch.long))

    def iter_batches(self, batch_size: int, generator: torch.Generator | None = None,
                     shuffle: bool = True, drop_last: bool = True,
                     order: torch.Tensor | None = None, start_at: int = 0):
        """Minibatches, with the same resumable contract as `GRNEndPointDataset.iter_batches`."""
        n = len(self)
        if order is None:
            order = (torch.randperm(n, generator=generator) if shuffle else torch.arange(n))
        stop = n - (n % batch_size) if drop_last else n
        for start in range(start_at * batch_size, stop, batch_size):
            yield self.batch(order[start:start + batch_size])

    def rho_samples(self, idx: torch.Tensor, n_actions: int, info_k: int,
                    generator: torch.Generator | None = None) -> dict:
        """The true first sub-action plus `info_k - 1` uniform negatives, as for GRN-500.

        The negatives are uniform over the action table because `rho` here is the *assay's* choice
        of which genes to perturb, and the assay covers its 105 genes at comparable depth; it is not
        the uniform-plus-expert mixture GRN-500 will have once ESC-003 lands.
        """
        actions = self._plans[idx][:, 0, :]
        negatives = torch.randint(0, n_actions, (len(idx), info_k - 1, self.n_agents),
                                  generator=generator)
        return {"rho_action": actions, "rho_negatives": negatives}


def build_split_datasets(data: Norman2019, conditions, seed: int, *,
                         val_fraction: float = VAL_CELL_FRACTION,
                         include_control: bool = True,
                         provenance: dict | None = None):
    """`(train, val, pairs)` for one prediction split's training conditions."""
    pairs = make_pairs(data, conditions, seed, include_control=include_control)
    train_idx, val_idx = split_pairs(pairs, seed, val_fraction)
    prov = {"n_pairs": len(pairs), "n_train_pairs": int(train_idx.size),
            "n_val_pairs": int(val_idx.size), "val_cell_fraction": float(val_fraction),
            "n_conditions_paired": len(pairs.conditions), "pair_seed": int(seed),
            **(provenance or {})}
    return (PerturbSeqEndPointDataset(data, pairs, train_idx, "train", prov),
            PerturbSeqEndPointDataset(data, pairs, val_idx, "val", prov),
            pairs)


def load_perturbseq(path: str | Path | None = None) -> Norman2019:
    """The processed matrix, from `--data` or `$LF_NORMAN_PATH` or `data/processed/norman2019.npz`."""
    import os
    if path is None:
        path = os.environ.get("LF_NORMAN_PATH") or "data/processed/norman2019.npz"
    return load_norman2019(path)

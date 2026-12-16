"""The GRN-500 end-point dataset (item M1.5). appendix section Tasks.

Verbatim: "Data: 30,000 training and 5,000 validation plans (prelim.). Plans are drawn half
uniformly at random and half from the expert ... Only `(o_0, a_{0:4}, o_5)` is stored for end-point
training."

So this loads exactly that tuple and nothing else. The shards come from
`scripts/gen_grn_data.py --mode data` and carry `plan_index` and `is_train`, which is how the
30,000/5,000 split is applied: the split is a property of the plan's position in the stream, not
of how the generation happened to be sharded, so re-sharding cannot move an example from training
to validation.

The **compositional** split of `app:tasks` ("1,650 of the 124,750 gene pairs never appear
together in training") is applied here too, when a split file is passed: see `load_grn_dataset`
and D-22.

`x_T` (the decoder's target in eq. (wmloss)) is `o_T` for this task: the observation *is* the
expression profile. They are returned as separate fields anyway, because for Pixel Push-T they
differ and the world model's `loss` takes both.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

EXPECTED_KEYS = ("o_0", "plans", "o_T", "plan_index", "is_train")
N_TRAIN_PLANS = 30_000           # app:tasks: "30,000 training and 5,000 validation plans"
N_VAL_PLANS = 5_000


@dataclass
class EndPointBatch:
    """One minibatch, in the key names `WorldModel.loss` expects.

    `rows` is which rows of the dataset this batch came from. It is **not** part of `as_dict()` and
    never reaches the loss: it is there so a caller that needs more of the dataset than the batch
    carries -- `rho_samples`, which needs the batch's own actions -- can ask for the right rows
    instead of guessing. Before it existed `train_world_model` passed `arange(batch_size)`, which
    is the first rows of the dataset and not this batch's.
    """

    o0: torch.Tensor
    plan: torch.Tensor
    oT: torch.Tensor
    xT: torch.Tensor
    rows: torch.Tensor | None = None

    def as_dict(self) -> dict:
        return {"o0": self.o0, "plan": self.plan, "oT": self.oT, "xT": self.xT}

    def to(self, device) -> EndPointBatch:
        """`rows` stays where it is: it indexes the dataset's CPU tensors, not the device's."""
        return EndPointBatch(*(t.to(device) for t in (self.o0, self.plan, self.oT, self.xT)),
                             rows=self.rows)


class GRNEndPointDataset:
    """`(o_0, a_{0:T-1}, o_T)` triples for one seed and one split.

    Holds everything in memory: 35,000 x 500 float32 is 70 MB per seed, which is cheaper than
    paying for a DataLoader's workers on a one-core CPU task.
    """

    def __init__(self, o0: np.ndarray, plans: np.ndarray, oT: np.ndarray,
                 plan_index: np.ndarray, unperturbed_profile: np.ndarray | None = None,
                 graph_seed: int = -1, split: str = "train",
                 provenance: dict | None = None):
        if not (len(o0) == len(plans) == len(oT) == len(plan_index)):
            raise ValueError("o_0, plans, o_T and plan_index must have the same length")
        order = np.argsort(plan_index, kind="stable")        # a deterministic, shard-free order
        self.o0 = torch.as_tensor(np.asarray(o0)[order], dtype=torch.float32)
        self.plans = torch.as_tensor(np.asarray(plans)[order], dtype=torch.long)
        self.oT = torch.as_tensor(np.asarray(oT)[order], dtype=torch.float32)
        self.plan_index = torch.as_tensor(np.asarray(plan_index)[order], dtype=torch.long)
        self.unperturbed_profile = (None if unperturbed_profile is None else
                                    torch.as_tensor(unperturbed_profile, dtype=torch.float32))
        self.graph_seed = int(graph_seed)
        self.split = split
        # What the shards said about the split they were filtered against, for the result record
        # (VERIFY report 010 note 1, ORCHESTRATOR instruction 008 §4.1).
        self.provenance = dict(provenance or {})
        if self.plans.ndim == 2:                             # (n, T) -> (n, T, 1), one agent
            self.plans = self.plans[:, :, None]

    def __len__(self) -> int:
        return int(self.o0.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.o0.shape[1])

    @property
    def horizon(self) -> int:
        return int(self.plans.shape[1])

    @property
    def n_agents(self) -> int:
        return int(self.plans.shape[2])

    def batch(self, idx: torch.Tensor) -> EndPointBatch:
        return EndPointBatch(o0=self.o0[idx], plan=self.plans[idx], oT=self.oT[idx],
                             xT=self.oT[idx], rows=torch.as_tensor(idx, dtype=torch.long))

    def iter_batches(self, batch_size: int, generator: torch.Generator | None = None,
                     shuffle: bool = True, drop_last: bool = True,
                     order: torch.Tensor | None = None, start_at: int = 0):
        """Minibatches. "A seed fixes network initialisation, **data shuffling** ..." (`app:common`),
        so the shuffle is driven by a caller-supplied generator and never by global torch state."""
        n = len(self)
        # `order` and `start_at` are for a RESUMED epoch (instruction 016 §3): a checkpoint stores
        # the epoch's permutation and how far into it the run got, so a job that is killed mid-epoch
        # picks up the same batches in the same sequence. Drawn here when not supplied, which is the
        # same draw from the same generator as before, so an uninterrupted run is unchanged.
        if order is None:
            order = (torch.randperm(n, generator=generator) if shuffle else torch.arange(n))
        stop = n - (n % batch_size) if drop_last else n
        for start in range(start_at * batch_size, stop, batch_size):
            yield self.batch(order[start:start + batch_size])

    def rho_samples(self, idx: torch.Tensor, n_actions: int, info_k: int,
                    generator: torch.Generator | None = None) -> dict:
        """`rho` samples for the InfoNCE term: the true action plus `info_k - 1` negatives.

        `rho(.|z)` is the data's own intervention distribution. The uniform half of the dataset is
        drawn uniformly over actions, so uniform negatives are `rho` for it; once the expert half
        exists (ESC-003) the negatives must be drawn from the mixture instead, and this is the one
        place that changes.

        The action used is the plan's **first** sub-action, which is the intervention the
        InfoNCE term is about: `def:info` conditions on `z_0`, and the first action is the only
        one applied at `z_0`.
        """
        actions = self.plans[idx][:, 0, :]                   # (B, n_agents)
        negatives = torch.randint(0, n_actions, (len(idx), info_k - 1, self.n_agents),
                                  generator=generator)
        return {"rho_action": actions, "rho_negatives": negatives}


def load_grn_dataset(data_root: str | Path, graph_seed: int, split: str = "train",
                     max_examples: int | None = None, split_file=None,
                     n_train: int = N_TRAIN_PLANS,
                     n_val: int = N_VAL_PLANS) -> GRNEndPointDataset:
    """Read every shard of one seed and keep the requested split.

    `split` is "train", "validation" or "all". `max_examples` keeps the first N by plan index,
    which is how a reduced-budget smoke run shrinks the data without changing which examples are
    training examples.

    `split_file` applies the **compositional** split (D-22): a plan whose knockouts contain one of
    the 1,650 held-out gene pairs is dropped, because `app:tasks` says those pairs "never appear
    together in training". The surviving plans, in plan-index order, are then the first `n_train`
    training plans and the next `n_val` validation plans -- so the counts the appendix fixes
    (30,000 and 5,000) are counts of *admissible* plans, and the shards must hold enough raw
    plans to supply them (about 12.5% are rejected). A shard set that is too small raises.
    """
    root = Path(data_root) / f"seed_{graph_seed}"
    shards = sorted(root.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(
            f"no shards in {root}. Generate them with "
            f"`python scripts/gen_grn_data.py --mode data --graph-seed {graph_seed} ...` "
            f"(see docs/BUDGET.md for the cost).")
    parts: dict[str, list] = {k: [] for k in EXPECTED_KEYS}
    unperturbed = None
    shard_sha: dict[str, str] = {}
    for path in shards:
        with np.load(path) as z:
            missing = [k for k in EXPECTED_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{path} is missing {missing}; regenerate it")
            for k in EXPECTED_KEYS:
                parts[k].append(z[k])
            if unperturbed is None and "unperturbed_profile" in z.files:
                unperturbed = z["unperturbed_profile"]
            # A shard generated before instruction 007 §2 carries no `split_sha256`, and one
            # generated with `--split-file` carries the fingerprint it was filtered against. Both
            # are loadable -- an unfiltered shard is filtered here instead -- but which is which
            # has to reach the result record, not be inferred later (instruction 008 §4.1).
            shard_sha[path.name] = str(z["split_sha256"]) if "split_sha256" in z.files else ""
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(joined["plan_index"], kind="stable")
    joined = {k: v[order] for k, v in joined.items()}
    applied_sha = ""
    if split_file is not None:
        from ..envs.grn_split import CompositionalSplit

        comp = (split_file if isinstance(split_file, CompositionalSplit)
                else CompositionalSplit.load(split_file))
        applied_sha = comp.fingerprint()
        wrong = {name: sha for name, sha in shard_sha.items() if sha and sha != applied_sha}
        if wrong:
            raise ValueError(
                f"seed {graph_seed}: {len(wrong)} shard(s) were filtered against a different "
                f"compositional split than the one being applied ({applied_sha[:12]}): "
                f"{sorted(wrong)[:3]}. Regenerate them or load the matching split.")
        admissible = comp.plans_are_training(joined["plans"])
        joined = {k: v[admissible] for k, v in joined.items()}
        if len(joined["plan_index"]) < n_train + n_val:
            raise ValueError(
                f"seed {graph_seed}: only {len(joined['plan_index'])} of the shards' plans are "
                f"admissible under the compositional split, {n_train + n_val} are needed. "
                f"Generate more shards (about 12.5% of uniform plans are rejected).")
        is_train = np.zeros(len(joined["plan_index"]), dtype=bool)
        is_train[:n_train] = True
        keep_all = np.zeros_like(is_train)
        keep_all[: n_train + n_val] = True
        joined["is_train"] = is_train
        joined = {k: v[keep_all] for k, v in joined.items()}
    if split == "train":
        keep = joined["is_train"]
    elif split == "validation":
        keep = ~joined["is_train"]
    elif split == "all":
        keep = np.ones(len(joined["is_train"]), dtype=bool)
    else:
        raise ValueError("split must be 'train', 'validation' or 'all'")
    sel = {k: joined[k][keep] for k in ("o_0", "plans", "o_T", "plan_index")}
    if max_examples is not None:
        sel = {k: v[:max_examples] for k, v in sel.items()}
    bare = sorted(name for name, sha in shard_sha.items() if not sha)
    provenance = {
        "n_shards": len(shards),
        "split_sha256_applied": applied_sha,
        "shards_without_split_sha256": len(bare),
        # named, not just counted, so a half-regenerated seed is visible in the record
        "shards_without_split_sha256_names": bare,
        "shard_split_sha256_values": sorted({sha for sha in shard_sha.values() if sha}),
    }
    return GRNEndPointDataset(sel["o_0"], sel["plans"], sel["o_T"], sel["plan_index"],
                              unperturbed_profile=unperturbed, graph_seed=graph_seed,
                              split=split, provenance=provenance)

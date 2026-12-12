"""The GRN-500 end-point dataset (item M1.5). appendix section Tasks.

Verbatim: "Data: 30,000 training and 5,000 validation plans (prelim.). Plans are drawn half
uniformly at random and half from the expert ... Only `(o_0, a_{0:4}, o_5)` is stored for end-point
training."

So this loads exactly that tuple and nothing else. The shards come from
`scripts/gen_grn_data.py --mode data` and carry `plan_index` and `is_train`, which is how the
30,000/5,000 split is applied: the split is a property of the plan's position in the stream, not
of how the generation happened to be sharded, so re-sharding cannot move an example from training
to validation.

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


@dataclass
class EndPointBatch:
    """One minibatch, in the key names `WorldModel.loss` expects."""

    o0: torch.Tensor
    plan: torch.Tensor
    oT: torch.Tensor
    xT: torch.Tensor

    def as_dict(self) -> dict:
        return {"o0": self.o0, "plan": self.plan, "oT": self.oT, "xT": self.xT}

    def to(self, device) -> EndPointBatch:
        return EndPointBatch(*(t.to(device) for t in (self.o0, self.plan, self.oT, self.xT)))


class GRNEndPointDataset:
    """`(o_0, a_{0:T-1}, o_T)` triples for one seed and one split.

    Holds everything in memory: 35,000 x 500 float32 is 70 MB per seed, which is cheaper than
    paying for a DataLoader's workers on a one-core CPU task.
    """

    def __init__(self, o0: np.ndarray, plans: np.ndarray, oT: np.ndarray,
                 plan_index: np.ndarray, unperturbed_profile: np.ndarray | None = None,
                 graph_seed: int = -1, split: str = "train"):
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
                             xT=self.oT[idx])

    def iter_batches(self, batch_size: int, generator: torch.Generator | None = None,
                     shuffle: bool = True, drop_last: bool = True):
        """Minibatches. "A seed fixes network initialisation, **data shuffling** ..." (`app:common`),
        so the shuffle is driven by a caller-supplied generator and never by global torch state."""
        n = len(self)
        order = (torch.randperm(n, generator=generator) if shuffle else torch.arange(n))
        stop = n - (n % batch_size) if drop_last else n
        for start in range(0, stop, batch_size):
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
                     max_examples: int | None = None) -> GRNEndPointDataset:
    """Read every shard of one seed and keep the requested split.

    `split` is "train", "validation" or "all". `max_examples` keeps the first N by plan index,
    which is how a reduced-budget smoke run shrinks the data without changing which examples are
    training examples.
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
    for path in shards:
        with np.load(path) as z:
            missing = [k for k in EXPECTED_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{path} is missing {missing}; regenerate it")
            for k in EXPECTED_KEYS:
                parts[k].append(z[k])
            if unperturbed is None and "unperturbed_profile" in z.files:
                unperturbed = z["unperturbed_profile"]
    joined = {k: np.concatenate(v) for k, v in parts.items()}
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
        order = np.argsort(sel["plan_index"], kind="stable")[:max_examples]
        sel = {k: v[order] for k, v in sel.items()}
    return GRNEndPointDataset(sel["o_0"], sel["plans"], sel["o_T"], sel["plan_index"],
                              unperturbed_profile=unperturbed, graph_seed=graph_seed,
                              split=split)

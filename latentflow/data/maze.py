"""Maze2D-N end-point data (item M2.4), the same `(o_0, a_{0:T-1}, o_T)` shape as GRN-500.

`app:tasks` fixes the counts: "Data: 5,000 training and 1,000 validation episodes per N", for
N in {1,2,3,4,6,8}. An episode here is a start state, a goal per agent, one open-loop plan and
the end state it reached; the goals travel with the episode because the task's reward
`exp(-||x_T-x^star||^2)` is measured against them and they are not part of `o_T`.

The observation is `MazeState.flat()`: every agent's position then every agent's velocity, so
`4N` floats. The decoder target is the whole observation; the reward only reads the position
half, which is why `goals` is `2N` wide and kept separately rather than folded into `x_T`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from latentflow.data.grn import EndPointBatch

EXPECTED_KEYS = ("o_0", "plans", "o_T", "goals", "episode_index", "is_train")
N_TRAIN_EPISODES = 5_000         # app:tasks
N_VAL_EPISODES = 1_000


class MazeEndPointDataset:
    """One N and one split, in memory (6,000 x 4N floats is tiny)."""

    def __init__(self, o0: np.ndarray, plans: np.ndarray, oT: np.ndarray, goals: np.ndarray,
                 episode_index: np.ndarray, n_agents: int = -1, split: str = "train",
                 provenance: dict | None = None):
        if not (len(o0) == len(plans) == len(oT) == len(goals) == len(episode_index)):
            raise ValueError("o_0, plans, o_T, goals and episode_index must have equal length")
        order = np.argsort(episode_index, kind="stable")      # deterministic, shard-free
        self.o0 = torch.as_tensor(np.asarray(o0)[order], dtype=torch.float32)
        self.plans = torch.as_tensor(np.asarray(plans)[order], dtype=torch.long)
        self.oT = torch.as_tensor(np.asarray(oT)[order], dtype=torch.float32)
        self.goals = torch.as_tensor(np.asarray(goals)[order], dtype=torch.float32)
        self.episode_index = torch.as_tensor(np.asarray(episode_index)[order], dtype=torch.long)
        self.split = split
        # Which bytes this split was built from. The world-model cache key is computed from it
        # (`scripts/run.py`), so two shard sets for the same N that differ in content get different
        # keys instead of silently sharing one checkpoint -- the same guard the pixel task needed
        # when two sigmas hashed alike.
        self.provenance = dict(provenance or {})
        if self.plans.ndim == 2:                              # (n, T) -> (n, T, 1)
            self.plans = self.plans[:, :, None]
        self._n_agents = int(n_agents if n_agents > 0 else self.plans.shape[2])
        if self.plans.shape[2] != self._n_agents:
            raise ValueError(f"plans carry {self.plans.shape[2]} agents, not {self._n_agents}")
        if self.o0.shape[1] != 4 * self._n_agents:
            raise ValueError(f"o_0 is {self.o0.shape[1]} wide, not 4 x {self._n_agents}")

    def __len__(self) -> int:
        return int(self.o0.shape[0])

    @property
    def obs_dim(self) -> int:
        return int(self.o0.shape[1])

    @property
    def horizon(self) -> int:
        return int(self.plans.shape[1])

    @property
    def n_agents(self) -> int:
        return self._n_agents

    def batch(self, idx: torch.Tensor) -> EndPointBatch:
        return EndPointBatch(o0=self.o0[idx], plan=self.plans[idx], oT=self.oT[idx],
                             xT=self.oT[idx], rows=torch.as_tensor(idx, dtype=torch.long))

    def iter_batches(self, batch_size: int, generator: torch.Generator | None = None,
                     shuffle: bool = True, drop_last: bool = True,
                     order: torch.Tensor | None = None, start_at: int = 0):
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
        """The InfoNCE term's `rho` samples: the plan's first sub-action plus uniform negatives.

        Same shape and the same caveat as `GRNEndPointDataset.rho_samples`: the data is a
        mixture of uniform and goal-directed plans (D-26), so uniform negatives are `rho` only
        for the uniform half. The mixture weight is in the shard metadata.
        """
        actions = self.plans[idx][:, 0, :]
        negatives = torch.randint(0, n_actions, (len(idx), info_k - 1, self.n_agents),
                                  generator=generator)
        return {"rho_action": actions, "rho_negatives": negatives}


def _sha256(path: Path) -> str:
    """The shard's content hash, for the provenance the cache key is built from.

    Read in blocks rather than whole, as `latentflow/data/pusht_pixel.py` does, so the cost does
    not grow with a shard set that grows.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_maze_dataset(data_root: str | Path, n_agents: int, split: str = "train",
                      max_examples: int | None = None) -> MazeEndPointDataset:
    """Read every shard for one N and keep one split ("train", "validation" or "all")."""
    root = Path(data_root) / f"n_{int(n_agents)}"
    shards = sorted(root.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(
            f"no shards in {root}. Generate them with "
            f"`python scripts/gen_maze_data.py --n-agents {n_agents} ...`")
    parts: dict[str, list] = {k: [] for k in EXPECTED_KEYS}
    for path in shards:
        with np.load(path) as z:
            missing = [k for k in EXPECTED_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{path} is missing {missing}; regenerate it")
            for k in EXPECTED_KEYS:
                parts[k].append(z[k])
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(joined["episode_index"], kind="stable")
    joined = {k: v[order] for k, v in joined.items()}
    if split != "all":
        keep = joined["is_train"].astype(bool)
        keep = keep if split == "train" else ~keep
        joined = {k: v[keep] for k, v in joined.items()}
    if max_examples is not None:
        joined = {k: v[:max_examples] for k, v in joined.items()}
    provenance = {
        "n_shards": len(shards),
        "n_agents": int(n_agents),
        # Named as well as counted, so a half-regenerated N is visible in the record rather than
        # only in a changed hash.
        "shard_names": [path.name for path in shards],
        "shard_sha256": [_sha256(path) for path in shards],
        "n_examples": len(joined["episode_index"]),
        "max_examples": None if max_examples is None else int(max_examples),
    }
    return MazeEndPointDataset(o0=joined["o_0"], plans=joined["plans"], oT=joined["o_T"],
                               goals=joined["goals"], episode_index=joined["episode_index"],
                               n_agents=int(n_agents), split=split, provenance=provenance)

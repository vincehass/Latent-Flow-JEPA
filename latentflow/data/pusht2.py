"""PushT-2's end-point dataset: `tab:twoagent`'s second task group.

An episode here is a start state, one goal for the block, one open-loop plan of `(HORIZON,
n_pushers)` grid indices, and the end state it reached. Built to the same shape as
`latentflow/data/maze.py` so the two groups of `tab:twoagent` are loaded the same way, and the same
split-by-index convention so a shard labels its own episodes without seeing the rest.

**The goal travels with the episode, 2 floats wide.** `PushT2.log_reward` reads
`state.block_pose[:2]` and `PushTState.observe()` is `[x, y, cos t, sin t, vx, vy, omega,
pushers...]`, so the scored slots are `(0, 1)` of an 11-float observation and the other nine are
unscored (`latentflow/utils/reward_mask.py`, D-73). It is kept separately rather than folded into
`x_T` for the reason Maze2D-N's is: `x_T` is the whole observation and the goal is not.

**The counts and the plan mixture are D-76's, not the appendix's.** `app:tasks` fixes Maze2D-N's
("5,000 training and 1,000 validation episodes per N") and GRN-500's plan mixture ("half uniformly
at random and half from the expert") and, as far as this repository records, states neither for
PushT-2. D-76 mirrors both, for the reason D-26 gave when it mirrored the mixture onto Maze2D-N;
generation costs 3.3-5.1 ms an episode, so the choice is reversible for about 25 CPU-seconds and
the config must declare it rather than inherit it silently.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from ..envs.pusht import HORIZON, N_PUSHERS
from .grn import EndPointBatch

N_TRAIN_EPISODES = 5_000         # D-76, mirroring app:tasks's Maze2D-N counts
N_VAL_EPISODES = 1_000
GOAL_DIRECTED_FRACTION = 0.5     # D-76, mirroring app:tasks's GRN-500 mixture
EXPECTED_KEYS = ("o_0", "plans", "o_T", "goals", "episode_index", "is_train")


class PushT2EndPointDataset:
    """One split of PushT-2, in memory (6,000 x 11 floats is nothing)."""

    def __init__(self, o0: np.ndarray, plans: np.ndarray, oT: np.ndarray, goals: np.ndarray,
                 episode_index: np.ndarray, n_pushers: int = N_PUSHERS, split: str = "train",
                 provenance: dict | None = None, o_steps: np.ndarray | None = None):
        if not (len(o0) == len(plans) == len(oT) == len(goals) == len(episode_index)):
            raise ValueError("o_0, plans, o_T, goals and episode_index must have equal length")
        order = np.argsort(episode_index, kind="stable")      # deterministic, shard-free
        self.o0 = torch.as_tensor(np.asarray(o0)[order], dtype=torch.float32)
        self.plans = torch.as_tensor(np.asarray(plans)[order], dtype=torch.long)
        self.oT = torch.as_tensor(np.asarray(oT)[order], dtype=torch.float32)
        self.goals = torch.as_tensor(np.asarray(goals)[order], dtype=torch.float32)
        self.episode_index = torch.as_tensor(np.asarray(episode_index)[order], dtype=torch.long)
        self.split = split
        self.provenance = dict(provenance or {})
        # DEV-028 / D-85. `None` on every shard generated before `--record-steps`, which is all of
        # them; the shape is checked here rather than at the first optimiser step, because a
        # mis-shaped array would otherwise broadcast inside the loss.
        self.o_steps = (None if o_steps is None else
                        torch.as_tensor(np.asarray(o_steps)[order], dtype=torch.float32))
        if self.plans.ndim == 2:                              # (n, T) -> (n, T, 1)
            self.plans = self.plans[:, :, None]
        self._n_pushers = int(n_pushers if n_pushers > 0 else self.plans.shape[2])
        if self.plans.shape[2] != self._n_pushers:
            raise ValueError(f"plans carry {self.plans.shape[2]} pushers, not {self._n_pushers}")
        if self.o0.shape[1] != 7 + 2 * self._n_pushers:
            raise ValueError(
                f"o_0 is {self.o0.shape[1]} wide, not 7 + 2 x {self._n_pushers}; "
                f"`PushTState.observe()` returns `7 + 2N`")
        if self.o_steps is not None:
            want = (len(self.o0), self.plans.shape[1] - 1, self.o0.shape[1])
            if tuple(self.o_steps.shape) != want:
                raise ValueError(
                    f"o_steps is {tuple(self.o_steps.shape)}, not {want}: (N, T-1, obs_dim). "
                    f"t = T is o_T's and t = 0 is o_0's, so T-1 intermediate observations are "
                    f"expected and a different count would broadcast inside the loss.")
        if self.goals.shape[1] != 2:
            raise ValueError(
                f"goals are {self.goals.shape[1]} wide, not 2. PushT-2's goal is the BLOCK's "
                f"target position; the pushers have no goal of their own and are not scored.")

    def __len__(self) -> int:
        return int(self.o0.shape[0])

    @property
    def obs_dim(self) -> int:
        return int(self.o0.shape[1])

    @property
    def horizon(self) -> int:
        return int(self.plans.shape[1])

    @property
    def n_pushers(self) -> int:
        return self._n_pushers

    # `n_agents` as well, because the planner layer counts agents and does not know that this
    # task's agents are pushers. One property delegating to the other, so the two cannot drift.
    @property
    def n_agents(self) -> int:
        return self._n_pushers

    def batch(self, idx: torch.Tensor) -> EndPointBatch:
        # `xT=oT`: the observation IS the measurement here -- there is no image in front of it, so
        # `task_dims._pusht2` leaves `measure_dim` unset and the decoder's width is `obs_dim`.
        return EndPointBatch(o0=self.o0[idx], plan=self.plans[idx], oT=self.oT[idx],
                             xT=self.oT[idx], rows=torch.as_tensor(idx, dtype=torch.long),
                             o_steps=None if self.o_steps is None else self.o_steps[idx])

    def iter_batches(self, batch_size: int, generator: torch.Generator | None = None,
                     shuffle: bool = True, drop_last: bool = True,
                     order: torch.Tensor | None = None, start_at: int = 0):
        n = len(self)
        if order is None:
            order = (torch.randperm(n, generator=generator) if shuffle else torch.arange(n))
        stop = n - (n % batch_size) if drop_last else n
        for start in range(start_at * batch_size, stop, batch_size):
            yield self.batch(order[start:start + batch_size])

    def rho_samples(self, idx: torch.Tensor, n_actions: int, info_k: int,
                    generator: torch.Generator | None = None) -> dict:
        """The InfoNCE term's `rho`: the plan's first sub-action plus uniform negatives.

        Same shape and the same caveat as Maze2D-N's: the data is a mixture of uniform and
        reference plans (D-76), so uniform negatives are `rho` for the uniform half alone. The
        mixture weight is in the shard metadata.
        """
        actions = self.plans[idx][:, 0, :]
        negatives = torch.randint(0, n_actions, (len(idx), info_k - 1, self.n_pushers),
                                  generator=generator)
        return {"rho_action": actions, "rho_negatives": negatives}


def _sha256(path: Path) -> str:
    """The shard's content hash, in blocks so the cost does not grow with the shard set."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pusht2_dataset(data_root: str | Path, n_pushers: int = N_PUSHERS, split: str = "train",
                        max_examples: int | None = None) -> PushT2EndPointDataset:
    """Read every shard for one pusher count and keep one split."""
    root = Path(data_root) / f"n_{int(n_pushers)}"
    shards = sorted(root.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(
            f"no shards in {root}. Generate them with "
            f"`python scripts/gen_pusht2_data.py --n-pushers {n_pushers} ...`")
    parts: dict[str, list] = {k: [] for k in EXPECTED_KEYS}
    have_steps: list[bool] = []
    step_parts: list = []
    for path in shards:
        with np.load(path) as z:
            missing = [k for k in EXPECTED_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{path} is missing {missing}; regenerate it")
            for k in EXPECTED_KEYS:
                parts[k].append(z[k])
            # DEV-028's optional key. **All or nothing across the shards**: a corpus half of which
            # carries intermediates would silently train the multi-step term on a subset of the
            # episodes, and which subset would depend on the glob's order.
            have_steps.append("o_steps" in z.files)
            if have_steps[-1]:
                step_parts.append(z["o_steps"])
    if any(have_steps) and not all(have_steps):
        carried = [p.name for p, h in zip(shards, have_steps) if h]
        raise ValueError(
            f"{sum(have_steps)} of {len(shards)} shards in {root} carry `o_steps` ({carried}). "
            f"It is all or nothing: a corpus that carries intermediates for some episodes would "
            f"train D-85's multi-step term on a subset chosen by the glob's order. Regenerate the "
            f"rest with `--record-steps`, or delete the ones that have it.")
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    if all(have_steps) and step_parts:
        joined["o_steps"] = np.concatenate(step_parts)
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
        "n_pushers": int(n_pushers),
        "shard_names": [path.name for path in shards],
        "shard_sha256": [_sha256(path) for path in shards],
        "n_examples": len(joined["episode_index"]),
        "max_examples": None if max_examples is None else int(max_examples),
        # In the record, because "was this corpus able to feed the multi-step term" is a property
        # of the data a result is read against, not of the run's config.
        "carries_o_steps": bool(joined.get("o_steps") is not None),
    }
    return PushT2EndPointDataset(o0=joined["o_0"], plans=joined["plans"], oT=joined["o_T"],
                                 goals=joined["goals"],
                                 episode_index=joined["episode_index"],
                                 n_pushers=int(n_pushers), split=split, provenance=provenance,
                                 o_steps=joined.get("o_steps"))


__all__ = ["GOAL_DIRECTED_FRACTION", "HORIZON", "N_TRAIN_EPISODES", "N_VAL_EPISODES",
           "PushT2EndPointDataset", "load_pusht2_dataset"]

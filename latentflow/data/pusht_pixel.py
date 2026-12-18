"""Pixel Push-T end-point data (item M4.1), the same `(o_0, a_{0:T-1}, o_T)` shape as GRN-500.

`app:tasks` gives this task three sentences -- "As PushT-2 with a single pusher and 64x64 RGB
observations", the noise sweep, and the demonstration counts -- and `tab:robust`'s caption gives
the two halves. **It does not say what the reward is measured on**, and that is ESC-017 item 1: the
two readings are PushT-2's own state (block pose, velocities, pusher position: `observe()`'s
`7 + 2N` floats, so 9 here) and the 64x64x3 end image. They are a different reward in different
units, so a cell computed under the wrong one is a well-formed number that no other table can be
compared with.

**This module therefore stores both and commits to neither.** `end_state` and `end_image` both
travel with every episode, and `measurement()` returns whichever a caller asks for by name,
refusing anything else. Generation is the expensive half -- MuJoCo contact over 16 sub-actions of
50 steps -- so storing both costs 9 floats an episode and means no demonstration set is regenerated
whichever way ESC-017 is ruled. `scripts/run.py` must not call `measurement()` until that ruling
exists; `tests/test_pusht_pixel_data.py` pins that neither name is a default.

The observation is the image as `uint8`, which is what `PixelPushT.render` produces, and is
converted to float32 in [0, 1] only when a batch is taken: 6,000 episodes of two 64x64x3 frames is
147 MB as `uint8` and 590 MB as float32, and the conversion is a memory copy either way.

Actions are PushT-2's: continuous in `[-1,1]^2`, "discretised to a 5x5 grid for the GFlowNet". Both
forms are kept -- `plan_index` for the world model's action tables and for the GFlowNet, and
`plan_continuous` for CEM and PLDM's MPPI, which search the box. They are not independent:
`plan_index` is `grid_index(plan_continuous)` and `tests/test_pusht_pixel_data.py` pins that the
stored pair agrees, because a demonstration whose index does not match its command would train the
world model on an action the simulator never took.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from latentflow.data.grn import EndPointBatch
from latentflow.envs.pusht import N_ACTIONS, grid_index
from latentflow.envs.pusht_pixel import PIXEL_CHANNELS, PIXEL_RESOLUTION

EXPECTED_KEYS = ("start_image", "end_image", "end_state", "plan_continuous", "plan_index",
                 "goal", "success", "log_reward", "episode_index", "is_train")

# ESC-017 item 1. The two readings, by name; `measurement()` takes one of these and nothing else.
MEASUREMENTS = ("state", "image")

# ESC-017 item 4: BUILD's proposal, held in one place so a ruling changes one line. Not a count of
# demonstrations the table reports -- the validation set is fixed across all twelve columns and is
# never part of the demo count, so the demo axis means training data alone.
N_VAL_DEMONSTRATIONS = 1_000


class PixelPushTEndPointDataset:
    """One (sigma, seed, split) of pixel Push-T, in memory as `uint8` frames."""

    def __init__(self, start_image: np.ndarray, end_image: np.ndarray, end_state: np.ndarray,
                 plan_continuous: np.ndarray, plan_index: np.ndarray, goal: np.ndarray,
                 success: np.ndarray, log_reward: np.ndarray, episode_index: np.ndarray,
                 split: str = "train", action_sigma: float = 0.0,
                 provenance: dict | None = None):
        lengths = {len(start_image), len(end_image), len(end_state), len(plan_continuous),
                   len(plan_index), len(goal), len(success), len(log_reward),
                   len(episode_index)}
        if len(lengths) != 1:
            raise ValueError(f"the arrays have different lengths: {sorted(lengths)}")
        order = np.argsort(np.asarray(episode_index), kind="stable")   # deterministic, shard-free
        self.start_image = torch.as_tensor(np.asarray(start_image)[order])
        self.end_image = torch.as_tensor(np.asarray(end_image)[order])
        if self.start_image.dtype != torch.uint8 or self.end_image.dtype != torch.uint8:
            raise ValueError(
                f"frames must be uint8 as `PixelPushT.render` produces them, not "
                f"{self.start_image.dtype} / {self.end_image.dtype}: a float32 store is four times "
                f"the memory and hides a rescaling that has already happened")
        res, chan = PIXEL_RESOLUTION, PIXEL_CHANNELS
        for name, t in (("start_image", self.start_image), ("end_image", self.end_image)):
            if tuple(t.shape[1:]) != (res, res, chan):
                raise ValueError(f"{name} is {tuple(t.shape[1:])}, not ({res}, {res}, {chan})")
        self.end_state = torch.as_tensor(np.asarray(end_state)[order], dtype=torch.float32)
        self.plan_continuous = torch.as_tensor(
            np.asarray(plan_continuous)[order], dtype=torch.float32)
        self.plan_index = torch.as_tensor(np.asarray(plan_index)[order], dtype=torch.long)
        self.goal = torch.as_tensor(np.asarray(goal)[order], dtype=torch.float32)
        self.success = torch.as_tensor(np.asarray(success)[order], dtype=torch.bool)
        self.log_reward = torch.as_tensor(np.asarray(log_reward)[order], dtype=torch.float32)
        self.episode_index = torch.as_tensor(np.asarray(episode_index)[order], dtype=torch.long)
        self.split = split
        self.action_sigma = float(action_sigma)
        # Read by `world_model_spec` into the world-model cache key, which is why it carries the
        # SHARD HASHES and the sigma rather than only a count. Two cells of `tab:robust`'s left
        # half differ in nothing a world model can see except their data -- same architecture, same
        # steps, same seed, same device -- so without the data's identity in the key all five sigma
        # cells would hit one cached model and the noise sweep would be flat by construction, with
        # no error anywhere. `GRNEndPointDataset` carries the same field for the same reason.
        self.provenance = dict(provenance or {})

        if self.plan_index.ndim == 2:                       # (n, T) -> (n, T, 1)
            self.plan_index = self.plan_index[:, :, None]
        if self.plan_continuous.shape[:2] != self.plan_index.shape[:2]:
            raise ValueError(
                f"plan_continuous is {tuple(self.plan_continuous.shape)} and plan_index is "
                f"{tuple(self.plan_index.shape)}: they describe different plans")
        if self.plan_continuous.shape[-1] != 2:
            raise ValueError(
                f"an action is 2-D in [-1,1]^2 ({self.plan_continuous.shape[-1]} given)")
        if self.plan_index.numel() and int(self.plan_index.max()) >= N_ACTIONS:
            raise ValueError(
                f"action index {int(self.plan_index.max())} outside 0..{N_ACTIONS - 1}: the plan "
                f"was discretised against a different grid")

    # -------------------------------------------------------------------------------- shape
    def __len__(self) -> int:
        return int(self.start_image.shape[0])

    @property
    def obs_dim(self) -> int:
        """Flattened, which is what a run records; the conv encoder reads the image itself."""
        return int(PIXEL_RESOLUTION * PIXEL_RESOLUTION * PIXEL_CHANNELS)

    @property
    def horizon(self) -> int:
        return int(self.plan_index.shape[1])

    @property
    def n_agents(self) -> int:
        return int(self.plan_index.shape[2])

    @property
    def state_dim(self) -> int:
        return int(self.end_state.shape[1])

    # -------------------------------------------------------------------------- the two readings
    def measurement(self, which: str, idx: torch.Tensor | None = None) -> torch.Tensor:
        """`x_T` under one of ESC-017 item 1's two readings, named explicitly.

        There is deliberately **no default for `which`**, and there still is none now that D-58 has
        ruled it is the state. A default is how a table gets written in the wrong units: both
        readings give a tensor of the right rank, the training loop converges on either, and only
        the caption would be wrong. The ruling means the run path passes `"state"` explicitly; it
        does not mean a caller may get a reading by forgetting to choose.

        `idx` selects rows **before** the conversion. Without it the image reading converted the
        whole store to float32 on every call -- 590 MB at 6,000 episodes, per training step, for a
        batch of 256 (VERIFY report 042 note 2). D-58 makes the image path dead for `tab:robust`,
        but it is still callable and E7 or an ablation could reach for it, so it is fixed rather
        than left as a trap.
        """
        if which == "state":
            return self.end_state if idx is None else self.end_state[idx]
        if which == "image":
            frames = self.end_image if idx is None else self.end_image[idx]
            return self._as_float(frames).reshape(frames.shape[0], -1)
        raise ValueError(
            f"measurement {which!r} is not one of {MEASUREMENTS}. ESC-017 item 1 is the question "
            f"of which of those two `tab:robust` is measured on; it has no third answer and no "
            f"default.")

    @staticmethod
    def _as_float(frames: torch.Tensor) -> torch.Tensor:
        """`uint8` frames to float32 in [0, 1]. The only place the scaling happens."""
        return frames.to(torch.float32) / 255.0

    def images(self, idx: torch.Tensor, end: bool = False) -> torch.Tensor:
        """`(B, C, H, W)` float32 in [0, 1], the layout `ConvEncoder` expects."""
        frames = self.end_image[idx] if end else self.start_image[idx]
        return self._as_float(frames).permute(0, 3, 1, 2).contiguous()

    # -------------------------------------------------------------------------------- batching
    def batch(self, idx: torch.Tensor, measurement: str | None = None) -> EndPointBatch:
        """One batch. `measurement` is required once a reward is being trained, for the reason
        `measurement()` gives; `None` fills `xT` with the END IMAGE flattened only so that the
        shape machinery can be exercised before ESC-017 is answered, and a run must pass a name."""
        o0 = self._as_float(self.start_image[idx]).reshape(len(idx), -1)
        oT = self._as_float(self.end_image[idx]).reshape(len(idx), -1)
        # `idx` INTO `measurement`, not after it: see its docstring (VERIFY report 042 note 2).
        xT = oT if measurement is None else self.measurement(measurement, idx)
        # `rows=idx`: which dataset rows this batch is, for the InfoNCE positive (report 037).
        # Without it `train_world_model` cannot pair `rho_samples` with this batch's `z0`, and it
        # now refuses rather than silently drawing the positive from rows 0..B-1 -- which is what
        # this task would have done, on a 25-action space (VERIFY report 042 note 1).
        return EndPointBatch(o0=o0, plan=self.plan_index[idx], oT=oT, xT=xT,
                             rows=torch.as_tensor(idx, dtype=torch.long))

    def iter_batches(self, batch_size: int, generator: torch.Generator | None = None,
                     shuffle: bool = True, drop_last: bool = True,
                     order: torch.Tensor | None = None, start_at: int = 0,
                     measurement: str | None = None):
        n = len(self)
        # `order` and `start_at` resume an epoch exactly as the GRN and Maze datasets do
        # (instruction 016 §3); an uninterrupted run draws the same permutation as before.
        if order is None:
            order = (torch.randperm(n, generator=generator) if shuffle else torch.arange(n))
        stop = n - (n % batch_size) if drop_last else n
        for start in range(start_at * batch_size, stop, batch_size):
            yield self.batch(order[start:start + batch_size], measurement=measurement)

    def rho_samples(self, idx: torch.Tensor, n_actions: int, info_k: int,
                    generator: torch.Generator | None = None) -> dict:
        """The InfoNCE term's `rho`: the plan's first sub-action plus uniform negatives.

        Same shape as the other two datasets'. The caveat here is sharper than theirs: these plans
        come from `reference_plan`, the scripted demonstrator, and **not** half uniformly
        (DEV-010's situation on a task whose only data is demonstrations), so uniform negatives are
        not `rho` at all. The mixture is in the shard metadata and the deviation is the data's.
        """
        actions = self.plan_index[idx][:, 0, :]
        negatives = torch.randint(0, n_actions, (len(idx), info_k - 1, self.n_agents),
                                  generator=generator)
        return {"rho_action": actions, "rho_negatives": negatives}


def check_plan_discretisation(plan_continuous: np.ndarray, plan_index: np.ndarray) -> None:
    """Refuse a stored pair whose index is not the grid cell of its command.

    A demonstration whose `plan_index` disagrees with `plan_continuous` trains the world model on
    an action the simulator never took, and nothing downstream would notice: both arrays are the
    right shape and the loss falls either way.
    """
    cont = np.asarray(plan_continuous, dtype=float).reshape(-1, 2)
    idx = np.asarray(plan_index).reshape(-1)
    if len(cont) != len(idx):
        raise ValueError(f"{len(cont)} commands against {len(idx)} indices")
    expected = np.array([grid_index(a) for a in cont], dtype=np.int64)
    bad = np.nonzero(expected != idx)[0]
    if bad.size:
        first = int(bad[0])
        raise ValueError(
            f"{bad.size} of {len(idx)} stored action indices are not the grid cell of their "
            f"command (first at {first}: command {cont[first].tolist()} is cell "
            f"{int(expected[first])}, stored {int(idx[first])})")


def _sha256(path: Path) -> str:
    """The shard's content hash, for the provenance the cache key is built from.

    Read in blocks rather than whole: a full shard set is ~180 MB of frames, and the cache key is
    computed at the start of every run.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pusht_pixel_dataset(data_root: str | Path, action_sigma: float, seed: int,
                             split: str = "train",
                             max_examples: int | None = None) -> PixelPushTEndPointDataset:
    """Read every shard for one (sigma, seed) and keep one split.

    `sigma` is in the path rather than in the record alone because `tab:robust`'s left half is a
    sweep over it and the demonstrations are drawn under the sigma they will be evaluated at
    (ESC-017 item 3): two sigmas are two datasets, not two views of one.
    """
    root = Path(data_root) / f"sigma_{float(action_sigma):g}" / f"seed_{int(seed)}"
    shards = sorted(root.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(
            f"no shards in {root}. Generate them with `python scripts/gen_pusht_pixel_data.py "
            f"--action-sigma {action_sigma:g} --data-seed {seed} ...`")
    parts: dict[str, list] = {k: [] for k in EXPECTED_KEYS}
    for path in shards:
        with np.load(path) as z:
            missing = [k for k in EXPECTED_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{path} is missing {missing}; regenerate it")
            for k in EXPECTED_KEYS:
                parts[k].append(z[k])
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    is_train = joined.pop("is_train").astype(bool)
    if split == "train":
        keep = is_train
    elif split == "validation":
        keep = ~is_train
    elif split == "all":
        keep = np.ones_like(is_train)
    else:
        raise ValueError(f"split {split!r} is not 'train', 'validation' or 'all'")
    sel = {k: v[keep] for k, v in joined.items()}
    if max_examples is not None:
        # Ordered by episode index first, so a truncated set is a PREFIX of the full one and a
        # 1-demonstration run trains on the same demonstration a 500-demonstration run starts with.
        # That is what makes `tab:robust`'s right half a nested sweep rather than seven samples.
        order = np.argsort(sel["episode_index"], kind="stable")[:int(max_examples)]
        sel = {k: v[order] for k, v in sel.items()}
    check_plan_discretisation(sel["plan_continuous"], sel["plan_index"])
    provenance = {
        "n_shards": len(shards),
        "action_sigma": float(action_sigma),
        "data_seed": int(seed),
        # Named and hashed, not merely counted: a half-regenerated sigma is then visible in the
        # record instead of being a count that happens to match.
        "shard_names": [path.name for path in shards],
        "shard_sha256": [_sha256(path) for path in shards],
        "n_examples": len(sel["episode_index"]),
        "max_examples": None if max_examples is None else int(max_examples),
    }
    return PixelPushTEndPointDataset(**sel, split=split, action_sigma=float(action_sigma),
                                     provenance=provenance)

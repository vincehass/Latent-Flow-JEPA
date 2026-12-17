"""The three widths a world model needs from a task, resolved in ONE place.

`scripts/run.py` builds the model and `scripts/wm_cache_plan.py` derives the same cache keys without
running anything, so a task's `(obs_dim, action_sizes, measure_dim)` must come from a single
function or the two will disagree and the plan will name checkpoints the runs never write. That is
the same argument `world_model_kwargs` already makes for itself, one level up.

While GRN-500 was the only task with a run path those three widths were inlined in `run.py` as
`obs_dim=n_genes, action_sizes=(n_genes + 1,)`, with `measure_dim` left at its default. Both
identities are **coincidences of GRN-500**:

* `obs_dim == n_genes` because "the observation *is* the expression profile"
  (`latentflow/data/grn.py`);
* `len(action_sizes[0]) == n_genes + 1` because the intervention is one gene plus a no-op;
* `measure_dim` is unset because `x_T` is `o_T`, so the decoder's output width is already `obs_dim`.

None of the three holds on pixel Push-T, where the observation is a 64x64x3 image, the action is one
of 25 grid cells, and `x_T` is PushT-2's 9-float state (D-58). Hence this module.

**GRN-500's dict must not move**, because the world-model cache key is computed from it and every
checkpoint and record already written carries the old key.
`tests/test_task_dims.py::test_grn500_s_world_model_kwargs_have_not_moved` pins the exact kwargs
dict against a literal captured before this module existed.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["TaskDims", "task_dims"]


@dataclass(frozen=True)
class TaskDims:
    """What a task tells the world model about its own shapes.

    `measure_dim` is `None` when `x_T` is the observation itself, which is not the same as "equal to
    `obs_dim`": `world_model_kwargs` leaves the key out of its dict entirely when it is None, and a
    key absent is a different cache key from a key present at its default value.
    """

    obs_dim: int
    horizon: int
    action_sizes: tuple[int, ...]
    measure_dim: int | None = None

    def __post_init__(self) -> None:
        if self.obs_dim < 1:
            raise ValueError(f"obs_dim must be positive, got {self.obs_dim}")
        if self.horizon < 1:
            raise ValueError(f"horizon must be positive, got {self.horizon}")
        if not self.action_sizes or any(int(a) < 1 for a in self.action_sizes):
            raise ValueError(f"action_sizes must be non-empty and positive, got "
                             f"{self.action_sizes}")
        if self.measure_dim is not None and self.measure_dim < 1:
            raise ValueError(f"measure_dim must be positive or None, got {self.measure_dim}")

    def kwargs(self) -> dict:
        """The keyword arguments `world_model_kwargs` takes, so no caller spells them out."""
        return {"action_sizes": self.action_sizes, "measure_dim": self.measure_dim}


def _grn500(task: dict) -> TaskDims:
    n_genes = int(task["n_genes"])
    # `(n_genes + 1,)` -- one intervention per gene plus the no-op -- and `measure_dim` unset,
    # exactly as `run.py` inlined them. Changing either moves every GRN-500 cache key.
    return TaskDims(obs_dim=n_genes, horizon=int(task["horizon"]),
                    action_sizes=(n_genes + 1,), measure_dim=None)


def _pusht_pixel(task: dict) -> TaskDims:
    # Imported here, not at module scope, so that `task_dims` for GRN-500 does not pull in the
    # pixel environment (and mujoco) on a cluster node that has no need of it.
    from latentflow.envs.pusht import N_ACTIONS
    from latentflow.envs.pusht_pixel import (
        PIXEL_CHANNELS,
        PIXEL_RESOLUTION,
        PixelPushTConfig,
    )

    base = PixelPushTConfig().base
    res = int(task.get("resolution", PIXEL_RESOLUTION))
    if res != PIXEL_RESOLUTION:
        raise ValueError(
            f"configs/tasks/pusht_pixel.yaml says resolution {res} and the environment is built at "
            f"{PIXEL_RESOLUTION} (D-4, 'd-4: 64x64 RGB'). The config mirrors the module and the "
            f"module is the source of truth; the two have drifted apart.")
    return TaskDims(
        obs_dim=res * res * int(PIXEL_CHANNELS),
        horizon=int(base.horizon),
        # One action table of `N_ACTIONS` grid cells for the single pusher. NOT `obs_dim + 1`:
        # the action space has nothing to do with the image's width.
        action_sizes=(int(N_ACTIONS),),
        # D-58: `x_T` is PushT-2's state -- block x, y, cos, sin, vx, vy, omega, then the pusher's
        # position -- `observe()`'s `7 + 2N` floats, so 9 with one pusher. Derived from
        # `n_pushers` rather than written as 9, because a second pusher would silently make the
        # decoder predict the wrong width.
        measure_dim=7 + 2 * int(base.n_pushers),
    )


_RESOLVERS = {
    "grn500": _grn500,
    "pusht_pixel": _pusht_pixel,
}


def task_dims(cfg: dict) -> TaskDims:
    """`(obs_dim, horizon, action_sizes, measure_dim)` for the task named in `cfg`.

    Raises for a task with no run path, rather than guessing a shape: a wrong `obs_dim` builds a
    model that trains, converges and means nothing.
    """
    task = cfg.get("task", {}) or {}
    name = task.get("name")
    if name not in _RESOLVERS:
        raise NotImplementedError(
            f"task {name!r} has no world-model shapes here. `latentflow/utils/task_dims.py` knows "
            f"{sorted(_RESOLVERS)}; add a resolver rather than letting `run.py` guess, because a "
            f"wrong obs_dim builds a model that trains and converges and means nothing.")
    return _RESOLVERS[name](task)

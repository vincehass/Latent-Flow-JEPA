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

__all__ = ["TaskDims", "check_agent_count", "task_dims"]


def check_agent_count(n_agents: int, action_sizes: tuple[int, ...], where: str) -> int:
    """Refuse a planner config whose agent count disagrees with its per-agent action sizes.

    Four planner configs carry `n_agents` as a field (`CEMConfig`, `ShootingConfig`,
    `HWMPlanConfig`, `MPPIConfig`); only `PlannerConfig` derives it as `len(action_sizes)`. The
    field defaults to 1, so a config built with Maze2D-2's `action_sizes=(5, 5)` and no `n_agents`
    plans for **one** agent and says nothing -- which is how `baseline_plan_fn` came to build every
    baseline single-agent whatever the task, with `"n_agents": 1` written into the CEM branch as a
    literal. PLDM's MPPI happened to fail loudly on it (an IndexError two frames down); the other
    three would have returned a one-column plan that `evaluate_maze` then refuses, or worse, a
    number.

    A single size with several agents stays legal, because `MPPIPlanner` deliberately cycles
    `action_sizes` to fill `n_agents` -- `(5,)` with `n_agents=2` means two agents of five actions
    each. What is refused is the case that cannot be an abbreviation: several sizes given, and a
    different number of agents claimed.
    """
    n_agents, sizes = int(n_agents), tuple(int(a) for a in action_sizes)
    if len(sizes) > 1 and n_agents != len(sizes):
        raise ValueError(
            f"{where}: n_agents={n_agents} but action_sizes has {len(sizes)} entries ({sizes}). "
            f"One size per agent, or one size for all of them; {len(sizes)} sizes cannot describe "
            f"{n_agents} agent(s). Take both from latentflow/utils/task_dims.py::task_dims.")
    return n_agents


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


def _pusht2(task: dict) -> TaskDims:
    """PushT-2's widths: the state-based two-pusher task, `tab:twoagent`'s second group.

    Unlike pixel Push-T, the observation **is** the measurement here -- `PushTState.observe()`
    returns the `7 + 2N` floats D-58 calls the state, and there is no image in front of it -- so
    `measure_dim` stays `None` and the decoder's output width is `obs_dim`, as on GRN-500 and
    Maze2D-N. Setting it to the same `7 + 2N` instead would be the same number arrived at twice,
    and `WorldModel.x_dim` would stop being a single source for it.
    """
    import numpy as np

    from latentflow.envs.pusht import HORIZON, N_ACTIONS, N_PUSHERS, PushTState

    n_pushers = int(task.get("n_pushers", N_PUSHERS))
    if n_pushers < 1:
        raise ValueError(f"pusht2 needs at least one pusher, got {n_pushers}")
    horizon = int(task.get("horizon", HORIZON))
    if horizon != HORIZON:
        raise ValueError(
            f"configs/tasks/pusht2.yaml says horizon {horizon} and the environment is built at "
            f"{HORIZON} (D-27's calibrated step budget). The config mirrors the module and the "
            f"module is the source of truth; the two have drifted apart.")
    # Asked of the environment rather than computed, so a change to `observe()`'s layout is a test
    # failure here and not a silently mis-sized decoder. This read `PushTConfig(...).n_pushers * 2
    # + 7` until instruction 038 §3: that asked the config for the pusher count and then *computed*
    # the width, so the comment stated a property the code did not have -- a twelfth float in
    # `observe()` left 63 tests passing. The width now comes from `len(observe())` on a real state,
    # which is what makes the comment true.
    probe = PushTState(block_pose=np.zeros(3), block_vel=np.zeros(3),
                       pusher_pos=np.zeros((n_pushers, 2)),
                       pusher_vel=np.zeros((n_pushers, 2)), steps=0)
    width = len(probe.observe())
    return TaskDims(
        obs_dim=width,
        horizon=horizon,
        # One 25-cell grid per pusher. This is the second task with more than one agent; the first,
        # Maze2D-N, is what made `action_sizes` a tuple at all.
        action_sizes=(int(N_ACTIONS),) * n_pushers,
        measure_dim=None,
    )


def _maze2d(task: dict) -> TaskDims:
    # Imported here rather than at module scope for the same reason `_pusht_pixel` is: a GRN-500
    # node should not import another task's environment to learn its own widths.
    from latentflow.envs.maze2d import HORIZON, N_ACTIONS

    if "n_agents" not in task:
        raise ValueError(
            "a maze2d task config must declare `n_agents`: every width here is a multiple of it, "
            "so there is no default that is right for more than one N. configs/tasks/maze2d.yaml "
            "sets 2 for `tab:twoagent`; E6 overrides it per run.")
    n_agents = int(task["n_agents"])
    if n_agents < 1:
        raise ValueError(f"maze2d needs at least one agent, got {n_agents}")
    horizon = int(task.get("horizon", HORIZON))
    if horizon != HORIZON:
        raise ValueError(
            f"configs/tasks/maze2d.yaml says horizon {horizon} and the environment is built at "
            f"{HORIZON} (`app:tasks`'s stated constant). The config mirrors the module and the "
            f"module is the source of truth; the two have drifted apart.")
    return TaskDims(
        # 4 floats an agent -- position x, y then velocity x, y -- which is what
        # `latentflow.data.maze.MazeEndPointDataset` asserts `o_0` is (`4 x n_agents`). NOT
        # `2 * n_agents`: the velocity is part of the state the predictor is given.
        obs_dim=4 * n_agents,
        horizon=horizon,
        # One action table PER AGENT, each of the 5 moves (no-op, N, S, E, W). This is the first
        # task with more than one agent, so it is the first `action_sizes` of length > 1, which is
        # what `WorldModelConfig.n_agents` reads to size the plan embedding.
        action_sizes=(int(N_ACTIONS),) * n_agents,
        # `x_T` is `o_T`: `MazeEndPointDataset.batch` sets `xT=self.oT[idx]`, so the decoder's
        # output width is already `obs_dim` and `measure_dim` stays unset, as on GRN-500.
        #
        # The task's reward, `envs.maze2d.log_reward`, reads the POSITION half only -- 2 of each
        # agent's 4 floats. `latentflow/data/maze.py` keeps `goals` as a separate `2N` array for
        # that reason, which settles the DATASET: the decoder target is the whole observation and
        # the goal is not folded into `x_T`.
        #
        # It does not settle `x*`, and an earlier version of this comment wrongly said it did.
        # `R_hat = exp(-||D z_T - x*||^2)` needs `x*` at the decoder's width, `4N`; a goal is `2N`;
        # so the velocity half of `x*` has no stated value and IS inside the norm. Zeros there
        # ("at rest on the goal") ask for something the task does not score -- `success()` reads
        # positions only, so an agent arriving on its goal still moving is a success the reward
        # marks down. Measured on the shipped Maze2D-2 shards that half is 0.39% of the norm on
        # average but **7.2%** among end-points with every agent inside tolerance, i.e. exactly
        # where a planner is choosing between near-successful plans. That is the second half of
        # ESC-019, and it is this task's problem too, not pixel Push-T's alone -- which is why
        # this resolver gives the WIDTHS and no `x*`: building one is phase 2's job and phase 2 is
        # blocked on that escalation.
        measure_dim=None,
    )


_RESOLVERS = {
    "grn500": _grn500,
    "pusht_pixel": _pusht_pixel,
    "maze2d": _maze2d,
    "pusht2": _pusht2,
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

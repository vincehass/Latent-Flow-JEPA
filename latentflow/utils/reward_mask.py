"""Which slots of `x*` the model reward scores, per task (D-73).

`R̂ = exp(-‖D ẑ_T − x*‖²)` runs over the whole measurement vector, and on two of the paper's
tasks that vector holds more than the task scores:

* pixel Push-T measures `x` in PushT-2's **9-float state** (D-58: block x, y, cos θ, sin θ, vx,
  vy, ω, then the pusher's x, y) while `PushT2.log_reward` is `-‖block_pose[:2] − goal‖²` -- two
  of the nine;
* Maze2D-N observes `[positions (2N), velocities (2N)]` -- `MazeState.flat()` -- while
  `maze2d.log_reward` reads
  `state.pos` -- the first half.

Writing zeros into the unscored slots is **not** neutral: it asks the planner to bring the block
to rest at a particular angle, or the agents to arrive stationary, neither of which the task
scores. The model reward would then differ from the true reward by construction, and E9's
`prop:cem` gap would be measuring partly that rather than approximation error. ORCHESTRATOR
instruction 034 §4 rules the mask, as D-73.

**Every mask here is read off the environment's own reward function, never assumed from another
task's.** `tests/test_reward_mask.py` checks each one numerically against that reward, so a mask
that drifts from the function it mirrors fails rather than quietly scoring something else.

GRN-500 and GRN-500-2A are deliberately absent: their reward reads the whole profile, and
`make_grn_target` draws one target per run, so they are outside ESC-019 and keep an unmasked
reward. `reward_slots` returns `None` for them, and `None` means "all of it" rather than "none of
it" -- the two are opposite and the caller must not have to guess, so `apply_reward_mask` treats
`None` as the identity.
"""
from __future__ import annotations

import numpy as np

__all__ = ["apply_reward_mask", "mask_vector", "reward_slots"]


def reward_slots(task: dict) -> tuple[int, ...] | None:
    """The indices of `x*` a task's reward reads, or `None` when it reads all of them.

    `task` is the resolved `task` block of a config, as `latentflow/utils/task_dims.py` takes it.
    """
    name = str(task.get("name", "")).strip()
    if name == "pusht_pixel":
        # `latentflow/envs/pusht.py::PushT2.log_reward` is
        # `-sum((state.block_pose[:2] - goal) ** 2)`, and `observe()` lays the state out as
        # "block x, y, cos t, sin t, vx, vy, omega, then pusher positions". So the two slots the
        # reward reads are the first two, whatever `n_pushers` is -- the pushers are appended
        # after the block's seven, so they never shift the block's x and y.
        return (0, 1)
    if name == "maze2d":
        # `MazeState.flat()` is `concatenate([pos.reshape(-1), vel.reshape(-1)])` and
        # `log_reward(state, goals)` is `-sum((state.pos - goals) ** 2)`: the position half.
        n_agents = task.get("n_agents")
        if n_agents is None:
            raise ValueError(
                "maze2d's reward mask is the position half of its observation, which is 2N wide, "
                "so it needs n_agents; the task block has none. It is set by "
                "configs/tasks/maze2d.yaml and by the --n-agents override.")
        return tuple(range(2 * int(n_agents)))
    if name == "pusht2":
        # `PushT2.log_reward(state, goal)` is `-sum((state.block_pose[:2] - goal)**2)` and
        # `PushTState.observe()` is `[x, y, cos t, sin t, vx, vy, omega, pushers...]`, so the task
        # scores the first two of `7 + 2N` and nothing else. The pushers' own positions are NOT
        # scored: where a pusher ends up is a means, and zeros there would ask both pushers to
        # finish at the origin, which `success()` does not score.
        return (0, 1)
    if name in ("grn500", "grn500_2a"):
        # The reward reads the whole expression profile, and `make_grn_target` draws one target
        # per run, so this task is outside ESC-019 altogether.
        return None
    raise ValueError(
        f"task {name!r} has no reward mask recorded. A mask is read off a task's own reward "
        f"function (D-73) and cannot be guessed from another task's: add it here beside the "
        f"line of that function it mirrors, or return None if the reward reads the whole "
        f"measurement vector.")


def mask_vector(slots: tuple[int, ...] | None, width: int) -> np.ndarray | None:
    """`slots` as a 0/1 vector of length `width`, or `None` for an unmasked reward."""
    if slots is None:
        return None
    width = int(width)
    bad = [s for s in slots if not 0 <= int(s) < width]
    if bad:
        raise ValueError(
            f"reward slots {bad} fall outside a measurement vector of width {width}. The mask "
            f"and the measurement width come from different resolvers "
            f"(latentflow/utils/reward_mask.py and latentflow/utils/task_dims.py); if they "
            f"disagree, one of them is describing a different task.")
    out = np.zeros(width, dtype=np.float32)
    out[[int(s) for s in slots]] = 1.0
    return out


def apply_reward_mask(error: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """`error * mask` along the last axis; `mask=None` is the identity, not a zero."""
    return error if mask is None else error * mask

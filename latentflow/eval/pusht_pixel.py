"""Pixel Push-T test episodes and their evaluation (item M4.1), shaped like `episodes.py`'s GRN half.

`app:common` fixes the protocol: "100 test episodes per seed", drawn from `eval_seed`, the same list
for every method and every training seed. Here an episode is a start state, a goal, and the noise
draw its execution uses; the plan is executed in the **true** simulator and success is the
simulator's own `success`, so nothing in this module depends on how ESC-017 item 1 is ruled -- the
measurement question is about what the model's reward reads, not about what the table counts.

Two things are deliberately per-episode rather than per-method.

* **The execution noise.** `exec_rng` is a function of `(eval_seed, index)`, so two methods meet the
  same noise on the same episode and `tab:robust`'s rows are paired, which is what `app:common`'s
  paired comparison needs. At sigma = 0.5 the noise is a large part of the outcome and unpaired
  rows would mostly be measuring it.
* **The start state and goal.** `PixelPushT.sample_episode` is PushT-2's own sampler, so the two
  tasks share a start distribution and a PushT-2-to-pixel comparison is at least about the same
  episodes -- though DEV-013 is why no sentence may read the gap between them as the cost of pixel
  observations.

`evaluate_pusht_pixel` returns everything per episode and not only the aggregates, for the reason
`evaluate_grn` does: a later ruling on what to report can be applied to runs that have already
happened rather than needing the rollouts again.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..envs.pusht import PushTState
from ..envs.pusht_pixel import PixelPushT
from ..utils.seed import make_rng
from .metrics import success_rate

N_EPISODES = 100                 # app:common: "100 test episodes per seed"


@dataclass
class PixelPushTEpisode:
    """One test episode: where the block and pusher start, where the block must go, and the seed."""

    index: int
    state: PushTState
    goal: np.ndarray
    eval_seed: int

    def exec_rng(self, tag: str = "exec") -> np.random.Generator:
        """The noise draw for executing a plan here: a function of the episode, not the method."""
        return make_rng(self.eval_seed, tag, self.index)

    def observation(self, env: PixelPushT) -> np.ndarray:
        """`o_0`, the 64x64x3 start frame. Rendered on demand: 100 episodes is 1.2 MB either way,
        and holding it would make an episode list depend on the resolution it was built at."""
        return env.render(self.state)


def make_pusht_pixel_episodes(env: PixelPushT, eval_seed: int,
                              n_episodes: int = N_EPISODES) -> list[PixelPushTEpisode]:
    """The `n_episodes` test episodes, a function of `(env's start distribution, eval_seed)` only.

    Episode `i` is seeded from `(eval_seed, "pusht-pixel-episode", i)` **independently of
    `n_episodes`**, exactly as `make_grn_episodes` does, so a 20-episode smoke is the first 20 of
    the 100 the protocol asks for and a smoke result is a prefix of the real one rather than a
    different sample.
    """
    out = []
    for i in range(int(n_episodes)):
        state, goal = env.sample_episode(make_rng(eval_seed, "pusht-pixel-episode", i))
        out.append(PixelPushTEpisode(index=i, state=state,
                                     goal=np.asarray(goal, dtype=float), eval_seed=eval_seed))
    return out


PLAN_KINDS = ("grid", "continuous")


def evaluate_pusht_pixel(episodes: list[PixelPushTEpisode],
                         plan_fn: Callable[[PixelPushTEpisode], np.ndarray],
                         env: PixelPushT, plan_kind: str | None = None) -> dict:
    """Score one method by executing its plans in the true simulator under the episode's own noise.

    `plan_fn(episode)` sees the episode and returns a `(T, 1, 2)` continuous plan or a `(T, 1)` plan
    of 5x5 grid indices; both are accepted because the methods differ there -- the GFlowNet searches
    the grid and CEM and MPPI search the box -- and converting here rather than in each planner
    keeps the conversion in one place. The action the simulator receives is recorded either way.

    **`plan_kind` says which, and a caller should pass it.** Left `None`, the kind is inferred from
    the array's shape, and that inference has a blind spot: a `(T, 2)` array of *grid indices* --
    two agents, one index each -- is indistinguishable from a one-agent continuous plan and would be
    executed as raw commands in the box (VERIFY report 042 note 4). D-58 keeps this task at one
    pusher so the ambiguous shape is unreachable today, but an inference that is only safe because
    of an unrelated ruling is not a safe inference. Passing the kind makes it unreachable by
    construction.

    The no-op row is computed as well: a plan of zero commands, which is what "do nothing" means
    here. On GRN-500 the equivalent reference turned out to beat every planner (ESC-014), so it is
    measured from the start on this task rather than added after a surprise.
    """
    from ..envs.pusht import grid_action

    out: dict[str, list] = {"plans": [], "success": [], "log_reward": [], "reward": [],
                            "final_block_pose": [], "clipped_fraction": [],
                            "success_noop": [], "log_reward_noop": []}
    horizon = int(env.cfg.base.horizon)
    kind = plan_kind
    if kind is not None and kind not in PLAN_KINDS:
        raise ValueError(f"plan_kind {kind!r} is not one of {PLAN_KINDS} or None")
    for ep in episodes:
        raw = np.asarray(plan_fn(ep))
        if kind == "grid":
            if raw.ndim != 2:
                raise ValueError(
                    f"episode {ep.index}: plan_kind='grid' expects (T, n_agents) indices, got "
                    f"shape {raw.shape}")
            plan = np.stack([[grid_action(int(a)) for a in row] for row in raw])
        elif kind == "continuous":
            plan = raw[:, None, :] if raw.ndim == 2 else raw
        elif raw.ndim == 2 and raw.shape[-1] != 2:               # (T, n_agents) grid indices
            plan = np.stack([[grid_action(int(a)) for a in row] for row in raw])
        elif raw.ndim == 2 and raw.shape[-1] == 2:               # (T, 2) -> one agent
            plan = raw[:, None, :]
        else:
            plan = raw
        plan = np.asarray(plan, dtype=float).reshape(-1, 1, 2)
        if plan.shape[0] != horizon:
            raise ValueError(
                f"episode {ep.index}: the plan has {plan.shape[0]} sub-actions, not the task's "
                f"{horizon}; a short plan would be scored against a full-horizon reference")
        end, trace = env.rollout(ep.state, plan, rng=ep.exec_rng("exec"))
        out["plans"].append(plan.reshape(-1))
        out["success"].append(bool(env.success(end, ep.goal)))
        out["log_reward"].append(float(env.log_reward(end, ep.goal)))
        out["reward"].append(float(env.reward(end, ep.goal)))
        out["final_block_pose"].append(np.asarray(end.block_pose, dtype=float))
        out["clipped_fraction"].append(float(trace.get("clipped_fraction", 0.0)))
        # "do nothing", under the SAME noise draw tag as the plan it is the reference for, so the
        # two differ by the plan alone.
        noop, _ = env.rollout(ep.state, np.zeros((horizon, 1, 2)), rng=ep.exec_rng("exec"))
        out["success_noop"].append(bool(env.success(noop, ep.goal)))
        out["log_reward_noop"].append(float(env.log_reward(noop, ep.goal)))
    return {k: np.asarray(v) for k, v in out.items()}


def pusht_pixel_metrics(outcome: dict, suffix: str = "") -> dict:
    """One seed's scalar metrics, with the column suffix `tab:robust` files them under.

    `suffix` is what makes one record hold a whole row: the table's twelve columns are
    `success_rate_sigma0.0 ... success_rate_demos500`, so a run evaluates its conditions and names
    each one here rather than writing twelve records. An empty suffix is the bare metric, which is
    what a single-condition smoke writes.
    """
    s = str(suffix)
    n = len(outcome["success"])
    if not n:
        raise ValueError("no episodes to summarise")
    return {
        f"success_rate{s}": success_rate(outcome["success"]),
        f"log_reward_mean{s}": float(np.mean(outcome["log_reward"])),
        f"reward_mean{s}": float(np.mean(outcome["reward"])),
        f"clipped_fraction_mean{s}": float(np.mean(outcome["clipped_fraction"])),
        # The reference every cell has to beat, carried beside it rather than in another file.
        f"success_rate_noop{s}": success_rate(outcome["success_noop"]),
        f"log_reward_mean_noop{s}": float(np.mean(outcome["log_reward_noop"])),
        f"n_episodes{s}": float(n),
    }

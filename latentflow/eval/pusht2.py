"""Test episodes and scoring for PushT-2 (M3.1, `tab:twoagent`'s second task group).

Built to the same shape as `latentflow/eval/maze2d.py` and `latentflow/eval/pusht_pixel.py`, so the
three tasks of `tab:twoagent` and `tab:robust` are scored the same way. One difference from
Maze2D-N matters enough to state first.

**The dynamics here are deterministic; only the observation is noisy.** `Maze.rollout` draws
velocity noise per step, which is why `MazeEpisode.exec_rng` exists and why `evaluate_maze` argues
at length that every method must see the same draw. `PushT2.rollout` takes no generator at all --
MuJoCo integrates the same plan to the same end state every time. The only stochastic thing on this
task is `PushTState.observe(rng, sigma)`, D-40's `N(0, 0.01 I)` read as a standard deviation. So

* a plan's **outcome** is a function of the plan alone, and pairing across methods is automatic
  rather than arranged;
* what each method **sees** is a noisy observation, and that draw still belongs to the episode --
  `o_0` is drawn once, from the episode's own stream, so two methods plan from the identical
  noisy observation and a difference between them is not a difference between noise draws;
* the reward is computed on the **true** end state, never on a noisy observation of it. Scoring the
  observation would add measurement noise to the metric itself, and `success()` is defined on the
  state.

**`R*` is not computed here.** `app:metrics` defines it as "the best-known reward: the maximum over
all methods of a 10x-budget search", which is a quantity over the whole table and not over one run,
so `tab:twoagent`'s optimality-gap column is assembled after the runs, from them. The reference
plan in `envs.pusht` is a data-coverage device and a calibration probe, as its own docstring says,
and is deliberately not treated as an oracle here.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..envs.pusht import N_ACTIONS, PushT2, PushTConfig, PushTState
from ..utils.seed import make_rng
from .metrics import (
    N_CANDIDATES_FROM_Q,
    N_CANDIDATES_UNIFORM,
    N_OPPONENTS,
    nashconv,
    nashconv_metrics,
)

N_EPISODES = 100                 # app:common: "100 test episodes per seed"
EPISODE_TAG = "pusht2-episode"
OBS_TAG = "obs"


@dataclass
class PushT2Episode:
    """One test episode: where the block and pushers start, where the block must end, the seed."""

    index: int
    state: PushTState
    goal: np.ndarray
    eval_seed: int
    sigma: float = 0.0

    def exec_rng(self, tag: str = OBS_TAG) -> np.random.Generator:
        """This episode's own stream. Unlike Maze2D-N's it drives the OBSERVATION noise, not the
        dynamics, because `PushT2.rollout` takes no generator; the name is kept so that the three
        evaluation modules present one interface to the run path."""
        return make_rng(self.eval_seed, tag, self.index)

    @property
    def o_0(self) -> np.ndarray:
        """What a planner sees at `t = 0`: the start state observed under this episode's own noise.

        Drawn from `exec_rng(OBS_TAG)` and not from a fresh generator, so every method plans from
        the IDENTICAL noisy observation of this episode. A per-method draw would make two methods'
        plans differ partly because they were shown different numbers, which is the one difference
        `tab:twoagent` must not contain. Recomputed on each access rather than stored, and
        reproducible for that reason.
        """
        return self.state.observe(self.exec_rng(OBS_TAG), self.sigma)

    @property
    def n_agents(self) -> int:
        return int(np.asarray(self.state.pusher_pos).shape[0])

    # The planner layer reads `.goal` on pixel Push-T and `.goals` on Maze2D-N;
    # `planners.interface.episode_goal_vector` accepts either. `goal` is the right name here: there
    # is ONE goal, the block's, and the pushers have none.
    @property
    def goals(self) -> np.ndarray:
        return np.asarray(self.goal, dtype=float)


def pusht2_config_from(task: dict) -> PushTConfig:
    """The `PushTConfig` a `configs/tasks/pusht2.yaml` task block describes.

    Same contract as `latentflow/eval/maze2d.py::maze_config_from`: this is the one place the run
    path builds the object, so the YAML's values are the ones scored, and a mirrored number that
    has drifted from its module is refused rather than quietly used. A config that disagrees with
    the environment scores against constants the environment was never calibrated at, and D-27's
    whole point is that "one pusher cannot succeed" is a consequence of those constants.
    """
    from ..envs.pusht import HORIZON, N_PUSHERS

    n_pushers = int(task.get("n_pushers", N_PUSHERS))
    horizon = int(task.get("horizon", HORIZON))
    if horizon != HORIZON:
        raise ValueError(
            f"configs/tasks/pusht2.yaml says horizon {horizon} and latentflow.envs.pusht is built "
            f"at {HORIZON}, which D-27 calibrated. Changing the step budget changes whether one "
            f"pusher can succeed, which is the task's defining property: that is E-5, not a config "
            f"change.")
    cfg = PushTConfig(n_pushers=n_pushers, horizon=horizon)
    for key, got in (("success_radius", task.get("success_radius")),
                     ("goal_min", task.get("goal_min")), ("goal_max", task.get("goal_max"))):
        if got is not None and float(got) != float(getattr(cfg, key)):
            raise ValueError(
                f"configs/tasks/pusht2.yaml says {key}={got} and latentflow.envs.pusht's default "
                f"is {getattr(cfg, key)}. Both were calibrated together (D-27); overriding one "
                f"alone scores against a task the environment was not characterised at.")
    return cfg


def make_pusht2_episodes(env: PushT2, eval_seed: int,
                         n_episodes: int = N_EPISODES) -> list[PushT2Episode]:
    """`n_episodes` test episodes, nested so a smoke's 20 are the protocol's first 20.

    `make_rng(eval_seed, EPISODE_TAG, i)` per episode, as `make_grn_episodes`,
    `make_pusht_pixel_episodes` and `make_maze_episodes` all are, so a 20-episode smoke is a prefix
    of the 100 rather than a different sample of 20.
    """
    out = []
    for i in range(int(n_episodes)):
        state, goal = env.sample_episode(make_rng(eval_seed, EPISODE_TAG, i))
        out.append(PushT2Episode(index=i, state=state,
                                 goal=np.asarray(goal, dtype=float), eval_seed=eval_seed,
                                 sigma=float(env.cfg.sigma)))
    return out


def evaluate_pusht2(episodes: list[PushT2Episode],
                    plan_fn: Callable[[PushT2Episode], np.ndarray],
                    env: PushT2) -> dict:
    """Score one method by executing its plans in the true simulator.

    `plan_fn(episode)` returns a `(horizon, n_pushers)` array of grid indices. A plan of the wrong
    shape is refused rather than padded: a short plan scored against a full-budget reference would
    read as a worse planner instead of as a bug.
    """
    out: dict[str, list] = {"success": [], "log_reward": [], "reward": [], "plans": [],
                            "final_block_pose": [], "displacement": [],
                            "success_noop": [], "log_reward_noop": [], "displacement_noop": []}
    horizon, n_pushers = int(env.cfg.horizon), int(env.cfg.n_pushers)
    # `grid_index` of the zero action: the 5x5 grid's centre cell, which is "stay put". Taken from
    # the environment rather than written as 12, so a regridding does not silently make the no-op
    # reference a push.
    from ..envs.pusht import grid_index
    noop = np.full((horizon, n_pushers), grid_index(np.zeros(2)), dtype=int)
    for ep in episodes:
        plan = np.asarray(plan_fn(ep))
        if plan.shape != (horizon, n_pushers):
            raise ValueError(
                f"episode {ep.index}: the plan has shape {plan.shape}, not the task's "
                f"({horizon}, {n_pushers}); a plan of the wrong length or pusher count would be "
                f"scored against a full-budget reference and read as a worse planner")
        if plan.min() < 0 or plan.max() >= N_ACTIONS:
            raise ValueError(
                f"episode {ep.index}: the plan leaves the {N_ACTIONS}-cell action table "
                f"({plan.min()}..{plan.max()}). `rollout_discrete` indexes `grid_action` with "
                f"these, so an out-of-range value would raise somewhere less informative.")
        end, _ = env.rollout_discrete(ep.state, plan)
        out["success"].append(bool(env.success(end, ep.goal)))
        out["log_reward"].append(float(env.log_reward(end, ep.goal)))
        out["reward"].append(float(env.reward(end, ep.goal)))
        out["plans"].append(np.asarray(plan, dtype=int).reshape(-1))
        out["final_block_pose"].append(np.asarray(end.block_pose, dtype=float))
        out["displacement"].append(
            float(np.linalg.norm(end.block_pose[:2] - ep.state.block_pose[:2])))
        # "Do nothing", measured from the start for the reason ESC-014 made unavoidable on
        # GRN-500: there the no-op reference beat every planner, and it was found late.
        nend, _ = env.rollout_discrete(ep.state, noop)
        out["success_noop"].append(bool(env.success(nend, ep.goal)))
        out["log_reward_noop"].append(float(env.log_reward(nend, ep.goal)))
        out["displacement_noop"].append(
            float(np.linalg.norm(nend.block_pose[:2] - ep.state.block_pose[:2])))
    return {k: np.asarray(v) for k, v in out.items()}


def pusht2_metrics(outcome: dict, suffix: str = "") -> dict:
    """The names `scripts/make_tables.py` reads, from one `evaluate_pusht2` outcome."""
    def m(key):
        return float(np.mean(outcome[key])) if len(outcome[key]) else float("nan")

    out = {
        "success_rate": m("success"),
        "mean_log_reward": m("log_reward"),
        "mean_reward": m("reward"),
        "median_block_displacement": (float(np.median(outcome["displacement"]))
                                      if len(outcome["displacement"]) else float("nan")),
        "fraction_block_moved": (float(np.mean(np.asarray(outcome["displacement"]) > 1e-6))
                                 if len(outcome["displacement"]) else float("nan")),
        "success_rate_noop": m("success_noop"),
        "mean_log_reward_noop": m("log_reward_noop"),
        "n_episodes": len(outcome["success"]),
    }
    return {f"{k}{suffix}": v for k, v in out.items()}


def pusht2_nashconv(episode: PushT2Episode,
                    plan_fn: Callable[[PushT2Episode], np.ndarray],
                    env: PushT2, rng: np.random.Generator,
                    n_opponents: int = N_OPPONENTS,
                    n_from_q: int = N_CANDIDATES_FROM_Q,
                    n_uniform: int = N_CANDIDATES_UNIFORM) -> dict:
    """`tab:twoagent`'s NashConv column for ONE episode of PushT-2.

    The four task-specific pieces, as on Maze2D-N
    (`latentflow/eval/maze2d.py::maze_nashconv`), and the same three choices for the same reasons:
    `q` is what the method's own `plan_fn` induces, `q^i` is drawn fresh rather than sliced out of
    the opponent sample, and the reward is the true simulator's.

    **The fourth differs, and it makes this cheaper and exact.** On Maze2D-N every candidate had to
    be rolled out under the episode's own noise so that a gain was not a noise difference. Here
    `PushT2.rollout` is deterministic, so a candidate's reward is a function of the joint plan
    alone -- the pairing is a property of the simulator rather than something this function
    arranges, and the 64-opponent sample mean is the only Monte-Carlo left in the estimator.
    """
    n_agents = int(env.cfg.n_pushers)

    def _draw_joint(n: int) -> np.ndarray:
        return np.stack([np.asarray(plan_fn(episode), dtype=int) for _ in range(int(n))])

    def _uniform_own(n: int) -> np.ndarray:
        return rng.integers(0, N_ACTIONS, size=(int(n), int(env.cfg.horizon)))

    def true_reward(joint_plans) -> np.ndarray:
        out = []
        for plan in np.asarray(joint_plans, dtype=int):
            end, _ = env.rollout_discrete(episode.state, plan)
            out.append(env.reward(end, episode.goal))
        return np.asarray(out, dtype=float)

    opponents = _draw_joint(n_opponents)
    baseline = float(true_reward(opponents).mean())
    candidates = [np.concatenate([_draw_joint(n_from_q)[:, :, i], _uniform_own(n_uniform)], axis=0)
                  for i in range(n_agents)]
    out = nashconv(n_agents, candidates, opponents, true_reward, baseline)
    out["baseline_reward"] = baseline
    out["n_opponents"], out["n_candidates"] = int(n_opponents), int(n_from_q + n_uniform)
    out["opponent_plan_spread"] = float(
        np.mean([len(np.unique(opponents[:, :, i], axis=0)) for i in range(n_agents)]))
    return out


__all__ = [
    "EPISODE_TAG",
    "N_EPISODES",
    "OBS_TAG",
    "PushT2Episode",
    "evaluate_pusht2",
    "make_pusht2_episodes",
    "nashconv_metrics",
    "pusht2_config_from",
    "pusht2_metrics",
    "pusht2_nashconv",
]

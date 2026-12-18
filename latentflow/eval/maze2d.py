"""Test episodes and scoring for Maze2D-N (M3.1, instruction 020 item 5).

`scripts/make_tables.py` names the gap this fills twice, in `METRIC_SOURCES`:
`"success_rate_agent": "M3.1 (envs.maze2d.per_agent_success exists; run.py does not record it)"`
and the same for `"nashconv"`. The environment, the per-agent flag and NashConv were all built in
M2.4 and instruction 012; what was missing is the piece between them — the 100 test episodes, the
execution loop that scores a method's plans under the episode's own noise, and the metric names the
table reads. This is that piece, built to the same shape as `latentflow/eval/pusht_pixel.py` so the
two tasks are scored the same way.

**The noise draw belongs to the episode, not to the method.** `MazeEpisode.exec_rng` is a function
of `(eval_seed, tag, index)` alone, so every method's rollout of episode `i` sees the *same* velocity
noise and the same collision geometry. Without that the protocol's paired comparison over seeds
would be comparing methods across different noise, and a difference between two columns could be a
difference between two noise draws. The no-op reference below is drawn under the **same** tag as the
plan it is a reference for, so the two differ by the plan alone.

**The joint rate is never dropped.** D-41 / DEV-007 (ESC-007, instruction 012) adds `SR_agent`
*beside* the pre-registered joint SR, because the joint rate is `p^N` and reads 0.000 by N = 4 at
the answered constants. Both are returned here, and so is a third number that is measured rather
than reported: the per-agent rate with a collided episode scoring 0 for all of its agents. D-41's
own row says that gap "has to be known rather than guessed before the paper prints either" — it is
0.149 against 0.066 at N = 8 — so it is computed every time rather than on request.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..envs.maze2d import (
    GOAL_TOLERANCE,
    HORIZON,
    N_ACTIONS,
    Maze,
    MazeConfig,
    MazeState,
    log_reward,
    per_agent_success,
    reward,
    rollout,
    sample_episode,
    success,
)
from ..utils.seed import make_rng
from .metrics import N_CANDIDATES_FROM_Q, N_CANDIDATES_UNIFORM, N_OPPONENTS, nashconv

N_EPISODES = 100                 # app:common: "100 test episodes per seed"
EPISODE_TAG = "maze2d-episode"


@dataclass
class MazeEpisode:
    """One test episode: where the agents start, where each must end, and the seed."""

    index: int
    state: MazeState
    goals: np.ndarray
    eval_seed: int

    def exec_rng(self, tag: str = "exec") -> np.random.Generator:
        """The noise draw for executing a plan here: a function of the episode, not the method."""
        return make_rng(self.eval_seed, tag, self.index)

    @property
    def o_0(self) -> np.ndarray:
        """The observation every plan builder reads, built by `MazeState.flat()`.

        Phase 2's planners read `episode.o_0` -- GRN-500's episodes carry it as a field and pixel
        Push-T's run path adapts to it. Here it is `self.state.flat()`, the SAME function
        `scripts/gen_maze_data.py` writes each training `o_0` with, which is the point of taking it
        from the state rather than assembling `[pos, vel]` in the run path: the encoder would
        otherwise be shown evaluation observations built by a second concatenation that could order
        or scale them differently from the ones it trained on, and the only symptom would be a bad
        success rate.
        """
        return self.state.flat()

    @property
    def n_agents(self) -> int:
        return int(np.asarray(self.goals).shape[0])


def maze_config_from(task: dict) -> MazeConfig:
    """The `MazeConfig` a `configs/tasks/maze2d.yaml` task block describes.

    `configs/tasks/maze2d.yaml` says every number in it "mirrors a module" and names the module.
    Two of the three mirrored numbers already reach code -- `n_agents` and `n_train_episodes` /
    `n_val_episodes` through `scripts/run.py::load_maze_splits`, `horizon` through
    `latentflow.utils.task_dims._maze2d`, which refuses a value that has drifted. `goal_tolerance`
    reached nothing: `success()` and `per_agent_success()` are called with `cfg.goal_tolerance`
    everywhere, but `cfg` is a `MazeConfig` built from its own dataclass defaults, so editing the
    YAML changed no measurement. A config key that silently does nothing is worse than an absent
    one, because it reads as a knob.

    This is the one place the run path builds the object, so the YAML's value is the one scored.
    Anything the config does not set keeps the module's default, which is also what the config
    claims to be mirroring; a mirrored value that has drifted from its module is refused here
    rather than quietly used, for the reason the config file gives -- a config that disagrees with
    the environment scores against a tolerance the environment was never characterised at.
    """
    if "n_agents" not in task:
        raise ValueError(
            "a maze2d task block must declare `n_agents`; see latentflow.utils.task_dims._maze2d, "
            "which refuses the same omission for the same reason.")
    horizon = int(task.get("horizon", HORIZON))
    if horizon != HORIZON:
        raise ValueError(
            f"task.horizon {horizon} is not latentflow.envs.maze2d.HORIZON ({HORIZON}). The "
            f"episode length is pre-registered (app:tasks); changing it is E-5, not a config edit.")
    tolerance = float(task.get("goal_tolerance", GOAL_TOLERANCE))
    if tolerance != GOAL_TOLERANCE:
        raise ValueError(
            f"task.goal_tolerance {tolerance} is not latentflow.envs.maze2d.GOAL_TOLERANCE "
            f"({GOAL_TOLERANCE}, \"within one cell width\"). The success criterion is what SR and "
            f"SR_agent mean; moving it is E-5. Change the module and the config together, with a "
            f"D-row, or not at all.")
    return MazeConfig(n_agents=int(task["n_agents"]), horizon=horizon, goal_tolerance=tolerance)


def make_maze_episodes(maze: Maze, cfg: MazeConfig, eval_seed: int,
                       n_episodes: int = N_EPISODES) -> list[MazeEpisode]:
    """The `n_episodes` test episodes, a function of `(maze, cfg's start rule, eval_seed)` only.

    Episode `i` is seeded from `(eval_seed, "maze2d-episode", i)` **independently of `n_episodes`**,
    as `make_grn_episodes` and `make_pusht_pixel_episodes` both are, so a 20-episode smoke is the
    first 20 of the protocol's 100 rather than a different sample of 20.
    """
    out = []
    for i in range(int(n_episodes)):
        state, goals = sample_episode(maze, make_rng(eval_seed, EPISODE_TAG, i), cfg)
        out.append(MazeEpisode(index=i, state=state,
                               goals=np.asarray(goals, dtype=float), eval_seed=eval_seed))
    return out


def evaluate_maze(episodes: list[MazeEpisode],
                  plan_fn: Callable[[MazeEpisode], np.ndarray],
                  maze: Maze, cfg: MazeConfig) -> dict:
    """Score one method by executing its plans in the true environment under each episode's noise.

    `plan_fn(episode)` returns a `(horizon, n_agents)` array of action indices. A plan of the wrong
    length is refused rather than padded: a short plan scored against a full-horizon reference would
    read as a worse planner instead of a bug.
    """
    out: dict[str, list] = {"success": [], "per_agent": [], "per_agent_gated": [],
                            "collided": [], "log_reward": [], "plans": [],
                            "success_noop": [], "per_agent_noop": [], "log_reward_noop": []}
    horizon, n_agents = int(cfg.horizon), int(cfg.n_agents)
    for ep in episodes:
        plan = np.asarray(plan_fn(ep))
        if plan.shape != (horizon, n_agents):
            raise ValueError(
                f"episode {ep.index}: the plan has shape {plan.shape}, not the task's "
                f"({horizon}, {n_agents}); a plan of the wrong length or agent count would be "
                f"scored against a full-horizon reference and read as a worse planner")
        end, _ = rollout(maze, ep.state, plan, ep.exec_rng("exec"), cfg)
        flags = per_agent_success(end, ep.goals, cfg.goal_tolerance)
        out["success"].append(bool(success(end, ep.goals, cfg.goal_tolerance)))
        out["per_agent"].append(np.asarray(flags, dtype=float))
        # Written out rather than as `flags & ~bool(end.collided)`, which is what
        # `scripts/diagnose_maze_noise.py` uses and which is correct only by an accident of integer
        # representation: `~True` is -2, whose low bit is 0, so the bitwise AND happens to zero a
        # bool array. That is fine in a diagnostic whose numbers are already published; it is not
        # something to put in library code that a paper table reads.
        out["per_agent_gated"].append(
            np.zeros(len(flags), dtype=float) if end.collided
            else np.asarray(flags, dtype=float))
        out["collided"].append(bool(end.collided))
        out["log_reward"].append(float(log_reward(end, ep.goals)))
        out["plans"].append(np.asarray(plan, dtype=int).reshape(-1))
        # "Do nothing", under the SAME noise tag as the plan it is the reference for, so the two
        # differ by the plan alone. Measured from the start because on GRN-500 the equivalent
        # reference beat every planner (ESC-014) and that was found late.
        noop, _ = rollout(maze, ep.state, np.zeros((horizon, n_agents), dtype=int),
                          ep.exec_rng("exec"), cfg)
        out["success_noop"].append(bool(success(noop, ep.goals, cfg.goal_tolerance)))
        out["per_agent_noop"].append(
            np.asarray(per_agent_success(noop, ep.goals, cfg.goal_tolerance), dtype=float))
        out["log_reward_noop"].append(float(log_reward(noop, ep.goals)))
    return {k: np.asarray(v) for k, v in out.items()}


def maze_metrics(outcome: dict, suffix: str = "") -> dict:
    """The names `scripts/make_tables.py` reads, from one `evaluate_maze` outcome.

    `success_rate` is the pre-registered joint event; `success_rate_agent` is D-41's, the mean over
    agents **and** episodes. `success_rate_agent_gated` is the diagnostic D-41's row asks to be
    known: the same mean with a collided episode scoring 0 for every agent.
    """
    def m(key):
        return float(np.mean(outcome[key])) if len(outcome[key]) else float("nan")

    out = {
        "success_rate": m("success"),
        "success_rate_agent": m("per_agent"),
        "success_rate_agent_gated": m("per_agent_gated"),
        "collision_rate": m("collided"),
        "mean_log_reward": m("log_reward"),
        "success_rate_noop": m("success_noop"),
        "success_rate_agent_noop": m("per_agent_noop"),
        "mean_log_reward_noop": m("log_reward_noop"),
        "n_episodes": len(outcome["success"]),
    }
    return {f"{k}{suffix}": v for k, v in out.items()}


# ------------------------------------------------------------------------------------ NashConv
def maze_nashconv(episode: MazeEpisode, plan_fn: Callable[[MazeEpisode], np.ndarray],
                  maze: Maze, cfg: MazeConfig, rng: np.random.Generator,
                  n_opponents: int = N_OPPONENTS,
                  n_from_q: int = N_CANDIDATES_FROM_Q,
                  n_uniform: int = N_CANDIDATES_UNIFORM) -> dict:
    """`tab:twoagent`'s NashConv column for ONE episode of Maze2D-N.

    `latentflow/eval/metrics.py::nashconv_from_samplers` holds the appendix's protocol -- 64
    opponents, 100 from `q^i` and 100 uniform -- and this supplies the four task-specific pieces it
    asks for. Four choices in that, each of which could have gone another way:

    **`q` is whatever the method's own `plan_fn` induces, sampled by calling it.** Not a separate
    "policy" object: LF-GFN's rule S samples, rule B returns the best of K samples, CEM and random
    shooting re-search with their own generator, and each of those IS the distribution the row is
    about. A method whose `plan_fn` is deterministic has a point-mass `q`, and NashConv on a point
    mass is still the question the metric asks -- can agent $i$ improve unilaterally -- but the
    opponent sample is then degenerate, which the record says rather than hides
    (`opponent_plan_spread`).

    **`q^i` is the `i`-th column of fresh joint draws, not of the opponent draws.** Reusing one set
    for both would correlate agent `i`'s candidates with the opponents they are scored against,
    which inflates the best response for a centralised `q` exactly where the metric is meant to
    detect coordination failure. It costs `n_from_q` more planning calls per agent and is the whole
    point of the measurement.

    **The true reward is the TRUE environment under this episode's own noise**, drawn from the same
    `exec_rng("exec")` for every candidate. Paired: every plan here meets the identical velocity
    noise and the identical collision geometry, so a gain is a difference between plans and never
    between noise draws -- the same argument `evaluate_maze` makes, and the same tag, so the
    baseline reward is on one scale with the reward the method actually scored.

    **`reward`, not `log_reward`.** The appendix says "mean reward", and `envs.maze2d.reward` is the
    task's: `exp(-||x_T-x*||^2)`, or $-1$ for a collision (D-25). In log units a collision has no
    value at all and the mean would not exist.
    """
    n_agents = int(cfg.n_agents)

    def _draw_joint(n: int) -> np.ndarray:
        """`n` joint plans from `q`, by calling the method `n` times."""
        return np.stack([np.asarray(plan_fn(episode), dtype=int) for _ in range(int(n))])

    def sample_joint(n, _rng):
        return _draw_joint(n)

    def sample_own(i, n, _rng):
        return _draw_joint(n)[:, :, i]

    def sample_uniform_own(i, n, rng_):
        return rng_.integers(0, N_ACTIONS, size=(int(n), int(cfg.horizon)))

    def true_reward(joint_plans) -> np.ndarray:
        out = []
        for plan in np.asarray(joint_plans, dtype=int):
            end, _ = rollout(maze, episode.state, plan, episode.exec_rng("exec"), cfg)
            out.append(reward(end, episode.goals))
        return np.asarray(out, dtype=float)

    opponents = _draw_joint(n_opponents)
    baseline = float(true_reward(opponents).mean())
    candidates = [np.concatenate([_draw_joint(n_from_q)[:, :, i],
                                  sample_uniform_own(i, n_uniform, rng)], axis=0)
                  for i in range(n_agents)]
    out = nashconv(n_agents, candidates, opponents, true_reward, baseline)
    out["baseline_reward"] = baseline
    out["n_opponents"], out["n_candidates"] = int(n_opponents), int(n_from_q + n_uniform)
    # How much spread `q` actually had. A point-mass planner gives 0.0 here, which is what makes a
    # NashConv of 0 readable: "no unilateral improvement found" against "there was one plan".
    out["opponent_plan_spread"] = float(
        np.mean([len(np.unique(opponents[:, :, i], axis=0)) for i in range(n_agents)]))
    return out


def nashconv_metrics(per_episode: list[dict], suffix: str = "") -> dict:
    """The mean NashConv over episodes, under the name `scripts/make_tables.py` reads."""
    if not per_episode:
        return {}
    out = {
        "nashconv": float(np.mean([r["nashconv"] for r in per_episode])),
        "nashconv_baseline_reward": float(np.mean([r["baseline_reward"] for r in per_episode])),
        "nashconv_opponent_plan_spread": float(
            np.mean([r["opponent_plan_spread"] for r in per_episode])),
        "nashconv_n_episodes": len(per_episode),
    }
    return {f"{k}{suffix}": v for k, v in out.items()}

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


# ------------------------------------------------------------------- E9's mirror-symmetric variant
SYMMETRIC_EPISODE_TAG = "pusht2-symmetric-episode"


def make_pusht2_symmetric_episodes(env: PushT2, eval_seed: int,
                                   n_episodes: int = N_EPISODES) -> list[PushT2Episode]:
    """E9's episode set: start states reflected so the two mirror-image solutions are equally good.

    `app:tasks` describes the variant as "start states reflected so that the two mirror-image
    pushing solutions have equal value", and `PushT2.sample_symmetric_episode` builds one: the
    block on the axis at `theta = 0`, the goal on the axis, the pushers placed symmetrically. The
    whole configuration is then its own image under `mirror_state`, which
    `tests/test_e9_mirror.py` checks rather than assumes.

    **Its own tag**, so the symmetric set and the ordinary one are disjoint even at the same
    `eval_seed`: `tab:twoagent`'s PushT-2 column and E9's are different experiments on the same
    task, and an episode in both would be one the paper reports twice.
    """
    out = []
    for i in range(int(n_episodes)):
        state, goal = env.sample_symmetric_episode(make_rng(eval_seed, SYMMETRIC_EPISODE_TAG, i))
        out.append(PushT2Episode(index=i, state=state,
                                 goal=np.asarray(goal, dtype=float), eval_seed=eval_seed,
                                 sigma=float(env.cfg.sigma)))
    return out


def mirror_grid_plan(plan) -> np.ndarray:
    """The mirror image of a `(T, n_pushers)` GRID plan, in grid indices.

    `latentflow.envs.pusht.mirror_plan` mirrors a *continuous* plan, and the pre-registered action
    space here is the 5x5 grid, so the mirror has to be taken in index space. It is exact rather
    than approximate because the grid's levels are symmetric about 0, so `x -> -x` maps a cell to
    a cell: `tests/test_e9_mirror.py::test_the_grid_is_closed_under_the_mirror` checks all 25.
    Doing it by round-tripping through `grid_index` would be a nearest-cell search that happens to
    be exact, which is a different guarantee and one that would quietly weaken if GRID changed.
    """
    from ..envs.pusht import grid_action, grid_index

    p = np.asarray(plan, dtype=int)
    flat = p.reshape(-1)
    table = np.array([grid_index(np.array([-grid_action(i)[0], grid_action(i)[1]]))
                      for i in range(N_ACTIONS)], dtype=int)
    out = table[flat].reshape(p.shape)
    if out.shape[-1] == 2:
        # The two pushers swap sides as well, exactly as `mirror_plan` does: reflecting the scene
        # exchanges which pusher is on the left.
        out = out[..., ::-1]
    return out


def symmetry_distance(plan) -> float:
    """`app:design`'s "distance of the CEM mean from the symmetry point", for a grid plan.

    **Derived, not chosen.** `prop:cem` states symmetry about a point `c` with `J(c+v) = J(c-v)`,
    and the symmetry points of this task are the plans that are their own mirror image. Mirroring
    is an involution and an isometry on the continuous action space, so for a plan `p` the nearest
    self-mirror plan is the midpoint `(p + M p) / 2`, and therefore

        dist(p, {q : M q = q}) = || p - (p + M p) / 2 || = || p - M p || / 2.

    So the appendix's quantity is half the distance between a plan and its own mirror -- no free
    parameter and no threshold. Measured in the CONTINUOUS action space the grid discretises,
    via `grid_action`, because that is the space `prop:cem` argues in and in which "halfway between
    two mirror-image elites" means anything; a difference in index space would count a one-cell
    step and a four-cell step as equally far apart.

    Returns the root-mean-square over timesteps and pushers, so plans of different horizons are
    comparable. **0.0 means the plan IS its own mirror image** -- the pathology `prop:cem`
    predicts for the CEM mean, not an error.
    """
    from ..envs.pusht import grid_action

    p = np.asarray(plan, dtype=int)
    m = mirror_grid_plan(p)
    pa = np.stack([grid_action(int(i)) for i in p.reshape(-1)]).reshape(*p.shape, 2)
    ma = np.stack([grid_action(int(i)) for i in m.reshape(-1)]).reshape(*p.shape, 2)
    return float(np.sqrt(np.mean(np.sum(((pa - ma) / 2.0) ** 2, axis=-1))))


def model_symmetry_gap(episodes, scorer, rng: np.random.Generator, horizon: int,
                       n_plans: int = 32, n_pushers: int = 2) -> dict:
    """How mirror-symmetric the WORLD MODEL's reward is on E9's symmetric episodes.

    **This is what makes a null result for P7 interpretable, and without it the experiment cannot
    tell its two failure modes apart.** `prop:cem` assumes the objective is mirror-symmetric about
    a point. CEM does not optimise the simulator's reward -- it optimises `log R_hat`, the frozen
    world model's. The *true* reward on these episodes is symmetric to about 5e-7 (build report
    058 §3, measured against MuJoCo), but whether the *learned* reward is symmetric is an
    empirical property of training, not something the task guarantees.

    The true reward's symmetry is a **band, not a constant**, and both halves of this sentence earn
    their place (instruction 038 §2):

        mean ~1e-7 to 4e-6 by episode and draw, max ~1e-4 -- five orders below the learned reward's
        0.77-0.88 on a smoke-budget model.

    The range, because a single "5e-7" gets read as a constant: across VERIFY's two episodes the
    means were 1.4e-7 and 3.7e-6 on the same 40-plan draw, a 26-fold spread. The ratio, because it
    is what carries the argument -- the max of 1.3e-4 read alone looks like a problem instead of
    the headroom it is. The conclusion does not move either way, which is why both are reported.

    `horizon` is **required and has no default.** It used to fall back to
    `len(np.atleast_1d(ep.goal))`, which silently measured the premise on plans as long as the
    goal's width: VERIFY measured 4.58 against 2.17 that way, with nothing in the output saying
    which plan length produced it.

    So if E9 comes back with no SR difference between the two executions, there are two readings:
    CEM's mean execution is not actually harmed here, or the model's reward was not symmetric and
    the mean had no symmetry point to be stuck at. The first is a result about `prop:cem`; the
    second is a result about the world model. This function separates them, and it is cheap --
    `n_plans` scorer calls an episode, no simulator rollouts at all.

    Returns the mean and max of `|log R_hat(p) - log R_hat(M p)|` over sampled plans, beside the
    spread of `log R_hat` itself, because a gap is only small relative to the scale of what is
    being compared.
    """
    gaps, scales = [], []
    for ep in episodes:
        plans = rng.integers(0, N_ACTIONS,
                             size=(int(n_plans), int(horizon), int(n_pushers)))
        mirrored = np.stack([mirror_grid_plan(p) for p in plans])
        a = np.asarray(scorer(ep, plans), dtype=float).reshape(-1)
        b = np.asarray(scorer(ep, mirrored), dtype=float).reshape(-1)
        gaps.append(np.abs(a - b))
        scales.append(np.std(a))
    g = np.concatenate(gaps) if gaps else np.zeros(0)
    return {
        "model_symmetry_gap_mean": float(np.mean(g)) if g.size else float("nan"),
        "model_symmetry_gap_max": float(np.max(g)) if g.size else float("nan"),
        "model_log_reward_sd": float(np.mean(scales)) if scales else float("nan"),
        # The gap as a fraction of the scale of what CEM is ranking. A gap much smaller than the
        # spread means the model's reward IS effectively symmetric and `prop:cem`'s premise holds.
        "model_symmetry_gap_rel": (float(np.mean(g) / np.mean(scales))
                                   if scales and np.mean(scales) > 0 else float("nan")),
    }


def e9_metrics(cem_record: list[dict], suffix: str = "") -> dict:
    """E9's own metrics from the per-episode CEM record: the symmetry distance of the mean.

    Reported for the best-elite arm too, and that is the point of the comparison rather than an
    oversight: `prop:cem` is about where the CEM *mean* sits, which is the same place whichever
    plan is executed. The two arms differ in what they EXECUTE, so a difference in SR beside an
    identical mean-symmetry distance is exactly the shape P7 predicts.
    """
    if not cem_record:
        return {}
    mean_d = [symmetry_distance(r["mean_plan"]) for r in cem_record]
    elite_d = [symmetry_distance(r["best_elite"]) for r in cem_record]
    out = {
        "cem_mean_symmetry_distance": float(np.mean(mean_d)),
        "cem_best_elite_symmetry_distance": float(np.mean(elite_d)),
        "cem_mean_is_self_mirror_fraction": float(np.mean(np.asarray(mean_d) == 0.0)),
        "cem_execution_n_episodes": len(cem_record),
    }
    return {f"{k}{suffix}": v for k, v in out.items()}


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


# ----------------------------------------------------- instruction 111: the closed-loop protocol
# `E`, the number of sub-actions executed per replan, frozen in instruction 111 section 3 before any
# learned model is scored (RULES R5). Written here rather than at the call site because every method
# must get the same number and a per-call default is a number that can be retyped (PROTOCOL item 28).
EXECUTE_PER_REPLAN = 2

# The noise stream a replan's observation is drawn from. `o_0` keeps `OBS_TAG` and its own
# `make_rng(eval_seed, OBS_TAG, index)` so that the closed-loop protocol's first observation is
# BYTE-IDENTICAL to the open-loop protocol's: column 1 and column 2 of instruction 111 section 5
# then differ in the planner and in nothing else at t = 0. Later replans take a per-step stream,
# shared across methods for the same reason `o_0` is: two methods replanning at t = 2 see the same
# numbers, so a difference between them is not a difference between draws.
REPLAN_OBS_TAG = "obs-replan"


@dataclass
class ClosedLoopStep:
    """What a closed-loop planner is shown at one replan.

    One argument rather than instruction 111 section 5's literal `act_fn(state, goal, remaining)`,
    and the reason is the ladder it has to carry. The ceiling scores from the **exact state** and a
    world-model arm reads a **noisy observation** (VERIFY report 159 section 3 measured the gap at
    0.5667 against 0.6333), so both have to be reachable -- and with three positional arguments the
    true state is the first one, which makes reading it the path of least resistance for an arm that
    must not. Named fields make the choice visible at every call site, and
    `tests/test_i111_closed_loop.py` asserts that the learned-model adapter reads `obs` and never
    `state`.
    """

    episode: PushT2Episode
    t: int                      # sub-actions already executed
    remaining: int              # sub-actions left in the episode's budget
    state: PushTState           # the TRUE state: the oracle ceiling's input, and no arm's
    obs: np.ndarray             # what a world model sees here, under this episode's noise
    goal: np.ndarray


def replan_observation(ep: PushT2Episode, state: PushTState, t: int) -> np.ndarray:
    """The observation a planner is shown after `t` executed sub-actions.

    `t == 0` returns `ep.o_0` itself, not a redraw, so the two protocols start from one number.
    """
    if int(t) == 0:
        return ep.o_0
    return state.observe(make_rng(ep.eval_seed, REPLAN_OBS_TAG, ep.index, int(t)), ep.sigma)


def evaluate_pusht2_closed_loop(episodes: list[PushT2Episode],
                                act_fn: Callable[[ClosedLoopStep], np.ndarray],
                                env: PushT2,
                                execute: int = EXECUTE_PER_REPLAN) -> dict:
    """Score one method under instruction 111 section 3's receding-horizon protocol.

    `evaluate_pusht2`'s `plan_fn(ep) -> (horizon, n_pushers)` contract cannot express this: it asks
    for a whole plan up front and every published pipeline replans (JEPath section 3.1). This drives
    the loop instead -- observe, plan over **all remaining** sub-actions, execute the first
    `execute`, repeat -- and leaves the open-loop path untouched, so the 130 existing records stay
    comparable and instruction 111 section 5's column 1 is unaffected (RULES R7).

    The returned dict carries the same keys `evaluate_pusht2` returns, computed the same way from
    the same true simulator, plus the protocol's own: `n_replans`, and `executed_substeps`. The
    executed plan is the concatenation of the executed prefixes and is exactly
    `(horizon, n_pushers)`, so a row of this table and a row of the open-loop one are the same
    quantity measured under two planners rather than two quantities.
    """
    horizon, n_pushers = int(env.cfg.horizon), int(env.cfg.n_pushers)
    execute = int(execute)
    if execute < 1 or execute > horizon:
        raise ValueError(
            f"E = {execute} sub-actions per replan, with a horizon of {horizon}. E must be at "
            f"least 1 (no progress otherwise) and at most the horizon (E = horizon is the "
            f"open-loop protocol, which `evaluate_pusht2` already is).")
    from ..envs.pusht import grid_index
    noop = np.full((horizon, n_pushers), grid_index(np.zeros(2)), dtype=int)
    out: dict[str, list] = {"success": [], "log_reward": [], "reward": [], "plans": [],
                            "final_block_pose": [], "displacement": [],
                            "success_noop": [], "log_reward_noop": [], "displacement_noop": [],
                            "n_replans": [], "executed_substeps": []}
    for ep in episodes:
        state, executed, n_replans = ep.state, [], 0
        while len(executed) < horizon:
            t = len(executed)
            remaining = horizon - t
            step = ClosedLoopStep(episode=ep, t=t, remaining=remaining, state=state,
                                  obs=replan_observation(ep, state, t), goal=ep.goal)
            plan = np.asarray(act_fn(step))
            if plan.shape != (remaining, n_pushers):
                raise ValueError(
                    f"episode {ep.index}, replan at t = {t}: the planner returned shape "
                    f"{plan.shape}, not ({remaining}, {n_pushers}). Instruction 111 section 3 sets "
                    f"the lookahead to ALL remaining sub-actions, so a shorter plan is a shorter "
                    f"lookahead and would read as a worse planner instead of as a bug.")
            if plan.min() < 0 or plan.max() >= N_ACTIONS:
                raise ValueError(
                    f"episode {ep.index}, replan at t = {t}: the plan leaves the {N_ACTIONS}-cell "
                    f"action table ({plan.min()}..{plan.max()}).")
            chunk = np.asarray(plan[:min(execute, remaining)], dtype=int)
            state, _ = env.rollout_discrete(state, chunk)
            executed.extend(chunk.tolist())
            n_replans += 1
        plan = np.asarray(executed, dtype=int).reshape(horizon, n_pushers)
        out["success"].append(bool(env.success(state, ep.goal)))
        out["log_reward"].append(float(env.log_reward(state, ep.goal)))
        out["reward"].append(float(env.reward(state, ep.goal)))
        out["plans"].append(plan.reshape(-1))
        out["final_block_pose"].append(np.asarray(state.block_pose, dtype=float))
        out["displacement"].append(
            float(np.linalg.norm(state.block_pose[:2] - ep.state.block_pose[:2])))
        nend, _ = env.rollout_discrete(ep.state, noop)
        out["success_noop"].append(bool(env.success(nend, ep.goal)))
        out["log_reward_noop"].append(float(env.log_reward(nend, ep.goal)))
        out["displacement_noop"].append(
            float(np.linalg.norm(nend.block_pose[:2] - ep.state.block_pose[:2])))
        out["n_replans"].append(int(n_replans))
        out["executed_substeps"].append(len(executed))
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
    "EXECUTE_PER_REPLAN",
    "N_EPISODES",
    "OBS_TAG",
    "REPLAN_OBS_TAG",
    "SYMMETRIC_EPISODE_TAG",
    "ClosedLoopStep",
    "PushT2Episode",
    "e9_metrics",
    "evaluate_pusht2",
    "evaluate_pusht2_closed_loop",
    "make_pusht2_episodes",
    "make_pusht2_symmetric_episodes",
    "mirror_grid_plan",
    "model_symmetry_gap",
    "nashconv_metrics",
    "pusht2_config_from",
    "pusht2_metrics",
    "pusht2_nashconv",
    "replan_observation",
    "symmetry_distance",
]

"""GRN-500 evaluation episodes and the loop that scores a planner on them (item M1.5).

`app:common`: "100 test episodes per seed, drawn from a fixed `eval_seed` so that every method
sees the same episodes". Three consequences are built in here and are what make the comparison
fair rather than merely repeatable:

* **The episodes come from `eval_seed`, not from the training seed.** `make_grn_episodes` is a
  function of (graph, eval_seed) only, so the 100 start states and targets are identical for
  every method and every training seed 0-9.
* **Execution noise is shared.** The chemical Langevin equation is stochastic, so two methods
  proposing the *same* plan would otherwise get different `x_T`. Each episode carries its own
  execution seed, derived from `eval_seed` and the episode index alone, so a plan's outcome
  depends on the plan and not on who proposed it (common random numbers).
* **Plans are executed in the true environment.** The planner may only read `o_0` and `x*`; the
  reward it is scored on is computed from a real `rollout_plan`, never from the world model.

**One target per task, many start states.** `alg:lf` takes "target `x*`" as a given of the
problem, `main.tex` calls it "a target profile", and `app:tasks` says the expert "depends only on
`o_0` and the fixed graph" -- which it could not, if the target varied by episode. So a task has
a single `x*` and the 100 test episodes differ only in `o_0` (D-19), which is also what lets
`app:metrics` average CJAS "over 1,000 test start states".

`x*` is, verbatim, "the profile of a held-out target state": `make_grn_target` reaches one by
rolling out a single uniformly drawn *target plan* from a start state of the same system, so the
target is a profile the network can actually occupy and is reachable in `T` steps; the target
plan is never shown to any method. Re-executing it under fresh noise gives
`log_reward_target_replay`, the noise floor -- roughly what a perfect planner would score. That
is a diagnostic, not the pre-registered `R*`, which `app:metrics` defines as the
dynamic-programming expert's reward (ESCALATIONS.md ESC-003).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..envs.grn import (
    HORIZON,
    MICRO_STEPS,
    N_CELLS,
    GRNGraph,
    draw_start_cells,
    log_reward,
    profile,
    rollout_plan,
    sample_uniform_plan,
)
from ..envs.grn_split import CompositionalSplit
from ..utils.seed import make_rng
from .metrics import optimality_gap, success_rate

N_EPISODES = 100                 # app:common: "100 test episodes per seed"


@dataclass
class GRNEpisode:
    """One test episode: the start population, and the execution seed its outcome uses."""

    index: int
    start_cells: np.ndarray                  # (n_cells, n_genes), the episode's population
    eval_seed: int = field(repr=False, default=0)

    @property
    def o_0(self) -> np.ndarray:
        """The observation the planner is given: the mean profile over the population (D-14)."""
        return profile(self.start_cells)

    def exec_rng(self, tag: str = "exec") -> np.random.Generator:
        """The noise draw for executing a plan here: a function of the episode, not the method."""
        return make_rng(self.eval_seed, tag, self.index)


@dataclass
class GRNTarget:
    """The task's single target profile, and the held-out plan that reached it."""

    x_star: np.ndarray                       # (n_genes,)
    plan: np.ndarray                         # (T, n_agents), never shown to any method
    start_cells: np.ndarray = field(repr=False, default=None)


def make_grn_target(graph: GRNGraph, pool: np.ndarray, eval_seed: int, horizon: int = HORIZON,
                    n_cells: int = N_CELLS, micro_steps: int = MICRO_STEPS,
                    n_agents: int = 1, split: CompositionalSplit | None = None,
                    max_draws: int = 1000) -> GRNTarget:
    """The task's `x*`: the end profile of one uniformly drawn, held-out target plan (D-19).

    "Held-out" is D-19's sense and is about the *plan*, not about the compositional split: the
    target plan is never shown to any method, so `x*` is a profile no method has been trained to
    reproduce. The test target is drawn **uniformly**, with no split constraint, so its own
    composition may fall on either side of the D-22 holdout -- which is correct, because the
    seen/unseen gap the paper reports is `tab:cipe`'s, measured by `cipe` over held-out **gene
    pairs** under the world model alone (`latentflow/eval/metrics.py`). Nothing about that gap is
    carried by the task's single target, and constraining the test target either way would not
    change it. (Earlier wording here said the test target is "meant to be a held-out composition"
    and that this is what `tab:cipe` measures. Both were wrong -- instruction 015 section 4,
    VERIFY cycle 10.)

    `split` constrains the target plan to the **training** side of the compositional split, by
    redrawing until `plans_are_training` accepts it. That is what the validation target a planner
    configuration is selected on needs (ESC-008, instruction 014): selecting on a composition the
    paper reports as unseen would tune against the holdout. So it defaults to None and the test
    target is untouched; with a split, the first draw is still the same draw, and only an
    inadmissible one costs a redraw.
    """
    rng = make_rng(eval_seed, "grn-target-plan")
    start = draw_start_cells(pool, rng, n_cells)
    plan = sample_uniform_plan(rng, n_genes=graph.n_genes, horizon=horizon, n_agents=n_agents)
    if split is not None:
        for _ in range(max_draws):
            if bool(split.plans_are_training(plan.reshape(1, -1))[0]):
                break
            plan = sample_uniform_plan(rng, n_genes=graph.n_genes, horizon=horizon,
                                       n_agents=n_agents)
        else:
            # ~12 % of uniform plans are inadmissible, so 1,000 consecutive rejections cannot
            # happen by chance; it would mean the split and the plan shape disagree. Raising beats
            # returning an inadmissible target that selection would then quietly use.
            raise RuntimeError(
                f"no admissible target plan in {max_draws} draws from seed {eval_seed}: "
                "the compositional split and the plan shape disagree")
    cells, _ = rollout_plan(graph, plan, make_rng(eval_seed, "grn-target-exec"), x0=start,
                            micro_steps=micro_steps, n_cells=n_cells)
    return GRNTarget(x_star=profile(cells), plan=plan, start_cells=start)


def make_grn_targets(graph: GRNGraph, episodes: list[GRNEpisode], eval_seed: int,
                     horizon: int = HORIZON, n_cells: int = N_CELLS,
                     micro_steps: int = MICRO_STEPS, n_agents: int = 1,
                     split: CompositionalSplit | None = None,
                     max_draws: int = 1000) -> list[GRNTarget]:
    """Construction B: **one target per episode**, each reached from that episode's own start.

    `make_grn_target` returns ONE target for a whole run and `make_grn_episodes` varies only the
    start state, each drawn i.i.d. from the unperturbed stationary pool. **A single fixed target
    plus start states from one distribution is exactly the setting in which one constant action
    list is optimal**, and that is what F-31 found: a constant five-gene list matching the oracle
    was a fact about how the episodes are built, not about gene regulation. Measured on the same
    graph, same twenty episodes, same constant list, changing only this: ratio **0.6020 under A,
    1.3072 under B** -- under B the constant list is **worse than doing nothing**, and 0 of 20
    episodes end below their start rather than 20 of 20.

    Each target is the endpoint of its own uniformly drawn plan executed **from that episode's
    start cells**, which is what makes it reachable from where the method actually begins. Drawing
    the plan from a shared pool start would give a target no policy could be expected to reach from
    a different state, and the task would be hard for a reason that has nothing to do with planning.

    The plan is still never shown to any method (D-19), and `split` still constrains it to the
    training side for the validation construction, by the same redraw as `make_grn_target`.

    **A and B are not one instrument.** Every committed GRN-500 record is construction A, so a B
    figure and an A figure may not share a table cell, a ladder or a CI -- the same rule R10 carries
    about floors and ceilings. The strongest degenerate policy has to be recomputed under B before
    any B arm is read.
    """
    targets = []
    for ep in episodes:
        rng = make_rng(eval_seed, "grn-target-plan-per-episode", ep.index)
        plan = sample_uniform_plan(rng, n_genes=graph.n_genes, horizon=horizon,
                                   n_agents=n_agents)
        if split is not None:
            for _ in range(max_draws):
                if bool(split.plans_are_training(plan.reshape(1, -1))[0]):
                    break
                plan = sample_uniform_plan(rng, n_genes=graph.n_genes, horizon=horizon,
                                           n_agents=n_agents)
            else:
                raise RuntimeError(
                    f"no admissible target plan in {max_draws} draws for episode {ep.index} from "
                    f"seed {eval_seed}: the compositional split and the plan shape disagree")
        cells, _ = rollout_plan(graph, plan,
                                make_rng(eval_seed, "grn-target-exec-per-episode", ep.index),
                                x0=ep.start_cells, micro_steps=micro_steps, n_cells=n_cells)
        targets.append(GRNTarget(x_star=profile(cells), plan=plan, start_cells=ep.start_cells))
    return targets


def make_grn_episodes(pool: np.ndarray, eval_seed: int, n_episodes: int = N_EPISODES,
                      n_cells: int = N_CELLS) -> list[GRNEpisode]:
    """The `n_episodes` test start states, a function of (`pool`, `eval_seed`) only.

    `pool` is `start_state_pool(graph, graph_seed)`: the unperturbed stationary distribution the
    start states are drawn from (D-17). Every method and every training seed 0-9 gets this same
    list, because nothing here depends on either.
    """
    return [GRNEpisode(index=i,
                       start_cells=draw_start_cells(pool, make_rng(eval_seed, "grn-episode", i),
                                                    n_cells),
                       eval_seed=eval_seed)
            for i in range(n_episodes)]


def evaluate_grn(episodes: list[GRNEpisode], plan_fn: Callable[[GRNEpisode], np.ndarray],
                 graph: GRNGraph, target: GRNTarget | list[GRNTarget],
                 micro_steps: int = MICRO_STEPS,
                 n_cells: int = N_CELLS, replay_target: bool = False) -> dict:
    """Score one method on `episodes` by executing its plans in the **true** environment.

    `plan_fn(episode)` sees `episode.o_0` (and the task's `target.x_star`, which it is given when
    it is built) and returns a `(T, n_agents)` plan. Everything per-episode is returned, not only
    the aggregates, so any answer to ESC-003 (tau, the expert's `R*`) or ESC-004 (the units of
    the optimality gap) can be applied to the same runs without executing a single extra rollout.

    `replay_target` additionally re-executes the task's target plan from each start state under a
    fresh noise draw, giving the noise floor `log_reward_target_replay`. It doubles the cost, so
    it is off by default and is run once per (task, seed) rather than once per method.

    **`target` may be a LIST, one per episode: that is construction B** (`make_grn_targets`). Taken
    as a list rather than behind a flag so that a caller cannot ask for B and pass A's single
    target, which would score every episode against the wrong profile and report nothing unusual.
    The list must be exactly as long as `episodes`, and a mismatch is refused rather than zipped
    short -- silently scoring the first k episodes is the failure this whole construction exists
    to stop.
    """
    out: dict[str, list] = {"plans": [], "distance": [], "log_reward": [], "x_T": [],
                            "distance_start": [], "log_reward_start": []}
    if replay_target:
        out["log_reward_target_replay"] = []
        out["distance_target_replay"] = []
    per_episode = isinstance(target, (list, tuple))
    if per_episode and len(target) != len(episodes):
        raise ValueError(
            f"{len(target)} targets for {len(episodes)} episodes: under construction B each "
            "episode has its own target, so a mismatch means the pairing is wrong rather than "
            "that some episodes should be skipped")
    targets = list(target) if per_episode else [target] * len(episodes)
    for ep, tgt in zip(episodes, targets):
        x_star = np.asarray(tgt.x_star)
        plan = np.asarray(plan_fn(ep))
        cells, _ = rollout_plan(graph, plan, ep.exec_rng("exec"), x0=ep.start_cells,
                                micro_steps=micro_steps, n_cells=n_cells)
        x_T = profile(cells)
        out["plans"].append(plan.reshape(-1))
        out["x_T"].append(x_T.astype(np.float32))
        out["distance"].append(float(np.linalg.norm(x_T - x_star)))
        out["log_reward"].append(log_reward(x_T, x_star))
        # doing nothing is the reference point the planner has to beat
        out["distance_start"].append(float(np.linalg.norm(ep.o_0 - x_star)))
        out["log_reward_start"].append(log_reward(ep.o_0, x_star))
        if replay_target:
            cells_r, _ = rollout_plan(graph, tgt.plan, ep.exec_rng("replay"),
                                      x0=ep.start_cells, micro_steps=micro_steps,
                                      n_cells=n_cells)
            x_r = profile(cells_r)
            out["distance_target_replay"].append(float(np.linalg.norm(x_r - x_star)))
            out["log_reward_target_replay"].append(log_reward(x_r, x_star))
    res = {k: np.asarray(v) for k, v in out.items()}
    # The target(s) each episode was actually scored against, and the construction's name. Without
    # this a B record and an A record are indistinguishable once they are in a directory together,
    # and they may not share a table cell (R10, F-31).
    res["x_star"] = (np.stack([np.asarray(t.x_star, dtype=np.float32) for t in targets])
                     if per_episode else np.asarray(target.x_star, dtype=np.float32))
    res["target_construction"] = np.asarray("per_episode" if per_episode else "shared")
    return res


def grn_metrics(outcome: dict, tau: float | None = None,
                reference_log_reward=None) -> dict:
    """One seed's scalar metrics from `evaluate_grn`'s per-episode arrays.

    `tau` is the success threshold `app:metrics` defines through the expert ("set so that the
    dynamic-programming expert succeeds on 100% of validation episodes"). Until ESC-003 is
    answered there is no expert, so there is no tau: `success_rate` is then **absent** from the
    returned metrics rather than filled with a stand-in, and the table cell stays \\TBD.

    The optimality gap is in **log-reward units** (ESC-004: `exp(-||x_T-x*||^2)` underflows to 0
    for every plan at 500 genes, which would make the gap identically 0). It needs a reference,
    which is also the expert's: absent one, it too is left out.
    """
    d, lr = outcome["distance"], outcome["log_reward"]
    metrics = {
        "n_episodes": len(d),
        "distance_mean": float(d.mean()), "distance_median": float(np.median(d)),
        "log_reward_mean": float(lr.mean()), "log_reward_median": float(np.median(lr)),
        "log_reward_max": float(lr.max()),
        "distance_start_mean": float(outcome["distance_start"].mean()),
        "log_reward_start_mean": float(outcome["log_reward_start"].mean()),
        # scale-free: 1 means the plan got no closer to x* than doing nothing
        "distance_ratio_to_start": float(d.mean() / outcome["distance_start"].mean()),
    }
    if "log_reward_target_replay" in outcome:
        metrics["log_reward_target_replay_mean"] = float(
            outcome["log_reward_target_replay"].mean())
        metrics["distance_target_replay_mean"] = float(
            outcome["distance_target_replay"].mean())
    if tau is not None:
        metrics["tau"] = float(tau)
        metrics["success_rate"] = success_rate(np.asarray(d) < tau)
    if reference_log_reward is not None:
        metrics["optimality_gap_log"] = optimality_gap(lr, reference_log_reward)
    return metrics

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
                 graph: GRNGraph, target: GRNTarget, micro_steps: int = MICRO_STEPS,
                 n_cells: int = N_CELLS, replay_target: bool = False) -> dict:
    """Score one method on `episodes` by executing its plans in the **true** environment.

    `plan_fn(episode)` sees `episode.o_0` (and the task's `target.x_star`, which it is given when
    it is built) and returns a `(T, n_agents)` plan. Everything per-episode is returned, not only
    the aggregates, so any answer to ESC-003 (tau, the expert's `R*`) or ESC-004 (the units of
    the optimality gap) can be applied to the same runs without executing a single extra rollout.

    `replay_target` additionally re-executes the task's target plan from each start state under a
    fresh noise draw, giving the noise floor `log_reward_target_replay`. It doubles the cost, so
    it is off by default and is run once per (task, seed) rather than once per method.
    """
    # `o_0` and `x_star` join `x_T` so that the EXPRESSION-SPACE metrics the perturbation
    # literature reports -- MAE, delta correlation, top-k DE-gene overlap -- can be computed from
    # an outcome without re-running anything. They were always in hand here and simply never
    # reached `grn_metrics`, so every committed GRN-500 record holds scalars alone and those
    # metrics are a RE-RUN rather than a recompute for the existing corpus (found 1 Jan, after
    # asserting the opposite).
    out: dict[str, list] = {"plans": [], "distance": [], "log_reward": [], "x_T": [], "o_0": [],
                            "distance_start": [], "log_reward_start": []}
    if replay_target:
        out["log_reward_target_replay"] = []
        out["distance_target_replay"] = []
    x_star = np.asarray(target.x_star)
    for ep in episodes:
        plan = np.asarray(plan_fn(ep))
        cells, _ = rollout_plan(graph, plan, ep.exec_rng("exec"), x0=ep.start_cells,
                                micro_steps=micro_steps, n_cells=n_cells)
        x_T = profile(cells)
        out["plans"].append(plan.reshape(-1))
        out["x_T"].append(x_T.astype(np.float32))
        out["o_0"].append(np.asarray(ep.o_0, dtype=np.float32))
        out["distance"].append(float(np.linalg.norm(x_T - x_star)))
        out["log_reward"].append(log_reward(x_T, x_star))
        # doing nothing is the reference point the planner has to beat
        out["distance_start"].append(float(np.linalg.norm(ep.o_0 - x_star)))
        out["log_reward_start"].append(log_reward(ep.o_0, x_star))
        if replay_target:
            cells_r, _ = rollout_plan(graph, target.plan, ep.exec_rng("replay"),
                                      x0=ep.start_cells, micro_steps=micro_steps,
                                      n_cells=n_cells)
            x_r = profile(cells_r)
            out["distance_target_replay"].append(float(np.linalg.norm(x_r - x_star)))
            out["log_reward_target_replay"].append(log_reward(x_r, x_star))
    res = {k: np.asarray(v) for k, v in out.items()}
    res["x_star"] = x_star.astype(np.float32)
    return res


def _nanmean_or_nan(values) -> float:
    """The mean of the defined values, or nan when none is defined -- without a RuntimeWarning."""
    finite = [v for v in values if not np.isnan(v)]
    return float(np.mean(finite)) if finite else float("nan")


def expression_metrics(outcome: dict, k: int = 20) -> dict:
    """The metrics the perturbation literature reports, beside our own ratio.

    **Why these and not only `distance_ratio_to_start`.** That ratio is OURS: no reviewer in this
    area will recognise it, it is a normalised progress measure chosen because below 1.0 reads as
    progress, and it is a ratio-of-means rather than a mean-of-ratios. GEARS, PerturBench and the
    Norman literature report MAE on expression, the correlation of the predicted DELTA, and the
    overlap of the top-k differentially expressed genes. Those are computed here from `x_T`, `o_0`
    and `x_star`, all of which `evaluate_grn` already has.

    `o_0` is the unperturbed start profile, drawn from the unperturbed stationary pool (D-17), so
    it is this task's control population and `x - o_0` is the perturbation's effect. The delta is
    what the field scores, not the absolute profile: two methods can agree on expression and
    disagree entirely on what the perturbation did.

    **The ratio is NOT replaced.** Both travel together: ours is comparable across our own runs and
    theirs is comparable with published work, and dropping either loses one of those.
    """
    x_T = np.asarray(outcome["x_T"], dtype=np.float64)
    o_0 = np.asarray(outcome["o_0"], dtype=np.float64)
    x_star = np.asarray(outcome["x_star"], dtype=np.float64)[None, :]

    d_pred, d_true = x_T - o_0, x_star - o_0
    # The key is spelled with the REQUESTED k and the effective one is reported separately. A key
    # built from the clamped value makes a table column keyed on the 500-gene spelling read a
    # smaller arm as ABSENT rather than as renamed -- a \TBD where a number exists (VERIFY 171).
    k_requested = int(k)
    k = int(min(k, x_T.shape[1]))

    # TIES MUST NOT BE BROKEN BY GENE INDEX. A prediction that moves NOTHING has an all-zero
    # delta, and a stable argsort then returns genes 0..k-1 -- which scored FULL overlap whenever
    # the true DE genes happen to be the lowest-indexed, as they are in any synthetic fixture.
    # Caught by a test asserting that doing nothing must not score 1.0; it is the degenerate-policy
    # pattern R10 exists for, arriving inside a metric rather than inside a policy.
    # A gene whose predicted delta is zero has not been called differentially expressed, so it is
    # not eligible for the top k at all, and a prediction with none eligible scores 0.
    def top_k(delta_row):
        mag = np.abs(delta_row)
        eligible = np.flatnonzero(mag > 0)
        if eligible.size == 0:
            return np.empty(0, dtype=np.int64)
        return eligible[np.argsort(-mag[eligible], kind="stable")][:k]

    overlap = np.array([len(set(top_k(p).tolist()) & set(top_k(t).tolist())) / k
                        for p, t in zip(d_pred, np.broadcast_to(d_true, d_pred.shape))])

    def pearson(a, b):
        a = a - a.mean(); b = b - b.mean()
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        # A constant vector has no correlation defined; nan rather than 0.0, which would read as
        # "measured and uninformative" instead of "not measurable".
        return float(a @ b / den) if den > 0 else float("nan")

    return {
        "mae": float(np.abs(x_T - x_star).mean()),
        "mae_start": float(np.abs(o_0 - x_star).mean()),
        # `nanmean` of an all-nan list warns and returns nan; stated explicitly instead, because a
        # warning in a metric's output is how a nan stops being noticed.
        "delta_pearson_mean": _nanmean_or_nan(
            [pearson(p, t) for p, t in zip(d_pred, np.broadcast_to(d_true, d_pred.shape))]),
        f"de_top{k_requested}_overlap_mean": float(overlap.mean()),
        f"de_top{k_requested}_overlap_median": float(np.median(overlap)),
        # What k actually was, which differs from the spelling only on an arm with fewer genes
        # than k. Read this, never the key, when comparing two arms.
        "de_k": k,
        "de_k_requested": k_requested,
        # THE CHANCE LEVEL, ANALYTIC, so the overlap reads without a second baseline. Drawing k of
        # n genes at random hits k/n of the true k in expectation. At k=20 over 500 genes that is
        # 0.04, and the measured random-plan floor is 0.0475 over 20 episodes -- so a reader can
        # see at once that blind search finds the right genes at chance. Without this an overlap of
        # 0.05 looks like a small positive result rather than nothing.
        #
        # PROVENANCE OF THE 0.0475: measured by ORCHESTRATOR in its own container on data seed 2 at
        # eval seed 12345, NOT read from any committed record -- nothing under `results/` carries a
        # `de_top` key yet, so do not go looking for its witness there (VERIFY 171).
        #
        # AND THE REAL NO-OP DOES NOT GIVE A ZERO DELTA. Through the simulator, doing nothing
        # yields unstructured noise scoring about 0.35 against the analytic chance of 0.333, so the
        # zero-delta eligibility rule above never fires on a simulated outcome: it guards the
        # ANALYTIC degenerate case, and the simulated one lands at chance by a different route.
        # The two read alike in a table and are not the same thing. `mae` 0.4407 against
        # `mae_start` 0.3800 there -- doing nothing moves AWAY from the target.
        "de_chance_level": float(k) / float(x_T.shape[1]),
    }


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
    # Beside the ratio, never instead of it. Absent on an outcome that predates the profiles
    # rather than filled with a stand-in, which is how `success_rate` handles a missing tau.
    if all(key in outcome for key in ("x_T", "o_0", "x_star")):
        metrics.update(expression_metrics(outcome))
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

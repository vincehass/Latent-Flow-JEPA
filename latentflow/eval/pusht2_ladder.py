"""Instruction 111's receding-horizon planner for PushT-2, and the ladder that reads its numbers.

**The planner is fixed here, on the true model, before any learned model is scored, and frozen**
(RULES R5). Instruction 111 section 3 gives the settings and this module is the only place they are
written, so no arm can be run at a different one: `CLOSED_LOOP` is a frozen dataclass and
`tests/test_i111_closed_loop.py` pins every field against the instruction's own text.

**Why the project needed this at all.** Our PushT-2 protocol commits to one 16-step plan and executes
it blind, which no published pipeline does -- JEPath section 3.1 executes `T_e <= T_h` actions,
observes and replans; arXiv:2611.41001 runs MPC with up to three replanning rounds. Instruction 111
section 2 then measured the consequence with the TRUE simulator scoring and blind uniform proposals:
open-loop best-of-128, best-of-1000 and **CEM itself all score 0.000**, while the same CEM with
replanning scores 0.650. **Replanning is the missing ingredient, not CEM** -- which is what accounts
for LF-CEM's sixty records at zero without any appeal to the model.

**The two rungs, both of which every arm is read against** (RULES R2, R3):

* the **floor** -- this planner with a scorer carrying no information, `uninformative_scorer`;
* the **ceiling** -- this planner scored by the true simulator from the exact state,
  `true_state_scorer`. VERIFY report 159 section 3 is worth quoting beside it: a planner with the
  true dynamics reading a *noisy observation* scored 0.5667 against the exact state's 0.6333, two
  episodes in thirty, so the ceiling is "the true dynamics and the true state" and not "a perfect
  world model". The difference is small and measured rather than asserted.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from ..envs.pusht import N_ACTIONS
from ..planners.cem import CEMConfig, CEMPlanner
from ..utils.seed import derive_seed
from .pusht2 import EXECUTE_PER_REPLAN, ClosedLoopStep


@dataclass(frozen=True)
class ClosedLoopSettings:
    """Instruction 111 section 3, field for field. Identical for every method."""

    execute: int = EXECUTE_PER_REPLAN   # "execute E = 2 sub-actions per replan"
    iterations: int = 6                 # "6 CEM iterations"
    candidates: int = 64                # "64 candidates"
    elites: int = 16                    # "16 elites"
    # "smoothing 0.3*old + 0.7*elite-empirical". `CEMPlanner._fit_categorical` computes
    # `(1 - smoothing) * new + smoothing * old`, so the instruction's 0.3 IS this field; the
    # planner's own default is 0.1 and is not what this instruction froze.
    smoothing: float = 0.3
    n_actions: int = N_ACTIONS          # "uniform over the 25-cell grid"
    # `CEMPlanner`'s probability floor, kept at the planner's default so this instruction changes
    # no planner code: it adds `variance_floor / 25` = 4e-5 to every cell before renormalising.
    variance_floor: float = 1e-3

    @property
    def elite_fraction(self) -> float:
        return self.elites / self.candidates


CLOSED_LOOP = ClosedLoopSettings()


def imagined_substeps(horizon: int, settings: ClosedLoopSettings = CLOSED_LOOP,
                      iterations: int | None = None,
                      candidates: int | None = None) -> int:
    """RULES R8's unit: imagined sub-steps an episode, comparable across methods.

    A replan at `t` looks ahead over all `horizon - t` remaining sub-actions, so the count is
    `iterations * candidates * sum(remaining over replans)` and not a per-replan figure times the
    horizon. At instruction 111 section 3's settings over a 16-step horizon that is
    `6 * 64 * (16 + 14 + ... + 2) = 6 * 64 * 72 = 27,648`, the figure section 5 quotes for the
    ceiling, and at section 2's light setting of 3 iterations and 32 candidates it is 6,912, the
    figure section 2 quotes there. **Both of the instruction's own numbers come out of this one
    expression**, which is why it is computed and not written down.
    """
    it = settings.iterations if iterations is None else int(iterations)
    ca = settings.candidates if candidates is None else int(candidates)
    remaining = range(int(horizon), 0, -int(settings.execute))
    return int(it * ca * sum(remaining))


# `score_plans(step, plans) -> (K,)`: the scorer's contract. `plans` is `(K, remaining, n_pushers)`
# of grid indices; higher is better. This is the ONLY thing that differs between the floor, the
# ceiling and a learned arm -- the loop, the budget and the proposals are the harness's.
Scorer = Callable[[ClosedLoopStep, np.ndarray], np.ndarray]


def receding_cem_act_fn(score_plans: Scorer, n_pushers: int,
                        settings: ClosedLoopSettings = CLOSED_LOOP,
                        plan_seed: int = 0,
                        budget: list[int] | None = None) -> Callable[[ClosedLoopStep], np.ndarray]:
    """Instruction 111 section 3's planner, as an `act_fn` for `evaluate_pusht2_closed_loop`.

    Per-step categorical logits over the 25-cell grid, initialised uniform, refit on the elites with
    the instruction's smoothing (de Boer et al.), every candidate a grid index by construction. The
    plan executed is the **best elite** and not the fitted mean: the mean is exactly what D-23 and
    `prop:cem` indict, and E9 exists because executing it fails on a symmetric objective.

    `plan_seed` seeds the proposal draws per (episode, t) so a rerun reproduces the plan. Given a
    list, `budget` collects the imagined sub-steps actually spent, which is what RULES R8 wants
    reported -- the budget executed, read from the run, never the budget configured.
    """
    def act_fn(step: ClosedLoopStep) -> np.ndarray:
        remaining = int(step.remaining)
        cfg = CEMConfig(horizon=remaining, n_agents=int(n_pushers), space="categorical",
                        action_sizes=tuple([int(settings.n_actions)] * int(n_pushers)),
                        population=int(settings.candidates),
                        iterations=int(settings.iterations),
                        elite_fraction=settings.elite_fraction,
                        smoothing=float(settings.smoothing),
                        variance_floor=float(settings.variance_floor),
                        execution="best_elite")
        if cfg.n_elites != settings.elites:
            raise ValueError(
                f"{settings.elites} elites were frozen and this configuration gives "
                f"{cfg.n_elites}; `CEMConfig.n_elites` rounds `elite_fraction * population`.")
        gen = torch.Generator().manual_seed(
            derive_seed(int(plan_seed), "i111-cem", int(step.episode.index), int(step.t)))

        def log_reward_fn(plans: torch.Tensor) -> torch.Tensor:
            scores = np.asarray(score_plans(step, plans.cpu().numpy()), dtype=np.float64)
            if scores.shape != (plans.shape[0],):
                raise ValueError(
                    f"the scorer returned {scores.shape} for {plans.shape[0]} candidates; one "
                    f"score per candidate is what CEM ranks.")
            if budget is not None:
                budget.append(int(plans.shape[0]) * remaining)
            return torch.as_tensor(scores, dtype=torch.float64)

        out = CEMPlanner(cfg).plan(log_reward_fn, device=None, generator=gen)
        return out["plan"].cpu().numpy().reshape(remaining, int(n_pushers))

    return act_fn


def true_state_scorer(env) -> Scorer:
    """RULES R3's ceiling: the true simulator, rolled out from the exact state.

    This is an oracle and therefore outside arXiv:2611.41001's planner class, which is model-only --
    state it that way: that paper never discusses an oracle rather than having excluded one
    (VERIFY reports 158, 159).
    """
    def score(step: ClosedLoopStep, plans: np.ndarray) -> np.ndarray:
        out = np.empty(len(plans), dtype=np.float64)
        for k, plan in enumerate(np.asarray(plans, dtype=int)):
            end, _ = env.rollout_discrete(step.state, plan)
            out[k] = float(env.log_reward(end, step.goal))
        return out
    return score


def uninformative_scorer(seed: int = 0) -> Scorer:
    """RULES R2's floor: the same planner, the same budget, the same proposals, no information.

    Scores are drawn from the (episode, t, iteration) stream rather than from one generator
    threaded through the run, so the floor is reproducible and does not depend on the order
    episodes happen to be evaluated in. The draw is uniform, so CEM refits on 16 candidates chosen
    at random -- which is the point: anything this arm reaches, the protocol reaches without a
    model.
    """
    calls: dict[tuple[int, int], int] = {}

    def score(step: ClosedLoopStep, plans: np.ndarray) -> np.ndarray:
        key = (int(step.episode.index), int(step.t))
        i = calls.get(key, 0)
        calls[key] = i + 1
        rng = np.random.default_rng(
            derive_seed(int(seed), "i111-floor", key[0], key[1], i))
        return rng.random(len(plans))
    return score


def noisy_state_scorer(env, sigma: float | None = None) -> Scorer:
    """The ceiling's companion: true dynamics, but each replan planned from a NOISY observation.

    VERIFY report 159 section 3 measured 0.5667 against the exact state's 0.6333 over the same 30
    episodes. It is here so that "what a perfect world model achieves" and "what the true dynamics
    and the true state achieve" stay two measurable things rather than one phrase.
    """
    def score(step: ClosedLoopStep, plans: np.ndarray) -> np.ndarray:
        s = float(env.cfg.sigma if sigma is None else sigma)
        rng = np.random.default_rng(
            derive_seed(int(step.episode.eval_seed), "i111-noisy", int(step.episode.index),
                        int(step.t)))
        start = step.state.copy()
        start.block_pose = start.block_pose + rng.normal(scale=s, size=start.block_pose.shape)
        out = np.empty(len(plans), dtype=np.float64)
        for k, plan in enumerate(np.asarray(plans, dtype=int)):
            end, _ = env.rollout_discrete(start, plan)
            out[k] = float(env.log_reward(end, step.goal))
        return out
    return score


def model_scorer(model, goal_log_r, device=None) -> Scorer:
    """An arm's own world model as the closed-loop scorer: the learned column of section 5.

    **One batched forward per CEM iteration, which is what makes this cheap.** Section 5 says a
    learned model's rollouts are latent and batched -- 64 candidates are one call -- against the
    ceiling's 64 separate simulator rollouts, so the cost must be measured here rather than
    projected from the oracle's.

    It reads `step.obs` and never `step.state`. That is the whole reason `ClosedLoopStep` has named
    fields: a world model sees `state.observe(rng, sigma)` and the exact state is the ceiling's
    input alone (VERIFY report 159 section 3). `tests/test_i111_closed_loop.py` asserts it.

    **What this scorer does NOT carry, and it decides the campaign's size.** Under section 3's frozen
    planner the only thing that differs between our five variants is this model -- and
    `scripts/wm_cache_plan.py --task pusht2 --final` reports that all five share ONE cache key per
    seed, ten keys for fifty runs. Every key our sweep tunes (`planner.logz_lr`,
    `planner.explore_eps`, `method.iterations`, `method.elite_fraction`) is a **planner** key, and
    the closed-loop protocol replaces the planner. So the closed-loop column takes one distinct value
    per seed across all five of our arms, and the report says so rather than printing five copies of
    one number as five rows.
    """
    from ..planners.interface import encode_profile

    def score(step: ClosedLoopStep, plans: np.ndarray) -> np.ndarray:
        z0 = encode_profile(model, step.obs, device=device)
        p = torch.as_tensor(np.asarray(plans), dtype=torch.long, device=z0.device)
        goal = torch.as_tensor(np.asarray(step.goal, dtype=np.float32), device=z0.device)
        with torch.no_grad():
            return goal_log_r(z0, p, goal).detach().cpu().numpy().astype(np.float64)
    return score


__all__ = [
    "CLOSED_LOOP",
    "ClosedLoopSettings",
    "Scorer",
    "imagined_substeps",
    "model_scorer",
    "noisy_state_scorer",
    "receding_cem_act_fn",
    "true_state_scorer",
    "uninformative_scorer",
]

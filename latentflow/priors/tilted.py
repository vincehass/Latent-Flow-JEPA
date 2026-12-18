"""E3's tilted scorer: one composition, used by all three planners.

`app:extra`, E3, varies the prior strength `beta0` over LF-GFN, LF-CEM **and** LF-Shoot. Only
`latentflow/planners/gfn.py` reads a prior directly, and for a while that looked like two planners
missing a feature. They are not: `CEM.plan` and `Shoot.plan` both take a caller-supplied
`log_reward_fn(plans) -> (population,)`, so the prior enters by **composing the scorer** rather than
by editing each planner. That is also what `gfn.tempered_log_reward`'s own docstring asks for --
"every planner that is given the prior is given exactly the same tilted objective" -- and a per
planner implementation is three chances to get `log R~ = beta * log R_hat + beta0 * sum_k log P0`
subtly different.

So the tilt itself is **not reimplemented here**. `tilted_log_reward_fn` wraps a plain log-reward
function with `gfn.tempered_log_reward`, the one definition of eq. (reward), and
`plan_log_prior` from `latentflow/priors/llm.py`, the one definition of `sum_k log P0(u_k|u_<k)`.

    scorer = tilted_log_reward_fn(log_r, beta=beta, log_p0=log_p0, beta0=0.5)
    out = cem.plan(scorer, generator=gen)

At `beta0 = 0` -- the main results, as `main.tex` states -- the wrapper is `beta * log R_hat` and
`log_p0` is never consulted, so a run with no prior cannot be changed by one being present.
"""
from __future__ import annotations

import numpy as np
import torch

from latentflow.planners.gfn import tempered_log_reward
from latentflow.priors.llm import plan_log_prior

__all__ = ["tilted_log_reward_fn"]


def tilted_log_reward_fn(log_reward_fn, *, beta: float = 1.0,
                         log_p0: np.ndarray | None = None, beta0: float = 0.0):
    """Wrap `log_reward_fn(plans) -> (population,)` as E3's tilted objective.

    `log_p0` is the per-candidate prior for **this episode**, as `prior_log_probs` returns it: one
    log-probability per candidate action, which `plan_log_prior` reduces along a plan.

    Refuses a non-zero `beta0` with no prior rather than silently scoring the untilted reward: a
    sweep over `beta0 in {0, 0.5, 1}` whose prior failed to load would otherwise return three
    identical columns and look like a null result.
    """
    if beta0 != 0.0 and log_p0 is None:
        raise ValueError(
            "beta0 is non-zero but no prior was given, so there is nothing to tilt by. E3 sweeps "
            "beta0 over {0, 0.5, 1}; returning the untilted reward here would make those columns "
            "identical and read as a null result rather than as a missing prior.")

    def scorer(plans):
        log_r = log_reward_fn(plans)
        log_r = log_r if isinstance(log_r, torch.Tensor) else torch.as_tensor(log_r)
        if beta0 == 0.0 or log_p0 is None:
            # `main.tex`: the main results use beta0 = 0. Short-circuited so that no prior is
            # indexed and the result is bit-identical to the untilted planner.
            return tempered_log_reward(log_r, beta)
        prior = torch.as_tensor(np.asarray(plan_log_prior(log_p0, plans), dtype=np.float64),
                                dtype=log_r.dtype, device=log_r.device)
        if prior.shape != log_r.shape:
            raise ValueError(
                f"the plan prior is {tuple(prior.shape)} and the log-reward is "
                f"{tuple(log_r.shape)}; they must be one value per candidate plan")
        return tempered_log_reward(log_r, beta, prior, beta0)

    return scorer

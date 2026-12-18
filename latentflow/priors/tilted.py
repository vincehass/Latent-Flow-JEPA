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

__all__ = ["new_spread_record", "tilt_spread_metrics", "tilted_log_reward_fn"]


def new_spread_record() -> dict:
    """An empty accumulator for `tilted_log_reward_fn`'s per-call term spreads.

    VERIFY report 053 note 1: every demonstration that E3's tilt is not inert runs at `beta = 1`
    with `beta0` in {4, 8}, a ratio of 4-8, while D-69 sets E3's ratio to 1/32 and 1/16 -- 64x to
    128x smaller. On the branch's own adversarial prior at `beta = 16`, `beta0 = 0.5` already
    returns the `beta0 = 0` plan, so **half of E3's axis can be inert at its own settings**. Three
    near-identical columns would then read as "the prior does not matter" rather than as "the prior
    was swamped", and report 045 §5's ValueError cannot tell them apart because the prior *is*
    present.

    So the two terms of `beta * log R_hat + beta0 * sum_k log P0` are measured rather than argued
    about: an inert axis is then visible in the record instead of inferred from three equal numbers.
    """
    return {"calls": 0, "reward_std": [], "reward_range": [], "prior_std": [], "prior_range": []}


def tilt_spread_metrics(record: dict, *, beta: float, beta0: float, prefix: str = "tilt") -> dict:
    """The per-run summary of a spread record, as metrics a result record can carry.

    Both terms are summarised by their **std and max-min over the candidate set**, which is what
    VERIFY asked for, and averaged over the scoring calls a run made. `..._share` is the one number
    a reader wants: the prior term's range as a fraction of the two ranges added, so 0.5 is an even
    contest and a value near 0 is a swamped prior. It is `nan` when both ranges are 0, which is a
    degenerate scorer rather than a swamped prior and must not read as one.

    `beta0_over_beta` is recorded beside them because it is the quantity the E3 table's label hides:
    at `beta = 16` the row called "beta0 = 1" is a prior at one sixteenth of the reward's weight.
    """
    n = int(record.get("calls", 0))
    if n == 0:
        return {f"{prefix}_calls": 0, f"{prefix}_beta0_over_beta": float(beta0) / float(beta)}

    def mean(xs):
        return float(np.mean(xs)) if len(xs) else float("nan")

    r_range, p_range = mean(record["reward_range"]), mean(record["prior_range"])
    total = r_range + p_range
    return {
        f"{prefix}_calls": n,
        f"{prefix}_beta": float(beta),
        f"{prefix}_beta0": float(beta0),
        f"{prefix}_beta0_over_beta": float(beta0) / float(beta),
        f"{prefix}_reward_term_std": mean(record["reward_std"]),
        f"{prefix}_reward_term_range": r_range,
        f"{prefix}_prior_term_std": mean(record["prior_std"]),
        f"{prefix}_prior_term_range": p_range,
        f"{prefix}_prior_share": (p_range / total) if total > 0 else float("nan"),
    }


def _note(record: dict, reward_term, prior_term) -> None:
    """One scoring call's two term spreads, over the candidate set it was given."""
    record["calls"] = int(record.get("calls", 0)) + 1
    for key, term in (("reward", reward_term), ("prior", prior_term)):
        t = torch.as_tensor(term, dtype=torch.float64).reshape(-1)
        if t.numel() == 0:
            record[f"{key}_std"].append(float("nan"))
            record[f"{key}_range"].append(float("nan"))
            continue
        # A single candidate has no spread; std would be nan and 0.0 is the honest answer.
        record[f"{key}_std"].append(float(t.std(unbiased=False)))
        record[f"{key}_range"].append(float(t.max() - t.min()))


def tilted_log_reward_fn(log_reward_fn, *, beta: float = 1.0,
                         log_p0: np.ndarray | None = None, beta0: float = 0.0,
                         record: dict | None = None):
    """Wrap `log_reward_fn(plans) -> (population,)` as E3's tilted objective.

    `log_p0` is the per-candidate prior for **this episode**, as `prior_log_probs` returns it: one
    log-probability per candidate action, which `plan_log_prior` reduces along a plan.

    Refuses a non-zero `beta0` with no prior rather than silently scoring the untilted reward: a
    sweep over `beta0 in {0, 0.5, 1}` whose prior failed to load would otherwise return three
    identical columns and look like a null result.

    `record`, if given, accumulates each call's two term spreads (`new_spread_record`), which is how
    E3 tells a swamped prior from an absent one. It is written to and never read here, so passing it
    cannot change a single returned score.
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
            out = tempered_log_reward(log_r, beta)
            if record is not None:
                # The prior term IS zero here, for every candidate, so its spread is 0 and not
                # absent: E3's `beta0 = 0` column then carries the same fields as the other two and
                # a reader comparing the three is not comparing a number against a missing one.
                _note(record, out, torch.zeros_like(log_r))
            return out
        prior = torch.as_tensor(np.asarray(plan_log_prior(log_p0, plans), dtype=np.float64),
                                dtype=log_r.dtype, device=log_r.device)
        if prior.shape != log_r.shape:
            raise ValueError(
                f"the plan prior is {tuple(prior.shape)} and the log-reward is "
                f"{tuple(log_r.shape)}; they must be one value per candidate plan")
        out = tempered_log_reward(log_r, beta, prior, beta0)
        if record is not None:
            _note(record, beta * log_r, beta0 * prior)
        return out

    return scorer

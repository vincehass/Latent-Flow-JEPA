"""D-29's greedy oracle: the expert `app:metrics` defines `tau` and `R*` through (ESC-009).

`app:metrics` sets the success threshold "so that the dynamic-programming expert succeeds on
100% of validation episodes", and defines `R*` as that expert's reward. Neither number existed in
this repository until now, which is why `grn_metrics` left `success_rate` and `optimality_gap_log`
out rather than filling them in, and why `select_config.py` refuses planner selection (ESC-009).

**What the expert is.** D-29 approved a *greedy* oracle in place of exact dynamic programming:
exact DP over this action space is `501^5` plans, which is 3.1e13 rollouts and not affordable at
any budget. At each of the `T` steps the greedy oracle evaluates **all `n_genes + 1` actions** on
the **true simulator** -- it integrates `micro_steps` from the current population under each
candidate knockout -- and commits the action whose resulting profile is closest to `x*`. It is
therefore a one-step-lookahead expert, which is a lower bound on the DP optimum, not the optimum;
`tau` calibrated from it is correspondingly *achievable*, which is the property the threshold
needs.

**Two choices that decide whether the number is honest.**

* *Common random numbers across the candidates at one step.* Every candidate at step `t` is
  integrated under the **same** noise realisation, so the difference between two candidates is
  the difference between the two interventions and not the difference between two noise draws.
  The chemical Langevin equation's noise is drawn per gene per micro-step with a shape that does
  not depend on the knockout mask, so the same stream is reusable across candidates; only the
  drift changes. Without this the arg-min at 501 candidates is mostly noise, and the oracle gets
  *better* the noisier the system, which would push `tau` down and inflate every method's SR.
* *The plan is returned, not the trajectory.* `greedy_oracle_plan_fn` hands back a plan, which
  `evaluate_grn` then executes under the **episode's own** execution noise, exactly as it does
  for every method. So the oracle is scored on a fresh draw it did not get to select against, and
  `tau` is a threshold a planner can actually reach rather than a winner's-curse artefact. This
  matches `_oracle_plan_fn`'s convention for the `--oracle-shoot` diagnostic.

The internal state advance uses its own draw (`greedy-commit`), not the winning candidate's
selection draw, for the same reason: committing the draw that won an arg-min over 501 candidates
would walk the oracle's internal trajectory along a biased path.

**Cost.** One episode is `T * (n_genes + 1)` integrations of `micro_steps` each, against the 5
that one uniform plan costs -- about `n_genes + 1` times a uniform rollout at `T = 5`. That ratio
is what makes this a scheduled CPU job rather than something run inline, and
`scripts/greedy_oracle.py` measures it rather than assuming it.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..envs.grn import DT, HORIZON, MICRO_STEPS, NOOP, GRNGraph, action_to_gene, integrate, profile
from ..utils.seed import make_rng
from .episodes import GRNEpisode

__all__ = ["greedy_oracle_plan", "greedy_oracle_plan_fn"]


def greedy_oracle_plan(graph: GRNGraph, episode: GRNEpisode, x_star: np.ndarray,
                       horizon: int = HORIZON, micro_steps: int = MICRO_STEPS,
                       dt: float = DT, n_agents: int = 1,
                       seed_tag: str = "greedy-oracle") -> np.ndarray:
    """The greedy expert's plan for one episode: `(horizon, 1)`, searched on the true simulator.

    Raises for `n_agents > 1`: the joint greedy search over two agents is `(n_genes/2 + 1)^2`
    candidates per step, a different cost line and a different expert, and `app:metrics`'s "501
    actions" is the single-agent task. GRN-500-2A's expert is not this function's business, and
    inventing one here would be exactly the silent substitution ESC-009 exists to prevent.
    """
    if n_agents != 1:
        raise ValueError(
            f"greedy_oracle_plan is single-agent (got n_agents={n_agents}); the joint search over "
            "GRN-500-2A's action space is a separate expert and a separate budget line -- raise "
            "an escalation rather than reusing this one")
    x_star = np.asarray(x_star, dtype=float)
    x = np.asarray(episode.start_cells, dtype=float).copy()
    knocked = np.zeros(graph.n_genes, dtype=bool)
    plan = np.empty((horizon, 1), dtype=np.int64)
    n_actions = graph.n_genes + 1
    for t in range(horizon):
        best_action, best_distance = NOOP, np.inf
        for action in range(n_actions):
            mask = knocked.copy()
            gene = action_to_gene(action)
            if gene is not None:
                mask[gene] = True
            # Common random numbers: the SAME stream for every candidate at this step.
            x_candidate, _ = integrate(x.copy(), graph, micro_steps,
                                       make_rng(episode.eval_seed, f"{seed_tag}-select",
                                                episode.index, t),
                                       mask, dt)
            distance = float(np.linalg.norm(profile(x_candidate) - x_star))
            if distance < best_distance:
                best_action, best_distance = action, distance
        plan[t, 0] = best_action
        gene = action_to_gene(best_action)
        if gene is not None:
            knocked[gene] = True
        # A separate draw for the committed transition, so the internal trajectory is not the
        # arg-min draw. See the module docstring.
        x, _ = integrate(x, graph, micro_steps,
                         make_rng(episode.eval_seed, f"{seed_tag}-commit", episode.index, t),
                         knocked, dt)
    return plan


def greedy_oracle_plan_fn(graph: GRNGraph, x_star: np.ndarray, horizon: int = HORIZON,
                          micro_steps: int = MICRO_STEPS, dt: float = DT, n_agents: int = 1,
                          ) -> Callable[[GRNEpisode], np.ndarray]:
    """`greedy_oracle_plan` as the `plan_fn` that `evaluate_grn` takes."""
    def plan_fn(episode: GRNEpisode) -> np.ndarray:
        return greedy_oracle_plan(graph, episode, x_star, horizon=horizon,
                                  micro_steps=micro_steps, dt=dt, n_agents=n_agents)
    return plan_fn

"""Instruction 112's stepwise planner for GRN-500: the oracle's search, run on the learned model.

**This is not the gene-task copy of instruction 111.** That instruction changed Push-T-2 from one
blind sixteen-step plan to receding-horizon replanning. Instruction 112 section 1 measured whether
the same change helps here and it does not: at a matched budget of 96 one-step integrations, blind
whole-plan best-of-32 reaches 1.0898 and step-by-step with thirty-two candidates a step reaches
1.0450, while the oracle reaches 0.6276 by scoring **all 501 actions at every step**. On Push-T the
obstacle was the horizon; here it is the width of the action space. So this planner re-observes *and*
searches exhaustively, and the exhaustiveness is the part that matters.

**Why a learned model can afford it.** 501 forward passes at a step is nothing for a network; 501
simulations at a step is 2,505 integrations, about forty-eight minutes an episode. The oracle buys
its 0.6276 at a price no deployment would pay, and replacing that price is the only thing a world
model is for here. The question this planner asks is therefore exactly condition (II): does the model
rank the 501 candidates the way the simulator does.

**Built to mirror `latentflow/eval/greedy_oracle.py` step for step**, because the comparison is only
honest if the two searches differ in the scorer and in nothing else:

* the same loop -- score every action from the current population, commit the arg-max, integrate,
  re-observe -- over the committed horizon of 5, not the probe's 3;
* knockouts persist, as `rollout_plan` documents, so the plan is a set applied in order and a step's
  candidate set is every action **including the no-op**;
* **a separate draw for the committed transition** (`-commit`), never the draw a candidate won on,
  exactly as `greedy_oracle_plan` does at `:94`;
* the plan is returned, not the trajectory, so `evaluate_grn` executes it under the episode's own
  execution noise and the arm is scored on a draw it did not select against.

**One of the oracle's two guarantees is vacuous here, and that is worth stating rather than
inheriting.** `greedy_oracle_plan` uses common random numbers across the candidates at one step
(`:82`) because its candidates are *simulated* and, without it, the arg-min over 501 is mostly noise.
A learned model's score is a deterministic function of the encoded state and the action, so there is
no draw to share: the condition holds identically and cannot be violated. An instrument that cannot
disagree is not evidence of anything (PROTOCOL item 30), so this module does not claim CRN as a
property it arranged -- it records that the scorer is deterministic, which is the fact that makes the
requirement moot. The commit draw is *not* vacuous and is implemented.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..envs.grn import DT, HORIZON, MICRO_STEPS, GRNGraph, action_to_gene, integrate, profile
from ..utils.seed import make_rng
from .episodes import GRNEpisode

__all__ = ["constant_policy_plan_fn", "model_action_scorer", "stepwise_plan",
           "stepwise_plan_fn", "uniform_plan_fn"]


def stepwise_plan(graph: GRNGraph, episode: GRNEpisode,
                  score_actions: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
                  horizon: int = HORIZON, micro_steps: int = MICRO_STEPS, dt: float = DT,
                  n_agents: int = 1, seed_tag: str = "i112-stepwise",
                  trace: list | None = None) -> np.ndarray:
    """One episode's plan, searched a step at a time over **all** `n_genes + 1` actions.

    `score_actions(cells, knocked, t) -> (n_genes + 1,)`, higher is better. It is handed the
    re-observed population and the knockout mask in force, and must return one score per action with
    the no-op at index 0, which is `action_to_gene`'s convention.

    Raises for `n_agents > 1` for the reason `greedy_oracle_plan` does: the joint search over
    GRN-500-2A is `(n_genes/2 + 1)^2` candidates a step, a different expert and a different budget
    line (instruction 112 section 7), and inventing one here is the silent substitution ESC-009
    exists to prevent.
    """
    if n_agents != 1:
        raise ValueError(
            f"stepwise_plan is single-agent (got n_agents={n_agents}); GRN-500-2A's joint search is "
            "a separate expert and a separate budget line -- instruction 112 section 7 keeps it out "
            "of scope rather than reusing this one")
    n_actions = int(graph.n_genes) + 1
    x = np.asarray(episode.start_cells, dtype=float).copy()
    knocked = np.zeros(int(graph.n_genes), dtype=bool)
    plan = np.empty((int(horizon), 1), dtype=np.int64)
    for t in range(int(horizon)):
        scores = np.asarray(score_actions(x, knocked, t), dtype=np.float64).reshape(-1)
        if scores.shape != (n_actions,):
            raise ValueError(
                f"episode {episode.index}, step {t}: the scorer returned {scores.shape} for "
                f"{n_actions} actions. Instruction 112 section 3 scores ALL of them including the "
                f"no-op, and a short vector would be a narrower search reported as this one.")
        if not np.all(np.isfinite(scores)):
            raise ValueError(
                f"episode {episode.index}, step {t}: the scorer returned a non-finite value; "
                f"`argmax` would pick an index that means nothing.")
        best = int(np.argmax(scores))
        plan[t, 0] = best
        if trace is not None:
            trace.append({"episode": int(episode.index), "step": int(t), "action": best,
                          "best_score": float(scores[best]),
                          "noop_score": float(scores[0]),
                          "noop_rank": int(np.sum(scores > scores[0]) + 1),
                          "n_actions": n_actions})
        gene = action_to_gene(best)
        if gene is not None:
            knocked[gene] = True
        # A separate draw for the committed transition, never the one a candidate won on
        # (`greedy_oracle_plan`, :94). With a deterministic scorer there is no selection draw to
        # reuse, but the committed trajectory must still not be the arg-max's own noise.
        x, _ = integrate(x, graph, int(micro_steps),
                         make_rng(episode.eval_seed, f"{seed_tag}-commit", episode.index, t),
                         knocked, dt)
    return plan


def stepwise_plan_fn(graph: GRNGraph,
                     score_actions: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
                     horizon: int = HORIZON, micro_steps: int = MICRO_STEPS, dt: float = DT,
                     n_agents: int = 1, trace: list | None = None
                     ) -> Callable[[GRNEpisode], np.ndarray]:
    """`stepwise_plan` as the `plan_fn` that `evaluate_grn` takes."""
    def plan_fn(episode: GRNEpisode) -> np.ndarray:
        return stepwise_plan(graph, episode, score_actions, horizon=horizon,
                             micro_steps=micro_steps, dt=dt, n_agents=n_agents, trace=trace)
    return plan_fn


def constant_policy_plan_fn(plan: np.ndarray) -> Callable[[GRNEpisode], np.ndarray]:
    """Instruction 112 section 5's required control: one fixed gene list, no state consulted.

    Section 2a measured a constant five-gene plan at **0.5977** against the oracle's 0.6276 and the
    uniform floor's 1.2362, out of sample in 19 of 19 episodes. **So the floor is not the bar** --
    beating 1.2362 is necessary and means nothing on its own -- and every arm reports this column
    recomputed on its own episodes, target and split, because the winning genes are target-specific
    (the two constructions section 2a measured share none).

    **Its relation to `scripts/random_plan_control.py --constant-plan`, which arrived the same
    day.** That flag takes a gene list already chosen and runs it as a standalone record, and it
    refuses a list of the wrong length. This function is the in-process half: it applies a list to
    the episode objects a run produced, so the control is paired on episode with the arm instead of
    measured beside it on a reconstruction. They are not interchangeable and neither is redundant
    -- a control that rebuilds its own construction is exactly the cross-construction pairing R10
    forbids -- and the selection itself lives in `scripts/i112_grn500_stepwise.py`, which is what
    produces the list either of them takes.
    """
    fixed = np.asarray(plan, dtype=np.int64).reshape(-1, 1)

    def plan_fn(episode: GRNEpisode) -> np.ndarray:
        return fixed.copy()
    return plan_fn


def uniform_plan_fn(eval_seed: int, n_genes: int, horizon: int = HORIZON,
                    tag: str = "oracle-plans") -> Callable[[GRNEpisode], np.ndarray]:
    """The lower bracket: one uniform plan an episode, drawn from the published control's stream.

    `tag` defaults to the stream `scripts/random_plan_control.py` drives, so this is that control
    and not an imitation of it.
    """
    def plan_fn(episode: GRNEpisode) -> np.ndarray:
        rng = make_rng(int(eval_seed), tag, int(episode.index))
        return rng.integers(0, int(n_genes) + 1, size=(int(horizon), 1))
    return plan_fn


def model_action_scorer(model, log_r, device=None, x_star=None):
    """`score_actions` backed by the learned world model: one batched forward over all 501 actions.

    Encodes `profile(cells)` -- the observation `GRNEpisode.o_0` is defined as (D-14) -- and scores
    every one-step action from there. `log_r` is `model_log_reward`'s `(z0, plans) -> (K,)`
    callable, so the arm ranks with the identical reward every other method on this task ranks with.
    """
    import torch

    from ..planners.interface import encode_profile

    def score_actions(cells: np.ndarray, knocked: np.ndarray, t: int) -> np.ndarray:
        z0 = encode_profile(model, profile(np.asarray(cells, dtype=float)), device=device)
        n_actions = int(knocked.shape[0]) + 1
        plans = torch.arange(n_actions, dtype=torch.long,
                             device=z0.device).reshape(n_actions, 1, 1)
        with torch.no_grad():
            return log_r(z0, plans).detach().cpu().numpy().astype(np.float64)
    score_actions.is_deterministic = True
    return score_actions

"""Metrics (item M1.4). appendix section Metric definitions, quoted in each docstring.

Everything here takes plain arrays and callables, never a model object: that is what lets the
coordination game check the NashConv estimator against an exactly enumerated value, and what keeps
each metric's definition readable next to the appendix sentence it implements.

PDS and MAE arrived with item M3.5 and are at the end of the file. DE-gene F1 came earlier than
that, because `tab:cipe` has a DE-gene F1 column and Main-2 (M2.3) is due before M3.5 -- the plan's
own dependency order put that metric before the table that needs it.
"""
from __future__ import annotations

import math

import numpy as np

N_OPPONENTS = 64                 # appendix: "sample 64 plans of the other agents from q^-i"
N_CANDIDATES_FROM_Q = 100        # "200 candidate plans ... (100 from q^i,
N_CANDIDATES_UNIFORM = 100       #                            100 uniformly random)"
N_DIVERSITY_SAMPLES = 1000       # "over 1,000 samples from the planner"
N_DIVERSITY_SUBACTIONS = 3       # "the first three sub-actions"
EFFECTIVE_RANK_BATCH = 4096      # "a 4096 x d batch of embeddings"
PUSHT_SUCCESS_TOL = 0.05         # "block position within 0.05 (normalised units)"
DE_FDR = 0.05                    # "Benjamini--Hochberg FDR 0.05"


# ------------------------------------------------------------------------------ success rate
def success_grn(x_T: np.ndarray, x_star: np.ndarray, tau: float) -> np.ndarray:
    """GRN-500: `||x_T - x*||_2 < tau`, with tau from the expert (see ESCALATIONS.md ESC-003)."""
    x_T, x_star = np.atleast_2d(x_T), np.atleast_2d(x_star)
    return np.linalg.norm(x_T - x_star, axis=-1) < tau


def success_maze(final_positions: np.ndarray, goals: np.ndarray, cell_width: float,
                 collided: np.ndarray) -> np.ndarray:
    """Maze2D: "every agent ends within one cell width of its goal with no collision".

    `final_positions` and `goals` are (episodes, n_agents, 2); `collided` is (episodes,).
    """
    within = np.linalg.norm(final_positions - goals, axis=-1) <= cell_width
    return within.all(axis=-1) & ~np.asarray(collided, dtype=bool)


def success_maze_per_agent(final_positions: np.ndarray, goals: np.ndarray,
                           cell_width: float) -> np.ndarray:
    """Maze2D's per-agent SR flags, shape (episodes, n_agents) -- D-41, instruction 012.

    `SR_agent` is `success_rate` of this, i.e. the mean over agents **and** episodes. It reports
    beside the joint `success_maze`, which stays exactly as pre-registered: the joint rate is a
    product over agents and so is floored at 0.000 from N = 4 up, which leaves E6's curve against
    N with nothing to measure. See `latentflow.envs.maze2d.per_agent_success` for why there is no
    collision term here and why the boundary is `<=`.
    """
    return np.linalg.norm(np.asarray(final_positions) - np.asarray(goals), axis=-1) <= cell_width


def collision_rate(collided) -> float:
    """Maze2D-N: the fraction of episodes in which any two agents collided.

    VERIFY report 020 note 1 asks for this beside `SR_agent`, and the reason is that the
    per-agent rate carries no collision term (D-41, DEV-007): an agent parked on its goal in a
    collided episode scores 1 per-agent and 0 jointly. The two therefore come apart as N grows --
    measured at D-40's constants, `SR_agent` is 0.149 at N = 8 where gating on collisions gives
    0.066, because 0.635 of those episodes collide. A per-agent number printed without this one
    beside it reads as better coordination than it is, so wherever E6 reads its curve off
    `SR_agent` this goes in the same table.
    """
    flags = np.asarray(collided, dtype=bool)
    if flags.size == 0:
        raise ValueError("no episodes")
    return float(flags.mean())


def success_pusht(block_positions: np.ndarray, goal_positions: np.ndarray,
                  tol: float = PUSHT_SUCCESS_TOL) -> np.ndarray:
    """PushT: "block position within 0.05 (normalised units) of the goal"."""
    return np.linalg.norm(np.asarray(block_positions) - np.asarray(goal_positions),
                          axis=-1) < tol


def success_rate(flags) -> float:
    """"Fraction of test episodes meeting the task criterion". One seed's score is this mean."""
    flags = np.asarray(flags, dtype=bool)
    if flags.size == 0:
        raise ValueError("no episodes")
    return float(flags.mean())


# -------------------------------------------------------------------------- optimality gap
def optimality_gap(rewards_method, rewards_reference) -> float:
    """`R*_bar - R_bar(pi)`, each the mean true reward over test episodes.

    On GRN-500 the reference is the expert's reward; elsewhere it is the best-known reward from a
    10x-budget search. Both are means over episodes, so this is a difference of means and not a
    mean of differences -- which matters when the two are measured on different episode counts.

    On GRN-500 `R = exp(-||x_T-x*||^2)` underflows to 0 for every plan, which makes this
    identically 0; see ESCALATIONS.md ESC-004. Pass log-rewards to get the gap in log units.
    """
    a, b = np.asarray(rewards_method, dtype=float), np.asarray(rewards_reference, dtype=float)
    if a.size == 0 or b.size == 0:
        raise ValueError("no episodes")
    return float(b.mean() - a.mean())


# -------------------------------------------------------------------------------- NashConv
def nashconv(n_agents: int, own_candidates, opponent_plans: np.ndarray,
             true_reward, baseline_reward: float,
             opponent_weights: np.ndarray | None = None) -> dict:
    """appendix NashConv, with the opponent sample and the candidates supplied by the caller.

    Verbatim: "For a joint plan distribution q and agent i: sample 64 plans of the other agents
    from `q^-i`. Evaluate 200 candidate plans for agent i (100 from `q^i`, 100 uniformly random)
    against these, in the *true* environment. The best-response gain is the best candidate's mean
    reward minus the mean reward under q, floored at 0. NashConv is the sum over agents."

    * `own_candidates[i]` is (n_candidates, T) -- agent i's candidate plans.
    * `opponent_plans` is (n_opponents, T, n_agents); for agent i only the other columns are used.
    * `true_reward(joint_plans)` evaluates the **true environment**, never a model.
    * `baseline_reward` is the mean reward under q, estimated once and shared by all agents
      because `E_q[u]` does not depend on `i`; sharing it also pairs the comparison.
    * `opponent_weights` lets a test supply the opponent distribution exactly instead of sampling
      it, which is how the estimator is checked against an enumerated NashConv.

    Returns the per-agent gains and their sum. The result is a lower bound on the true NashConv in
    the candidate dimension (a restricted max), but the 64-opponent *sample* mean makes the max
    upward-biased; `tests/test_metrics.py` measures that bias on the coordination game.
    """
    opponent_plans = np.asarray(opponent_plans)
    if opponent_plans.ndim != 3 or opponent_plans.shape[2] != n_agents:
        raise ValueError("opponent_plans must be (n_opponents, T, n_agents)")
    w = (np.full(len(opponent_plans), 1.0 / len(opponent_plans)) if opponent_weights is None
         else np.asarray(opponent_weights, dtype=float))
    if not math.isclose(float(w.sum()), 1.0, abs_tol=1e-9):
        raise ValueError("opponent_weights must sum to 1")
    gains = []
    for i in range(n_agents):
        cand = np.asarray(own_candidates[i])
        n_cand, n_opp = cand.shape[0], opponent_plans.shape[0]
        joint = np.repeat(opponent_plans[None], n_cand, axis=0).copy()   # (cand, opp, T, N)
        joint[:, :, :, i] = cand[:, None, :]
        rewards = np.asarray(true_reward(joint.reshape(-1, *opponent_plans.shape[1:])))
        mean_per_candidate = (rewards.reshape(n_cand, n_opp) * w[None, :]).sum(axis=1)
        gains.append(max(0.0, float(mean_per_candidate.max()) - float(baseline_reward)))
    return {"per_agent_gain": gains, "nashconv": float(sum(gains))}


def nashconv_from_samplers(n_agents: int, sample_joint, sample_own, sample_uniform_own,
                           true_reward, rng: np.random.Generator,
                           n_opponents: int = N_OPPONENTS,
                           n_from_q: int = N_CANDIDATES_FROM_Q,
                           n_uniform: int = N_CANDIDATES_UNIFORM) -> dict:
    """The appendix's sampling protocol around `nashconv`: 64 opponents, 100 + 100 candidates.

    `sample_joint(n, rng)` draws joint plans from q; `sample_own(i, n, rng)` draws agent i's own
    plans from `q^i`; `sample_uniform_own(i, n, rng)` draws them uniformly.
    """
    opponents = np.asarray(sample_joint(n_opponents, rng))
    baseline = float(np.asarray(true_reward(opponents)).mean())
    candidates = [np.concatenate([np.asarray(sample_own(i, n_from_q, rng)),
                                  np.asarray(sample_uniform_own(i, n_uniform, rng))], axis=0)
                  for i in range(n_agents)]
    out = nashconv(n_agents, candidates, opponents, true_reward, baseline)
    out["baseline_reward"] = baseline
    out["n_opponents"], out["n_candidates"] = n_opponents, n_from_q + n_uniform
    return out


def nashconv_metrics(per_episode: list[dict], suffix: str = "") -> dict:
    """The mean NashConv over episodes, under the name `scripts/make_tables.py` reads.

    Here rather than in one task's module because `tab:twoagent` has a NashConv column for
    Maze2D-2 **and** one for PushT-2, and two definitions of "the mean NashConv" would be two
    columns under one header. Each task supplies its own samplers and its own true reward; what it
    means to average them is this function, once.
    """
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


# ------------------------------------------------------------------------------------- CJAS
def cjas(jacobian_model: np.ndarray, jacobian_sim: np.ndarray) -> np.ndarray:
    """appendix CJAS: "Cosine similarity between the flattened model Jacobian and the simulator's".

    Each Jacobian is (..., n_slots, measure_dim) for one start state; both are flattened whole, so
    one cosine per start state. "It is averaged over 1,000 test start states. The range is [-1,1]."
    A Jacobian that is exactly zero has no direction, so its cosine is undefined and returned as
    NaN rather than 0, which would read as "orthogonal".
    """
    a = np.asarray(jacobian_model, dtype=float)
    b = np.asarray(jacobian_sim, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a2 = a.reshape(*a.shape[:-2], -1) if a.ndim >= 2 else a[None]
    b2 = b.reshape(*b.shape[:-2], -1) if b.ndim >= 2 else b[None]
    na, nb = np.linalg.norm(a2, axis=-1), np.linalg.norm(b2, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a2 * b2).sum(axis=-1) / (na * nb)
    return np.where((na > 0) & (nb > 0), out, np.nan)


def finite_difference_jacobian(rollout, plan: np.ndarray, alternative: np.ndarray,
                              common_seed: int = 0) -> np.ndarray:
    """The discrete-action Jacobian `d x_T / d a`, one row per sub-action slot (D-16).

    For each slot `k` of the flattened plan, the row is `x_T(plan with a_k -> alternative_k)
    - x_T(plan)`. `rollout(plan, seed) -> x_T` is called with the **same** `common_seed` for the
    base and every perturbation: the environment is stochastic, so without common random numbers
    the difference would be dominated by noise rather than by the action.

    `plan` is (T, N) and `alternative` the same shape, giving the action each slot is moved to.
    """
    plan = np.asarray(plan)
    alt = np.asarray(alternative)
    if alt.shape != plan.shape:
        raise ValueError("alternative must have the same shape as plan")
    base = np.asarray(rollout(plan, common_seed), dtype=float)
    rows = []
    for idx in np.ndindex(*plan.shape):
        if alt[idx] == plan[idx]:
            rows.append(np.zeros_like(base))
            continue
        perturbed = plan.copy()
        perturbed[idx] = alt[idx]
        rows.append(np.asarray(rollout(perturbed, common_seed), dtype=float) - base)
    return np.stack(rows)


# ------------------------------------------------------------------------------------- CIPE
def cipe(x_hat_T: np.ndarray, x_T: np.ndarray) -> float:
    """appendix CIPE: "For a held-out gene pair (g,h): (1/G)||x_hat_T - x_T||_2 for the double
    knockout, with the world model only (no planner), averaged over pairs."

    `G` is the number of genes, i.e. the trailing dimension -- the 1/G makes it a *per-gene* error,
    which is why `tab:cipe`'s numbers are of order 0.01 rather than of order 1.
    """
    a, b = np.atleast_2d(x_hat_T), np.atleast_2d(x_T)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    g = a.shape[-1]
    return float((np.linalg.norm(a - b, axis=-1) / g).mean())


# ---------------------------------------------------------------------------- DE-gene F1
def de_genes(perturbed_cells: np.ndarray, control_cells: np.ndarray,
             fdr: float = DE_FDR) -> np.ndarray:
    """The differentially expressed genes of one condition, as a boolean mask over genes.

    `app:metrics`: "DE genes are found by Wilcoxon rank-sum test with Benjamini--Hochberg FDR
    0.05". Both arguments are `(n_cells, n_genes)` populations -- **not** mean profiles. The test
    is over cells, so a mean profile cannot supply one, which is why the Main-2 evaluation set is
    generated with `--save-cells` (`scripts/gen_grn_data.py`).

    A gene whose expression is constant across every cell of both populations has no rank
    information; `scipy` returns NaN there, and a NaN p-value is treated as not significant
    rather than propagated, because "no evidence of a difference" is what it means.
    """
    from scipy.stats import ranksums

    a = np.atleast_2d(np.asarray(perturbed_cells, dtype=float))
    b = np.atleast_2d(np.asarray(control_cells, dtype=float))
    if a.shape[-1] != b.shape[-1]:
        raise ValueError(f"gene counts differ: {a.shape[-1]} vs {b.shape[-1]}")
    p = ranksums(a, b, axis=0).pvalue
    p = np.where(np.isfinite(p), p, 1.0)
    return benjamini_hochberg(p, fdr)


def benjamini_hochberg(p_values: np.ndarray, fdr: float = DE_FDR) -> np.ndarray:
    """The BH step-up procedure at level `fdr`, as a boolean mask of rejections.

    Reject every hypothesis whose sorted p-value is at or below `k/m * fdr` for the **largest**
    such `k`; rejecting only those below the line, one by one, is the common mistake and is a
    different (less powerful) procedure.
    """
    p = np.asarray(p_values, dtype=float).reshape(-1)
    m = p.shape[0]
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p, kind="stable")
    thresholds = (np.arange(1, m + 1) / m) * fdr
    below = p[order] <= thresholds
    out = np.zeros(m, dtype=bool)
    if below.any():
        k = int(np.flatnonzero(below).max())        # the largest k, not the first
        out[order[: k + 1]] = True
    return out


def de_gene_f1(predicted_cells: np.ndarray, true_cells: np.ndarray,
               control_cells: np.ndarray, fdr: float = DE_FDR) -> float:
    """F1 between the DE-gene set a method predicts and the true one (`tab:cipe`).

    Both sets are found by the same test against the same controls, so the metric compares gene
    *sets*, not expression values -- a method can have a large CIPE and a good F1 if it gets the
    direction of the response right, and the two columns are reported separately for that reason.

    F1 is 1.0 when both sets are empty: the method agreed that nothing responded, which is a
    correct answer and not an undefined one.
    """
    pred = de_genes(predicted_cells, control_cells, fdr)
    true = de_genes(true_cells, control_cells, fdr)
    return f1_from_masks(pred, true)


def predicted_population_from_mean(predicted_mean: np.ndarray,
                                   control_cells: np.ndarray, *,
                                   n_cells: int | None = None,
                                   rng: np.random.Generator | None = None) -> np.ndarray:
    """D-38 option (a): a predicted *population* from a point prediction, `(n_cells, n_genes)`.

    Every world model here outputs a single `ẑ_T`, so `D ẑ_T` is one profile, and `app:metrics`'s
    Wilcoxon rank-sum test on a sample of one has no power at any FDR -- the column would read
    0.000 for every method. ORCHESTRATOR instruction 013 ruled option (a): add the **observed
    within-condition residuals of the control population** to the predicted mean, giving as many
    synthetic predicted cells as there are controls (32, D-14), and run the same test unchanged.

    The residuals are the simulator's, not the model's, so this cannot reward a model for
    predicting the right variance. Two consequences a reader must be told about, and the second is
    sharper than D-38's own wording:

    * The column tests whether the predicted **mean** shifts in the right genes. It is not a
      distributional test, and the paper must say so (`docs/PAPER_TODO.md` #35).
    * Because the predicted population is the control population plus a constant per gene, the two
      samples the rank-sum test compares are **identical up to that shift**. The test therefore
      reduces to a deterministic threshold on the mean shift measured against the control spread:
      there is no sampling variability between the groups for it to weigh, so its p-value is a
      monotone function of the shift and the FDR 0.05 does not carry its usual meaning. That makes
      option (a) behave much like option (c) -- a calibrated threshold -- with the threshold set
      implicitly by the residuals rather than fitted. It is still, literally, the pre-registered
      test on the pre-registered populations, which is why it was chosen; but "FDR 0.05" in the
      caption would mislead a reader who was not told this.

    **`n_cells` is D-62** (ESC-018, ORCHESTRATOR instruction 022 §3). D-38 was written for GRN-500,
    where the control population and the true population are both 32 cells (D-14) and option (a) is
    already matched. On Norman 2019 they are **11,855 against a median of 301**, so the literal
    reading pits a 39x larger synthetic sample against the true one -- which makes the rank-sum
    test's power a function of the control count rather than of the prediction, and the Perturb-seq
    column a different test from the `tab:cipe` column it exists to be compared with. Given
    `n_cells`, that many control rows are drawn from `rng` and their residuals used instead.
    `None` leaves the behaviour exactly as D-38 ruled it, which is why **GRN-500's published
    definition does not change** and its numbers are unmoved.

    The residuals are taken about the **drawn** sample's own mean, not the full control mean, so
    the predicted population's mean is exactly `predicted_mean` whatever was drawn. Centring on the
    full mean would add a random shift of `subsample_mean - full_mean` to the very point prediction
    the column is testing. With `n_cells=None` the drawn sample *is* the full control set and the
    two coincide, so this is a strict generalisation and not a change to the GRN-500 path.
    """
    mean = np.asarray(predicted_mean, dtype=float).reshape(-1)
    control = np.atleast_2d(np.asarray(control_cells, dtype=float))
    if control.shape[-1] != mean.shape[0]:
        raise ValueError(f"gene counts differ: predicted mean has {mean.shape[0]}, "
                         f"controls have {control.shape[-1]}")
    if n_cells is not None:
        if n_cells < 1:
            raise ValueError(f"a predicted population needs at least one cell, got {n_cells}")
        if rng is None:
            raise ValueError(
                "D-62's subsample must be drawn from the seed's own stream, so `rng` is required "
                "whenever `n_cells` is given: an unseeded draw would make the DE-gene F1 column "
                "irreproducible from the record.")
        replace = n_cells > control.shape[0]
        idx = rng.choice(control.shape[0], size=int(n_cells), replace=replace)
        control = control[idx]
    residuals = control - control.mean(axis=0, keepdims=True)
    return mean[None, :] + residuals


def de_gene_f1_from_mean(predicted_mean: np.ndarray, true_cells: np.ndarray,
                         control_cells: np.ndarray, fdr: float = DE_FDR, *,
                         match_population: bool = False,
                         rng: np.random.Generator | None = None) -> float:
    """`tab:cipe`'s DE-gene F1 for a method whose output is a point (D-38, option (a)).

    The ground-truth set is called on the real perturbed population, exactly as pre-registered;
    only the *predicted* population is synthesised, and identically for all nine method rows.
    `predicted_population_from_mean` documents what that costs.

    `match_population` is **D-62** (instruction 022 §3): the predicted population is subsampled to
    `len(true_cells)`, which is the size the test is meant to be run at. The count comes from
    `true_cells` here rather than from the caller, so the two populations cannot be matched to
    different numbers by a caller that computes it itself. Off by default: GRN-500 keeps D-38's
    published definition.
    """
    n_cells = len(np.atleast_2d(np.asarray(true_cells))) if match_population else None
    predicted = predicted_population_from_mean(predicted_mean, control_cells,
                                               n_cells=n_cells, rng=rng)
    return de_gene_f1(predicted, true_cells, control_cells, fdr)


def f1_from_masks(predicted: np.ndarray, true: np.ndarray) -> float:
    """F1 of two boolean masks, with both-empty defined as 1.0."""
    p, t = np.asarray(predicted, dtype=bool), np.asarray(true, dtype=bool)
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {t.shape}")
    tp = int((p & t).sum())
    if tp == 0:
        return 1.0 if not p.any() and not t.any() else 0.0
    precision = tp / int(p.sum())
    recall = tp / int(t.sum())
    return float(2 * precision * recall / (precision + recall))


# ------------------------------------------------------------------- diversity, effective rank
# ------------------------------------------------------------- pseudobulk, MAE and PDS
# Item M3.5. appendix section Metric definitions: "MAE on log-normalised pseudobulk" and
# "perturbation direction score". They take plain arrays like everything else in this file,
# so `latentflow/envs/perturbseq.py` imports them from here instead of restating them.


def pseudobulk(cells: np.ndarray) -> np.ndarray:
    """The mean log-normalised profile of a condition.

    The appendix measures MAE "on log-normalised pseudobulk", so the mean is taken **after** the
    log, over the already-log1p-ed cells, and not as log of a mean count. The two differ: log is
    concave, so a mean of logs is below the log of the mean, and a metric defined on one is not
    comparable to the other.
    """
    arr = np.asarray(cells, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"need a non-empty (n_cells, n_genes) array, got {arr.shape}")
    return arr.mean(axis=0)


def mae_pseudobulk(predicted: np.ndarray, true_cells: np.ndarray) -> float:
    """Mean absolute error between a predicted profile and a condition's pseudobulk.

    `predicted` is a profile, not a population: a model that outputs cells should be reduced with
    `pseudobulk` first, by the caller, so that the reduction is visible at the call site rather
    than guessed here from the shape.
    """
    p = np.asarray(predicted, dtype=np.float64).ravel()
    t = pseudobulk(true_cells)
    if p.shape != t.shape:
        raise ValueError(f"predicted profile has {p.shape} genes, the data has {t.shape}")
    return float(np.abs(p - t).mean())


def perturbation_discrimination_score(predicted: np.ndarray, candidates: np.ndarray,
                                      true_index: int) -> float:
    """PDS, `app:metrics`: the **rank of the true perturbation among all candidates** by L1.

    `app:metrics` states it as in the Virtual Cell Challenge (`roohani2025vcc`, `liu2025pds`): rank
    every candidate condition's true pseudobulk by its L1 distance to the prediction, and report
    where the true one lands. It asks a question a per-condition error cannot: *is this prediction
    recognisably of THIS perturbation rather than of some other one?* A model that predicts the
    same plausible profile for everything scores well on MAE and badly here.

        PDS = (#candidates strictly closer than the true one + half the ties) / (n - 1)

    **Lower is better.** 0.0 means no candidate is closer than the true one, 1.0 means every one
    is, and 0.5 is the expectation under a random ordering -- which is why the denominator is
    `n - 1` and not `n`, and why ties take half rather than all or nothing (`liu2025pds`; the same
    normalisation is used for the State model, where the raw score "is always between 0 and 1,
    with 0 perfect and 0.5 the expected value for random ordering").

    **The direction and the scaling differ between sources and the paper has to say which it
    uses.** Some report `1 - 2*PDS`, so that higher is better and random sits at 0; others map to
    `[-1, 1]`. This returns the raw normalised rank, in `[0, 1]`, lower better.
    `docs/PAPER_TODO.md` carries the sentence the paper owes.

    `predicted` is a pseudobulk vector, `candidates` is `(n_candidates, n_genes)` of true
    pseudobulks, and `true_index` says which row is the true one. L1 on log-normalised pseudobulk,
    as `app:metrics` specifies -- the distance is **not** a free choice here, and `liu2025pds` is
    cited precisely because it measures how much the choice changes the score.
    """
    p = np.asarray(predicted, dtype=np.float64).ravel()
    c = np.asarray(candidates, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError(f"candidates must be (n_candidates, n_genes), got {c.shape}")
    n = c.shape[0]
    if n < 2:
        raise ValueError(
            f"PDS is a rank among candidates and needs at least two, got {n}. With one candidate "
            f"every prediction ranks first and the metric says nothing.")
    if p.shape[0] != c.shape[1]:
        raise ValueError(f"predicted has {p.shape[0]} genes, candidates have {c.shape[1]}")
    if not 0 <= int(true_index) < n:
        raise ValueError(f"true_index {true_index} is not a row of {n} candidates")

    d = np.abs(c - p[None, :]).sum(axis=1)          # L1 to every candidate
    d_true = d[int(true_index)]
    others = np.delete(d, int(true_index))
    closer = int((others < d_true).sum())
    tied = int((others == d_true).sum())
    return float((closer + 0.5 * tied) / (n - 1))


def shift_cosine(predicted: np.ndarray, true_cells: np.ndarray,
                 control_cells: np.ndarray) -> float:
    """Does the prediction move expression the way the perturbation actually moved it?

    **This is not PDS** and must not fill the PDS column: `app:metrics` defines PDS as a rank among
    candidates (`perturbation_discrimination_score`), and this is a cosine of one condition's shift
    that needs no candidate set at all. It was written here under the name
    `perturbation_direction_score` and VERIFY report 034 found the mismatch; it is kept, renamed,
    as a diagnostic, and it is reported nowhere. If it is ever reported, it needs a DEVIATIONS
    entry first (ORCHESTRATOR instruction 019 section 1).

    The quantity scored is the **change from control**, not the profile. A model that predicts the
    control profile for every perturbation already gets a good MAE -- most genes do not respond to
    most perturbations -- so MAE alone cannot distinguish "learned the perturbation" from "learned
    the mean cell". This is the cosine between the predicted and the true shift:

        cos( predicted - control_mean , true - control_mean )

    It is +1 when the prediction moves every gene in the true proportion, 0 when the shift is
    orthogonal, and negative when it moves the wrong way; it is invariant to the *magnitude* of the
    shift. A prediction identical to the control mean has no direction at all, and that is returned
    as 0.0 rather than as a NaN that would silently disappear from a mean over conditions.
    """
    p = np.asarray(predicted, dtype=np.float64).ravel()
    t = pseudobulk(true_cells)
    c = pseudobulk(control_cells)
    if not (p.shape == t.shape == c.shape):
        raise ValueError(f"shapes disagree: predicted {p.shape}, true {t.shape}, control {c.shape}")
    dp, dt = p - c, t - c
    np_, nt = float(np.linalg.norm(dp)), float(np.linalg.norm(dt))
    if np_ == 0.0 or nt == 0.0:
        return 0.0
    return float(np.dot(dp, dt) / (np_ * nt))


def trajectory_diversity(plans: np.ndarray, n_subactions: int = N_DIVERSITY_SUBACTIONS) -> float:
    """appendix: "Entropy of the empirical distribution of the first three sub-actions over 1,000
    samples from the planner."

    A *sub-action* is one level of the prefix tree, which is time-major and agent-minor, so the
    first three sub-actions of `plans` (n, T, N) are the first three entries of `plan.reshape(-1)`.
    The entropy is of their **joint** empirical distribution, in nats.
    """
    plans = np.asarray(plans)
    if plans.ndim != 3:
        raise ValueError("plans must be (n_samples, T, n_agents)")
    flat = plans.reshape(plans.shape[0], -1)[:, :n_subactions]
    if flat.shape[1] < n_subactions:
        raise ValueError(f"plans have only {flat.shape[1]} sub-actions")
    _, counts = np.unique(flat, axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def trajectory_diversity_report(plans: np.ndarray,
                                n_subactions: int = N_DIVERSITY_SUBACTIONS) -> dict:
    """`trajectory_diversity` plus what a reader needs to know whether it is a measurement.

    **The plug-in entropy of `n` samples cannot exceed `ln(n)`**, and the appendix fixes `n` at
    1,000, so this estimator is capped at `ln(1000) = 6.9078` nats however diverse the planner is.
    On GRN-500 that cap bites hard: the first three sub-actions range over `501^3` values, so a
    *uniform* policy's true entropy is `3 ln 501 = 18.65` nats and it measures 6.9078. Measured
    over 1,000 samples at a few supports (build report 060 section 3):

        true  2.08 -> 2.07   true  6.91 -> 6.31   true 13.82 -> 6.91
        true  3.30 -> 3.28   true  8.99 -> 6.81   true 18.65 -> 6.9078

    So the column tracks the truth up to about 5 nats and saturates above about 9. That is not a
    bug and not a reason to change the metric, which is pre-registered: the column exists to catch
    a **collapsed** planner, and a collapsed planner reads low, which is exactly the regime where
    the estimator is accurate. What it cannot do is rank two healthy planners, and nothing in the
    number itself says which regime it is in.

    So the flag travels with the value, as E5's float32-resolution flag does for the same reason
    (VERIFY 054 note 1): `distinct` is how many of the `n` sampled prefixes were unique, and at
    `distinct == n` every sample was unique, the value IS `ln(n)` exactly, and it is a **lower
    bound** rather than a measurement.
    """
    plans = np.asarray(plans)
    value = trajectory_diversity(plans, n_subactions=n_subactions)
    flat = plans.reshape(plans.shape[0], -1)[:, :n_subactions]
    distinct = len(np.unique(flat, axis=0))
    n = int(plans.shape[0])
    ceiling = float(np.log(n)) if n > 0 else float("nan")
    return {
        "trajectory_diversity": value,
        "trajectory_diversity_distinct": float(distinct),
        "trajectory_diversity_ceiling": ceiling,
        "trajectory_diversity_n_samples": float(n),
        # Every sampled prefix unique: the estimator is censored and the value is a lower bound.
        "trajectory_diversity_at_ceiling": float(distinct == n),
    }


# The capacity parameter of the excitation score, `gamma` in eq. (3) of SADL (arXiv:2611.21596v2).
# Their Table 7 uses 9 for every reported control experiment; it is a module constant rather than a
# literal so that a figure quoting the score can name the value it was computed at. The score is
# NOT invariant to it: gamma sets how hard the normalising term in the denominator works, so two
# excitation numbers at different gammas are not comparable.
GAMMA_EXC = 9.0
# The energy floor of their eq. (2), and **it is not used as a floor here**. At our scales it would
# swallow the records this score was added for: a latent at a per-dimension std of 3.3e-5 -- the ten
# SIGReg-WM PushT-2 finals -- has a mean energy near 1.1e-9, three decades under this value, so the
# floored form returns the same 0.0 for a structureless near-zero latent and a perfectly structured
# one. That is ESC-022's fault exactly: a statistic that becomes a data-independent constant over
# the regime being studied. The appendix's own invariance claim is stated "whenever the energy floor
# is inactive", so computing the score unfloored wherever the energy is positive is the form that
# keeps the property the score is wanted for. The constant is kept, and reported through
# `excitation_energy_floor_active`, so a comparison with a number from the paper can see whether
# their implementation would have floored it.
EPS_EXC = 1e-6


def centered_effective_rank(embeddings: np.ndarray) -> float:
    """`effective_rank` of the embeddings with their batch mean removed.

    **This exists because `effective_rank` does not remove it, and the difference is one-sided.**
    That function is the exponentiated entropy of the singular values of the matrix as it stands,
    so a component shared by every sample is a rank-one direction with a large singular value and
    drives the score DOWN -- it can make a healthy representation read as collapsed and can never
    do the reverse. Measured at d = 128 with the sample variation held fixed and perfectly
    isotropic, only a shared offset varying: the uncentered score falls 127.5 -> 127.4 -> 112.8 ->
    25.7 at offsets 0, 0.1, 1 and 10, while this one reads 127.5 at every offset. D-53(b)'s floor
    of 0.1*d is applied to the uncentered form, so part of what it screens on is the latent's
    offset and not the number of directions in use.

    Reported beside `effective_rank` and never in place of it: every committed number, every floor
    and every `tab:collapse` cell is the uncentered form, and `tests/test_metrics.py` pins it.
    """
    x = np.asarray(embeddings, dtype=float)
    if x.ndim != 2:
        raise ValueError("embeddings must be (batch, d)")
    return effective_rank(x - x.mean(axis=0, keepdims=True))


def excitation(embeddings: np.ndarray, gamma: float = GAMMA_EXC) -> float:
    """`F_exc` of SADL eq. (3): how much of a representation is sample variation, in [0, 1].

        F_exc(U) = log det(I + gamma * Sigma_U / e_U) / (m * log(1 + gamma * d / m))

    with `Sigma_U` the sample covariance, `e_U` the **uncentered** mean energy per coordinate and
    `m = min(d, N - 1)`. It is 1 exactly when the batch is as isotropic as its rank permits, and it
    falls both when a component shared by every sample dominates the energy (through `e_U`, which
    the centering in `tr(Sigma)` would otherwise hide) and when the variation concentrates in a few
    directions. One score for the two failure modes, which is the property the paper's Appendix A
    establishes and the reason it is preferred here to reporting `var_fraction` alone.

    Scale and orthogonally invariant at every positive scale, because the energy floor of the
    paper's implementation is not applied (see EPS_EXC). **There is deliberately no `eps`
    parameter**: one was here and was never read, so a caller reaching for the paper's floored form
    would have been handed the unfloored one with nothing raised. The constant reaches only
    `excitation_energy_floor_active`, which reports whether their implementation would have floored
    the value without changing ours. Both invariances are asserted in
    `tests/test_latent_geometry.py` rather than taken on trust, because the normalisation by `e_U`
    is what makes this a different quantity from an uncentered coding rate, whose value stays
    positive on a constant representation where this one is 0.
    """
    x = np.asarray(embeddings, dtype=float)
    if x.ndim != 2:
        raise ValueError("embeddings must be (batch, d)")
    n, d = x.shape
    if n < 2:
        raise ValueError(f"excitation needs at least two samples, got {n}")
    e = float((x ** 2).sum()) / (n * d)
    if e <= 0.0:
        # Exactly zero, where the ratio is undefined rather than small. 0.0 is the limit and the
        # honest reading: there is no sample variation to measure. EPS_EXC is deliberately NOT
        # the test here, and is not an argument of this function -- see EPS_EXC.
        return 0.0
    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / n
    m = min(d, n - 1)
    ev = np.linalg.eigvalsh(cov / e)
    num = float(np.log1p(gamma * np.clip(ev, 0.0, None)).sum())
    return num / (m * math.log1p(gamma * d / m))


def mean_sample_cosine(embeddings: np.ndarray) -> float:
    """Mean off-diagonal cosine between samples -- the paper's `cos`, near 1 under a shared component.

    Computed from the sum of the unit-normalised rows rather than from the N x N matrix of pairs:
    `(||sum_i u_i||^2 - N) / (N (N - 1))` is the same number and is linear in memory, which matters
    because `latent_health` runs this on up to 5,000 samples. The identity is asserted against the
    pairwise form in `tests/test_latent_geometry.py`, since a drift between them would be silent.
    """
    x = np.asarray(embeddings, dtype=float)
    if x.ndim != 2:
        raise ValueError("embeddings must be (batch, d)")
    n = x.shape[0]
    if n < 2:
        raise ValueError(f"mean_sample_cosine needs at least two samples, got {n}")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    # A row that is exactly zero has no direction; it contributes 0 to every pair it is in, which
    # is what dividing by a floored norm gives.
    u = x / np.maximum(norms, 1e-30)
    total = float((u.sum(axis=0) ** 2).sum())
    return (total - n) / (n * (n - 1))


def latent_geometry(embeddings: np.ndarray, prefix: str = "") -> dict:
    """The shared-component diagnostics for one latent, under `prefix`-ed names.

    Added 2026-12-30 after reading SADL (arXiv:2611.21596v2) against our own code and records. The
    paper's claim is that a Demand Regularizer on an endpoint leaves a component shared by every
    sample unconstrained; our `WorldModel.vc_loss` centers its input on its first line, so the same
    invariance holds here with the identity in place of their projector Jacobian -- measured, the
    term's value is identical to eight digits and its gradient along that direction is at float32
    noise, for offsets of 0, 1, 10 and 100. None of these numbers was recorded by any run.

    `mean_energy` is the uncentered mean energy per coordinate, `var_fraction` the share of it
    carried by sample variation (`f` in the paper), `mean_norm` the length of the batch mean.
    `mean_energy` is also the only field here that moves with the latent's SCALE: `effective_rank`
    normalises its singular values by their sum and so cannot see the scale at all, which is why a
    rank cell says nothing about collapse without one of these beside it.
    """
    x = np.asarray(embeddings, dtype=float)
    n, d = x.shape
    e = float((x ** 2).sum()) / (n * d)
    tr = float(x.var(axis=0, ddof=0).sum())
    mu = x.mean(axis=0)
    return {f"{prefix}mean_energy": e,
            f"{prefix}mean_norm": float(np.linalg.norm(mu)),
            # Guarded, not floored: a zero denominator here would be a latent of exactly zero, and
            # 0.0 is then the right reading of "no energy is sample variation", not an error.
            f"{prefix}var_fraction": (tr / (d * e)) if e > 0 else 0.0,
            f"{prefix}excitation": excitation(x),
            # Whether the paper's own energy floor would have been active at this scale. Carried
            # beside the score, never applied to it, so a comparison with one of their figures can
            # tell whether the two were computed on the same side of it.
            f"{prefix}excitation_energy_floor_active": bool(e < EPS_EXC),
            f"{prefix}centered_effective_rank": centered_effective_rank(x),
            f"{prefix}mean_cosine": mean_sample_cosine(x)}


def effective_rank(embeddings: np.ndarray) -> float:
    """appendix: "exp of the entropy of the normalised singular values of a 4096 x d batch".

    The collapse check: `d` for a batch whose singular values are all equal, 1 for a rank-one
    batch. Normalised means the singular values are divided by their sum, so they are a
    distribution; the entropy is in nats and the exponential puts the answer back in units of
    dimensions.
    """
    x = np.asarray(embeddings, dtype=float)
    if x.ndim != 2:
        raise ValueError("embeddings must be (batch, d)")
    s = np.linalg.svd(x, compute_uv=False)
    total = s.sum()
    if total <= 0:
        return 0.0
    p = s / total
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def centered_singular_spectrum(embeddings: np.ndarray) -> list[float]:
    """The centred singular values, normalised by their sum: the whole shape behind a rank cell.

    `effective_rank` is one number summarising this vector, and one number is why the rank argument
    has run for two weeks without settling -- a batch whose variation sits in three directions and
    one whose variation is spread evenly can read the same once the entropy is exponentiated, and
    no record holds anything that could tell them apart. This is 128 floats and one SVD on a
    validation batch, it is computed from the same matrix `effective_rank` already builds, and it
    answers the question directly rather than through a statistic.

    **Centred**, because the uncentered spectrum's leading value is the batch mean -- a component
    shared by every sample, which is exactly the thing SADL says a regulariser on an endpoint
    leaves free, and which makes the uncentered rank read about 126 of 128 on pure noise (F-29).

    Normalised by the sum rather than returned raw so it can be read across arms of different latent
    scales, with the caveat that normalising is also what makes it blind to scale: a latent shrunk
    to zero has the spectrum of whatever noise remains. Read it beside `per_dim_std`, never alone.
    """
    x = np.asarray(embeddings, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D batch, got shape {x.shape}")
    if x.shape[0] < 2:
        raise ValueError(f"centring needs at least two samples, got {x.shape[0]}: with one sample "
                         "the centred matrix is exactly zero and the spectrum would be all zeros, "
                         "which is indistinguishable from total collapse")
    s = np.linalg.svd(x - x.mean(axis=0, keepdims=True), compute_uv=False)
    total = float(s.sum())
    if total <= 0.0:
        return [0.0] * int(s.size)
    return [float(v) for v in (s / total)]

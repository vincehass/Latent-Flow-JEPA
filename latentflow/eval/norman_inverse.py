"""The inverse combinatorial perturbation task on Norman 2019, and the controls it owes.

`docs/RULES.md` Part B states the task: a held-out dual perturbation's measured expression profile
is the target, and a method chooses which pair of genes to perturb. This module is the construction
and the scoring; it knows nothing about how a choice was made, so every policy -- ours, a baseline,
the oracle, the floor -- is scored by identical code on identical populations.

**Why the cells are split in half.** If the target profile came from the same cells that define a
candidate's entry in the library, the oracle would read its own answer key and score an exact zero,
and R3's ceiling would measure nothing at all. So every measured condition's cells are split once,
by a seeded draw, into two disjoint halves: half A defines the target when that condition is the
episode, half B defines its library entry. No policy ever sees the cells that made the target, and
the episode's own pair is therefore **not** free -- `true_pair` below is the irreducible split-half
noise and is the real best-case, which the oracle can beat only by luck.

**Which candidates.** The action space holds `1 + 105 + C(105, 2) = 5,566` sets, but an unmeasured
one has no outcome for *any* scorer, the oracle included, so the distance-based controls run over
the 236 measured conditions and bound the measured sub-problem. A method that predicts an unmeasured
pair's profile -- the additive baseline does -- can be ranked over the whole space as well, and
`rank_over` takes whichever candidate list it is given so the two readings never come from two
different pieces of code.

**What a policy is scored on.** The measured outcome of the plan it picked, never the outcome its
own model predicted. A policy that believes a wrong pair will hit the target is wrong by exactly the
distance its pick actually lands at, which is the only comparison that puts it in the same column as
the oracle.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from latentflow.envs.perturbseq import Norman2019
from latentflow.utils.seed import make_rng

# The primary quantity (R9): top-1 retrieval of the held-out dual, paired per episode. The distance
# columns are reported beside it because a policy can miss the true pair and still land close, and
# a reader is entitled to both.
METRIC_NAMES = ("top1", "top5", "normalised_rank", "achieved_distance")


@dataclass(frozen=True)
class InverseSplit:
    """One seeded split-half construction of the whole dataset.

    `target[c]` and `library[c]` are disjoint halves of condition `c`'s cells, as pseudobulk.
    `episodes` are the measured duals, each of which is a target exactly once.

    **Two library arrays, because two jobs want opposite things, and conflating them biased us
    twice in a row.** `library` is half-cell for EVERY condition: it is what the oracle ranks and
    what a policy's pick is scored against, and those want every candidate carrying the SAME
    noise — an episode's own entry half-cell while its competitors are whole-cell puts the noise
    on exactly the right answer and depresses the ceiling. `whole` is every cell of a condition:
    it is what the additive baseline builds its prediction from, and that wants as little noise as
    possible, since a single is never an episode and so leaks nothing. **`whole` must never be
    read for an episode** — `whole_for` refuses it.
    """

    seed: int
    conditions: tuple[tuple[str, ...], ...]
    episodes: tuple[tuple[str, ...], ...]
    target: np.ndarray                 # (n_episodes, n_genes)
    library: np.ndarray                # (n_conditions, n_genes), HALF-cell, noise-matched
    whole: np.ndarray                  # (n_conditions, n_genes), ALL cells; never for an episode
    control_mean: np.ndarray           # (n_genes,)
    n_cells: tuple[int, ...]           # cells per condition, in `conditions` order

    def whole_for(self, condition) -> np.ndarray:
        """Every cell of a condition that is NOT an episode. Refuses an episode."""
        key = tuple(sorted(condition))
        if key in set(self.episodes):
            raise ValueError(
                f"{key} is an episode, so its whole-cell profile contains the cells that made its "
                f"own target; nothing but the oracle's half-cell library entry may see them")
        return self.whole[self.index_of(key)]

    def index_of(self, condition) -> int:
        return self.conditions.index(tuple(sorted(condition)))

    def own_indices(self) -> np.ndarray:
        """Where each episode's own pair sits in the library."""
        return np.array([self.index_of(c) for c in self.episodes], dtype=np.int64)


def build_split(data: Norman2019, seed: int, held_out_fraction: float = 1.0) -> InverseSplit:
    """Choose which duals are episodes, then split only those conditions' cells in half.

    `held_out_fraction` < 1 keeps only that share of the duals as episodes. PerturBench's combo
    split, which `docs/RULES.md` Part B adopts, trains on all singles and 30 % of the duals and
    holds out the remaining 70 %; the episodes are then the held-out duals alone, and an arm may
    train on the other 30 %, which is what a baseline such as GEARS needs and what makes our
    protocol comparable with the literature's. **The candidate library carries all 236 measured
    conditions**, because the oracle is the ceiling and is defined as the scorer that reads the
    measured outcome; `arm_training_view` is what keeps an arm away from an episode's cells.

    **Only an EPISODE is split.** The half-split exists for exactly one purpose: to stop a policy
    reading the cells that made its own target. A condition that is never a target has no such
    cells, so halving it buys nothing and costs precision -- and it does not cost it evenly. The
    first version halved everything, which handicapped **the additive baseline**, whose whole
    prediction is built from singles, while leaving the oracle's dual entries untouched. That made
    our bar weaker than the data supports: whole singles lift additive from 0.5761 to 0.6304 top-1
    on the combo split and cut the room above it from +0.2500 to +0.1957. Tightened here before any
    arm was trained or scored, which is when a bar may still be moved (D-89).
    """
    conditions = tuple(data.conditions())
    rows = {c: np.array([i for i, p in enumerate(data.perturbations) if p == c], dtype=np.int64)
            for c in conditions}
    duals = [c for c in conditions if len(c) == 2]
    if not duals:
        raise ValueError("no double perturbations: this dataset has no inverse task")
    if not 0.0 < float(held_out_fraction) <= 1.0:
        raise ValueError(f"held_out_fraction must be in (0, 1], got {held_out_fraction}")
    if float(held_out_fraction) >= 1.0:
        episodes = tuple(duals)
    else:
        # The draw depends on the count as well as the seed, so an episode set is part of every
        # figure it produces (R9) and is written into the record rather than implied by the seed.
        rng = make_rng(int(seed), "norman-inverse-heldout", f"{float(held_out_fraction):.4f}")
        n_held = max(1, round(float(held_out_fraction) * len(duals)))
        episodes = tuple(duals[i] for i in sorted(rng.permutation(len(duals))[:n_held].tolist()))

    thin = [c for c in episodes if len(rows[c]) < 2]
    if thin:
        raise ValueError(
            f"{len(thin)} episodes have fewer than 2 cells, so they cannot be split in half; the "
            f"construction would hand the oracle its own answer key for those episodes")

    thin_all = [c for c in conditions if len(rows[c]) < 2]
    if thin_all:
        raise ValueError(f"{len(thin_all)} conditions have fewer than 2 cells and cannot be split")
    target, library, whole = [], [], []
    for c in conditions:
        # One rng per condition, keyed by the condition's own name rather than by its position, so
        # that adding a condition cannot move which cells an unrelated one drew.
        rng = make_rng(int(seed), "norman-inverse-split", "+".join(c))
        idx = rows[c].copy()
        rng.shuffle(idx)
        half = len(idx) // 2
        target.append(data.expression[idx[:half]].mean(axis=0).astype(np.float64))
        library.append(data.expression[idx[half:]].mean(axis=0).astype(np.float64))
        whole.append(data.expression[rows[c]].mean(axis=0).astype(np.float64))
    target = np.stack(target)
    library = np.stack(library)
    whole = np.stack(whole)
    ep_rows = np.array([conditions.index(c) for c in episodes], dtype=np.int64)
    return InverseSplit(
        seed=int(seed), conditions=conditions, episodes=episodes,
        target=target[ep_rows], library=library, whole=whole,
        control_mean=data.expression[data.control_mask()].mean(axis=0).astype(np.float64),
        n_cells=tuple(len(rows[c]) for c in conditions))


def arm_training_view(data: Norman2019, split: InverseSplit) -> Norman2019:
    """The dataset an ARM may be trained on: every cell of every condition that is not an episode.

    **An arm must never see an episode's cells, in EITHER half.** The library half of an episode is
    in `split.library` because the ORACLE is the ceiling by definition -- it is allowed to look up
    the answer. An arm that reached the ceiling by having been trained on those same cells has not
    solved the task, it has memorised it, and nothing downstream would show the difference: the leak
    makes the arm look good rather than broken.

    So this is stricter than "the library half". It drops BOTH halves of every episode and keeps
    everything else whole -- the controls, the singles, and the duals that the combo split leaves
    trainable. Those are not any episode's measurement, so halving them would cost the arm data
    without closing any leak.

    Returns a `Norman2019`, so every existing training path consumes it unchanged and no training
    code learns about this construction.
    """
    held = set(split.episodes)
    keep = np.array([i for i, p in enumerate(data.perturbations) if tuple(sorted(p)) not in held
                     or not p], dtype=np.int64)
    if keep.size == 0:
        raise ValueError("every cell belongs to an episode, so there is nothing an arm may train "
                         "on; at held_out_fraction 1.0 with no singles this is expected and the "
                         "arm is not runnable on that construction")
    return replace(
        data,
        expression=np.ascontiguousarray(data.expression[keep]),
        perturbations=tuple(data.perturbations[int(i)] for i in keep),
        provenance={**data.provenance,
                    "norman_inverse_arm_view": {"seed": int(split.seed),
                                                "episodes_withheld": len(split.episodes)}},
    )


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise L2, `(len(a), len(b))`, via the expanded form.

    The direct `a[:, None, :] - b[None, :, :]` is 26.6 GiB at 131 episodes x 5,460 candidates x
    5,000 genes, which is the whole reason this is not written the obvious way. `maximum(..., 0)`
    guards the cancellation that makes a near-zero squared distance come out slightly negative. A row
    against itself comes back at 0 to within ~1e-7 rather than exactly 0, which is the price.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sq = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2.0 * (a @ b.T)
    return np.sqrt(np.maximum(sq, 0.0))


def additive_profiles(split: InverseSplit, data: Norman2019, plans) -> np.ndarray:
    """Predict each plan additively from its genes' single-perturbation effects.

    `control + sum_g (single_g - control)`, with every single read off **all** of that single's
    cells. A single is never an episode, so its whole-cell mean contains nobody's target and leaks
    nothing; halving it only made the bar noisier, and a noisier bar is a lower one. The baseline
    never touches a dual's measurement and is available on all 5,460 pairs rather than the 131
    that were run. This is the inverse twin of PerturBench's finding that most dual effects on
    this dataset are close to linear and that simple baselines are competitive with GEARS and
    Biolord on the forward map.
    """
    delta = {c[0]: split.whole_for(c) - split.control_mean
             for c in split.conditions if len(c) == 1}
    out = []
    for plan in plans:
        p = split.control_mean.copy()
        for g in plan:
            if g not in delta:
                raise KeyError(f"{g} has no measured single, so no additive prediction exists "
                               f"for a plan containing it")
            p = p + delta[g]
        out.append(p)
    return np.stack(out) if out else np.zeros((0, data.n_genes))


def all_pairs(split: InverseSplit) -> list[tuple[str, ...]]:
    """Every pair of the genes that have a measured single: the predictable action space."""
    genes = sorted(c[0] for c in split.conditions if len(c) == 1)
    return [tuple(sorted(p)) for p in combinations(genes, 2)]


def score_ranking(scores: np.ndarray, split: InverseSplit, plans,
                  achieved_against: np.ndarray | None = None) -> dict:
    """Score one policy from its `(n_episodes, n_plans)` scores, lower meaning better.

    `plans` is what the columns of `scores` are. `achieved_against` is the measured-outcome
    distance matrix over the same plans, used for the achieved-distance column; a plan nobody
    measured contributes `nan` there and is counted, rather than being scored as a miss.
    """
    scores = np.asarray(scores, dtype=np.float64)
    keys = [tuple(sorted(p)) for p in plans]
    pos = {k: i for i, k in enumerate(keys)}
    ep = np.arange(len(split.episodes))
    own = np.array([pos.get(tuple(sorted(c)), -1) for c in split.episodes])
    if np.any(own < 0):
        missing = int((own < 0).sum())
        raise ValueError(f"{missing} episodes' own pair is not among the plans, so their rank is "
                         f"not defined; a candidate set that omits the answer scores every policy "
                         f"as if it had been asked a different question")
    order = np.argsort(scores, axis=1, kind="stable")
    rank = np.empty(len(ep), dtype=np.int64)
    for i in ep:
        rank[i] = int(np.flatnonzero(order[i] == own[i])[0])
    pick = order[:, 0]
    out = {
        "top1": (rank == 0).astype(float),
        "top5": (rank < 5).astype(float),
        "normalised_rank": rank / (len(keys) - 1),
    }
    if achieved_against is not None:
        out["achieved_distance"] = np.asarray(achieved_against, dtype=np.float64)[ep, pick]
    out["_rank"] = rank.astype(float)
    out["_pick"] = pick.astype(float)
    return out


def bootstrap_ci(values, seed: int, n: int = 10000, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap of the mean over episodes. Paired comparisons resample the difference."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    draws = np.sort(x[rng.integers(0, x.size, size=(n, x.size))].mean(axis=1))
    return float(draws[int(alpha / 2 * n)]), float(draws[int((1 - alpha / 2) * n)])

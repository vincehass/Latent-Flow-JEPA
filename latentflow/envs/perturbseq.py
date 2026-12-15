"""Norman et al. 2019 Perturb-seq (item M3.5). CRISPRa in K562. appendix: "~110k cells, 287 perturbations
over 112 genes". SCANPY: drop cells < 1,000 counts, normalise to 10,000, log1p, top 5,000 HVGs. Prediction
split: combos held out in 3 strata (both/one/neither single seen), 5 random splits. Planning: choose <=2
genes (T=2), only measured plans scored.

**The measured dataset is smaller than that sentence says**, and the measured figures are the ones
used: 111,445 cells, 105 perturbed genes, 236 perturbations (105 singles + 131 doubles) and 11,855
controls, from GSE133344 at commit-time (see `docs/DEVIATIONS.md`). 105/131/236 are the counts
Norman 2019 is usually cited with. The appendix's 287 is reproducible as the number of *distinct
guide-identity strings* that are not pure negative controls, 286, plus the control class: it counts
six replicate-suffixed labels (`TGFBR2_IGDCC3__TGFBR2_IGDCC3_2`) as conditions of their own instead
of as second guides against a pair already in the list. No count here is reconciled to the appendix;
`scripts/preprocess_norman.py` reports what it read.

Everything here is about a dataset that already exists, which makes it a different kind of module
from `grn.py`: there is no simulator to call and no plan that can be rolled out. A perturbation is
either **measured** -- the authors assayed it and we have its cells -- or it is not, and nothing can
be scored about one that is not. That single fact shapes the three pieces below.

* `Norman2019` holds the processed matrix: log-normalised expression, one row per cell, with each
  cell's perturbation set. It is loaded from what `scripts/preprocess_norman.py` wrote, never
  recomputed here, because the preprocessing is ~10 minutes over a 1.1 GB matrix and its output is
  the thing every split and metric is defined on.
* `prediction_splits` holds out **combinations** in three strata and nothing else. The strata are
  the appendix's: a held-out double A+B where **both** A and B are seen as singles in training,
  where **one** is, and where **neither** is. They are strictly harder in that order and the paper
  reports them separately, so a split that mixed them would make the headline number an average
  over three different questions.
* `PlanningTask` scores a plan only if the plan is a measured perturbation. The action space is
  "choose at most 2 genes", which over the 105 perturbed genes is 1 + 105 + 5,460 = 5,566 sets; the
  authors measured 236 of them, plus the control. A planner that proposes any of the other 5,329 has
  proposed something whose outcome is unknown, and the honest score for it is not zero -- it is
  undefined. `score_plan` returns None and `retrieval_metrics` ranks only over the measured set,
  which is what "only measured plans scored" means.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# `pseudobulk` -- and with it MAE and PDS -- lives in `latentflow/eval/metrics.py`, with every other
# metric, and is imported here rather than defined twice: `metrics.py` is what make_tables.py reads and
# what the protocol's "never write a second implementation" rule is about. The direction is
# envs -> eval, which is safe because `latentflow/eval/metrics.py` imports nothing from this
# package; `latentflow/eval/episodes.py` goes the other way, and neither module imports the other.
from ..eval.metrics import pseudobulk
from ..utils.seed import make_rng

__all__ = [
    "CONTROL",
    "HVG_COUNT",
    "MIN_COUNTS_PER_CELL",
    "NORMALISE_TOTAL",
    "N_PREDICTION_SPLITS",
    "STRATA",
    "Norman2019",
    "PlanningTask",
    "PredictionSplit",
    "load_norman2019",
    "perturbation_mean_baseline",
    "prediction_splits",
    "pseudobulk",
]

# `app:tasks`, verbatim: "drop cells < 1,000 counts, normalise to 10,000, log1p, top 5,000 HVGs".
MIN_COUNTS_PER_CELL = 1000
NORMALISE_TOTAL = 10_000.0
HVG_COUNT = 5000
N_PREDICTION_SPLITS = 5          # "5 random splits"
MAX_PERTURBED_GENES = 2          # "choose <=2 of 112 genes (T=2)"

# The unperturbed population. Norman's negative-control guides are labelled NegCtrl in
# `guide_identity`; every DE test is against these cells, so they are kept and never counted as a
# perturbation.
CONTROL = "control"

# The three strata, in the order the appendix reports them, which is also hardest-last.
STRATA = ("both_singles_seen", "one_single_seen", "neither_single_seen")


@dataclass(frozen=True)
class Norman2019:
    """The processed dataset. One row of `expression` per cell, log-normalised, HVG-restricted.

    `perturbations` is one entry per cell: a tuple of gene names, empty for a control cell. Tuples
    rather than a label string because a double perturbation is a *set* -- "A+B" and "B+A" are the
    same experiment, and the authors' label order is not canonical.
    """

    expression: np.ndarray                 # (n_cells, n_hvg) float32, log1p of CP10K
    perturbations: tuple[tuple[str, ...], ...]
    genes: tuple[str, ...]                 # the HVG names, columns of `expression`
    perturbed_genes: tuple[str, ...]       # the genes that are ever perturbed (the 112)
    provenance: dict

    def __post_init__(self) -> None:
        if self.expression.ndim != 2:
            raise ValueError(f"expression must be 2-D, got {self.expression.shape}")
        if len(self.perturbations) != self.expression.shape[0]:
            raise ValueError(
                f"{len(self.perturbations)} perturbation labels for "
                f"{self.expression.shape[0]} cells")
        if len(self.genes) != self.expression.shape[1]:
            raise ValueError(
                f"{len(self.genes)} gene names for {self.expression.shape[1]} columns")

    @property
    def n_cells(self) -> int:
        return int(self.expression.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.expression.shape[1])

    def control_mask(self) -> np.ndarray:
        return np.array([len(p) == 0 for p in self.perturbations], dtype=bool)

    def conditions(self) -> list[tuple[str, ...]]:
        """Every measured perturbation set, controls excluded, in a stable order.

        Sorted, not insertion-ordered: the order decides which condition is `index 0` in every
        split and every retrieval ranking, and insertion order depends on how the matrix was read.
        """
        return sorted({p for p in self.perturbations if p})

    def cells_for(self, condition: tuple[str, ...]) -> np.ndarray:
        """The rows for one condition. `()` is the control population."""
        key = tuple(sorted(condition))
        idx = [i for i, p in enumerate(self.perturbations) if p == key]
        if not idx:
            raise KeyError(
                f"{key} is not a measured perturbation. The authors assayed "
                f"{len(self.conditions())} of the {n_candidate_plans(len(self.perturbed_genes))} "
                f"sets of at most {MAX_PERTURBED_GENES} genes, and nothing can be scored about one "
                f"they did not.")
        return self.expression[np.asarray(idx, dtype=np.int64)]

    def singles(self) -> list[tuple[str, ...]]:
        return [c for c in self.conditions() if len(c) == 1]

    def doubles(self) -> list[tuple[str, ...]]:
        return [c for c in self.conditions() if len(c) == 2]


def n_candidate_plans(n_perturbed_genes: int) -> int:
    """How many plans the action space holds: the empty set, every single, every unordered pair."""
    n = int(n_perturbed_genes)
    return 1 + n + n * (n - 1) // 2


def perturbation_mean_baseline(data: Norman2019, train_conditions) -> np.ndarray:
    """The mean of every training perturbation's pseudobulk: Main-5's "mean baseline".

    Not the control mean and not the mean over cells. Over *conditions*, each weighted equally, so
    a perturbation the authors happened to sequence 800 cells of does not outvote one with 90. The
    point of this baseline is to be the best prediction available to something that has learned
    nothing about which perturbation it was asked about, and under-weighting the rare conditions
    would make it quietly better than that.
    """
    conds = [tuple(sorted(c)) for c in train_conditions]
    if not conds:
        raise ValueError("the mean baseline needs at least one training condition")
    return np.mean([pseudobulk(data.cells_for(c)) for c in conds], axis=0)


@dataclass(frozen=True)
class PredictionSplit:
    """One of the five random splits: which doubles are held out, and in which stratum.

    `held_out` maps a stratum name to the conditions in it. The three strata partition the held-out
    doubles; `train_conditions` is everything else, singles included.
    """

    index: int
    seed: int
    train_conditions: tuple[tuple[str, ...], ...]
    held_out: dict
    train_singles: tuple[tuple[str, ...], ...]

    def all_held_out(self) -> list[tuple[str, ...]]:
        return [c for s in STRATA for c in self.held_out.get(s, ())]

    def stratum_of(self, condition) -> str | None:
        key = tuple(sorted(condition))
        for s in STRATA:
            if key in self.held_out.get(s, ()):
                return s
        return None


def stratify(double, train_single_genes) -> str:
    """Which stratum a held-out double belongs to: how many of its genes are seen as singles."""
    seen = sum(1 for g in double if g in train_single_genes)
    if seen == 2:
        return "both_singles_seen"
    if seen == 1:
        return "one_single_seen"
    return "neither_single_seen"


def prediction_splits(data: Norman2019, n_splits: int = N_PREDICTION_SPLITS,
                      held_out_fraction: float = 0.2,
                      base_seed: int = 0) -> list[PredictionSplit]:
    """The 3 strata x 5 random splits of the appendix.

    Only **doubles** are ever held out. Holding out a single would remove a gene's marginal from
    training entirely, and the three strata are defined by how many of a double's genes appear as
    training singles -- so a split that also held out singles would be changing the thing that
    defines its own strata.

    The stratum is computed from each split's own training singles, not from the full dataset, so
    `neither_single_seen` is a real stratum and not an artefact: a double can land there only
    because this split removed both of its genes' singles from... nothing, since singles are never
    removed. In Norman 2019 every double's genes do appear as singles, so `neither_single_seen` and
    `one_single_seen` come out **empty** on this dataset. That is reported, not hidden: the strata
    are the appendix's and the dataset is what it is, and an empty stratum is a `\\TBD` row rather
    than a zero.
    """
    doubles = data.doubles()
    if not doubles:
        raise ValueError("no double perturbations: this dataset cannot be split by combination")
    out = []
    for k in range(int(n_splits)):
        seed = base_seed + k
        rng = make_rng(seed, "perturbseq-prediction-split")
        order = rng.permutation(len(doubles))
        n_held = max(1, round(held_out_fraction * len(doubles)))
        held_idx = set(order[:n_held].tolist())
        held = [doubles[i] for i in sorted(held_idx)]
        train = [c for c in data.conditions() if c not in set(held)]
        train_singles = tuple(c for c in train if len(c) == 1)
        # This split's own training singles, which is what the stratum is defined against. On
        # Norman 2019 it equals the whole dataset's singles, because only doubles are ever held
        # out -- but reading it off `train_singles` is what makes that an observation about the
        # dataset rather than an assumption baked into the stratification.
        split_single_genes = {c[0] for c in train_singles}
        buckets: dict = {s: [] for s in STRATA}
        for d in held:
            buckets[stratify(d, split_single_genes)].append(d)
        out.append(PredictionSplit(
            index=k, seed=seed, train_conditions=tuple(train),
            held_out={s: tuple(v) for s, v in buckets.items()},
            train_singles=train_singles))
    return out


@dataclass(frozen=True)
class PlanningTask:
    """Choose at most two of the perturbed genes to reach a target profile. T = 2.

    The action space is every set of at most `MAX_PERTURBED_GENES` genes, and almost all of it is
    unmeasured. `score_plan` therefore returns **None** for an unmeasured plan rather than a bad
    score: a planner that proposes one has not failed, it has proposed an experiment nobody ran, and
    scoring that as a miss would reward planners that stay inside the measured set for reasons
    unrelated to the target.
    """

    data: Norman2019
    target: np.ndarray
    target_condition: tuple[str, ...]

    def candidates(self) -> list[tuple[str, ...]]:
        """Every plan the action space allows, measured or not."""
        genes = list(self.data.perturbed_genes)
        out: list[tuple[str, ...]] = [()]
        out += [(g,) for g in genes]
        out += [tuple(sorted((a, b))) for i, a in enumerate(genes) for b in genes[i + 1:]]
        return out

    def measured(self) -> set:
        return set(self.data.conditions())

    def score_plan(self, plan) -> float | None:
        """Distance from this plan's measured outcome to the target, or None if unmeasured."""
        key = tuple(sorted(plan))
        if key not in self.measured():
            return None
        return float(np.linalg.norm(pseudobulk(self.data.cells_for(key)) - self.target))

    def retrieval_metrics(self, ranking, k_values=(1, 5)) -> dict:
        """top-1 / top-5 retrieval and the distance of the best-ranked measured plan.

        `ranking` is the planner's proposed plans, best first. Unmeasured proposals are **dropped**
        before ranking rather than counted as wrong, for the reason in the class docstring; how many
        were dropped is reported, because a planner that proposed 4,000 unmeasured sets to get five
        measured ones has not solved the same problem as one whose first five were all measured.
        """
        measured = self.measured()
        # Materialised once. `ranking` is allowed to be any iterable, and the previous version asked
        # it for its length twice after already iterating it, which reads as 0 proposals from a
        # generator -- silently turning every retrieval number into a vacuous one.
        proposed = [tuple(sorted(p)) for p in ranking]
        kept = [p for p in proposed if p in measured]
        n_dropped = len(proposed) - len(kept)
        target_key = tuple(sorted(self.target_condition))
        out = {"n_proposed": len(proposed), "n_unmeasured_dropped": n_dropped,
               "n_ranked": len(kept)}
        for k in k_values:
            out[f"top_{k}"] = float(target_key in kept[:k])
        out["distance_of_best"] = (self.score_plan(kept[0]) if kept else float("nan"))
        return out


def load_norman2019(path) -> Norman2019:
    """Read what `scripts/preprocess_norman.py` wrote.

    Refuses rather than recomputing. The preprocessing reads a 1.1 GB matrix and takes minutes, so a
    silent fallback to "do it here" would turn a missing-file mistake into a long one; and the
    processed matrix is the definition every split and metric below is written against, so it has to
    be the same bytes for everyone.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"no processed Norman 2019 matrix at {p}. Build it with "
            f"`python scripts/preprocess_norman.py --raw data/raw/norman2019 --out {p}` "
            f"(see docs/DATA.md for the raw files and their checksums).")
    with np.load(p, allow_pickle=False) as z:
        expression = z["expression"]
        genes = tuple(str(g) for g in z["genes"])
        perturbed_genes = tuple(str(g) for g in z["perturbed_genes"])
        # Perturbations are stored as a padded (n_cells, 2) array of gene-name indices with -1 for
        # "no gene", not as pickled tuples: `allow_pickle=True` on a file this size is a remote
        # code execution hazard for anyone who downloads it, and the padding is the whole of what
        # the object dtype was buying.
        codes = z["perturbation_codes"]
        provenance = json.loads(str(z["provenance"]))
    perts = tuple(tuple(sorted(perturbed_genes[c] for c in row if c >= 0)) for row in codes)
    return Norman2019(expression=expression, perturbations=perts, genes=genes,
                      perturbed_genes=perturbed_genes, provenance=provenance)

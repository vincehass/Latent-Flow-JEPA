"""Main-5's Perturb-seq prediction split, scored (item M4.2).

`app:extra`, Main-5: *"prediction split with LF world model, LF without partition, GEARS and a
perturbation-mean baseline"*, metrics *"MAE, DE-gene F1, PDS per stratum"*. This module is the
scoring half and knows nothing about how a prediction was produced: a method is a callable from a
held-out condition to one predicted pseudobulk profile, so the four methods are scored by identical
code on identical populations.

**What each metric is measured against.** All three come from
`latentflow/eval/metrics.py` and are not reimplemented here:

* **MAE** -- `mae_pseudobulk`, the mean absolute difference between the predicted profile and the
  true population's pseudobulk, over all 5,000 HVGs.
* **DE-gene F1** -- `de_gene_f1_from_mean` under **D-62**: D-38 option (a) with the predicted
  population subsampled to the true population's size, drawn once per condition from the split's
  seed. On Norman 2019 the unmatched reading pits 11,855 synthetic cells against a median of 301
  real ones, which makes the test's power a function of the control count rather than of the
  prediction (ESC-018, ruled by instruction 022 §3). GRN-500's definition is unchanged.
  D-38 option (a) itself: the predicted population is the
  predicted mean plus the control population's own residuals, and the ground-truth DE set is called
  on the real perturbed population. `predicted_population_from_mean`'s docstring says what that
  costs, and `docs/PAPER_TODO.md` #35 is the sentence the paper owes a reader about it.
* **PDS** -- `perturbation_discrimination_score`, the normalised rank of the true condition among the
  candidates by L1 distance on pseudobulk. **0 is best, 0.5 is chance, 1 is worst**
  (`docs/PAPER_TODO.md` #47). The candidate set is *the stratum's held-out conditions*, which is what
  makes it a within-stratum rank rather than a dataset-wide one. A stratum holding a single
  condition therefore has **no** PDS -- a rank among one candidate is 0 for every prediction -- and
  reports `nan` while MAE and DE-gene F1 are still reported.

**Why the strata can be empty.** `envs/perturbseq.prediction_splits` holds out only doubles, and in
Norman 2019 every double's two genes also appear as singles, so `one_single_seen` and
`neither_single_seen` come out empty on this dataset. An empty stratum reports `n` = 0 and `nan`
metrics -- a `\\TBD` row in the paper, never a zero.
"""
from __future__ import annotations

import numpy as np

from latentflow.envs.perturbseq import STRATA, PredictionSplit, pseudobulk
from latentflow.eval.metrics import (
    de_gene_f1_from_mean,
    mae_pseudobulk,
    perturbation_discrimination_score,
)
from latentflow.utils.seed import make_rng

# The table convention is one metric name with a qualifier, so these are `de_gene_f1_<stratum>`
# and not `de_f1_<stratum>`. They are deliberately NOT the bare `de_gene_f1` that `tab:cipe` reads:
# that column is Main-2's, on GRN-500, over a different population, and two different measurements
# under one key is how a table prints the wrong number without anything failing.
METRIC_NAMES = ("mae", "de_gene_f1", "pds")

# Every key a Main-5 record carries, spelled out, mapped to the (metric, stratum) it is.
# `prediction_metrics` builds its output FROM this rather than composing the names with f-strings:
# `scripts/make_tables.py`'s `METRIC_SOURCES` claims a column comes from a runner and
# `tests/test_make_tables.py` checks that claim by grepping for the literal key, so a key that
# exists only as an f-string would be a column nobody can verify is written. One source of truth,
# and it is greppable.
RECORD_KEYS = {
    "mae_both_singles_seen": ("mae", "both_singles_seen"),
    "de_gene_f1_both_singles_seen": ("de_gene_f1", "both_singles_seen"),
    "pds_both_singles_seen": ("pds", "both_singles_seen"),
    "mae_one_single_seen": ("mae", "one_single_seen"),
    "de_gene_f1_one_single_seen": ("de_gene_f1", "one_single_seen"),
    "pds_one_single_seen": ("pds", "one_single_seen"),
    "mae_neither_single_seen": ("mae", "neither_single_seen"),
    "de_gene_f1_neither_single_seen": ("de_gene_f1", "neither_single_seen"),
    "pds_neither_single_seen": ("pds", "neither_single_seen"),
}
COUNT_KEYS = {
    "n_conditions_both_singles_seen": "both_singles_seen",
    "n_conditions_one_single_seen": "one_single_seen",
    "n_conditions_neither_single_seen": "neither_single_seen",
}


def candidate_profiles(data, conditions) -> np.ndarray:
    """`(n_candidates, n_genes)` pseudobulk of every condition PDS ranks the true one among."""
    if not len(conditions):
        return np.zeros((0, data.n_genes), dtype=float)
    return np.stack([pseudobulk(data.cells_for(tuple(sorted(c)))) for c in conditions])


def score_condition(data, condition, predicted_mean: np.ndarray, *,
                    candidates: np.ndarray, candidate_conditions,
                    control_cells: np.ndarray, rng=None) -> dict:
    """The three metrics for one held-out condition.

    `candidates` and `candidate_conditions` are passed in rather than derived, because every
    condition in a stratum is ranked against the same candidate set and recomputing 26 pseudobulks
    per condition would be the dominant cost of the whole evaluation.

    `rng` carries **D-62**'s control subsample (instruction 022 §3). It is required rather than
    defaulted so that a caller cannot get an unseeded draw by forgetting it; `evaluate_split`
    derives one per condition from the split's own seed.
    """
    if rng is None:
        raise ValueError(
            "score_condition needs `rng`: D-62 subsamples the controls to the true population's "
            "size and the draw must come from the seed's own stream, or the DE-gene F1 column "
            "cannot be reproduced from the record.")
    key = tuple(sorted(condition))
    true_cells = data.cells_for(key)
    predicted = np.asarray(predicted_mean, dtype=float).reshape(-1)
    if predicted.shape[0] != data.n_genes:
        raise ValueError(f"the prediction for {key} has {predicted.shape[0]} genes; the dataset has "
                         f"{data.n_genes}")
    keys = [tuple(sorted(c)) for c in candidate_conditions]
    out = {
        "mae": float(mae_pseudobulk(predicted, true_cells)),
        # D-62: matched to the true population's size, drawn once per condition. The count comes
        # from `true_cells` inside `de_gene_f1_from_mean`, so the two populations cannot be matched
        # to different numbers here.
        "de_gene_f1": float(de_gene_f1_from_mean(predicted, true_cells, control_cells,
                                                 match_population=True, rng=rng)),
    }
    if len(keys) < 2:
        # PDS is a rank: with one candidate every prediction ranks first and the number says
        # nothing. `nan` rather than 0.0, which would read as a perfect score.
        out["pds"] = float("nan")
        return out
    if key not in keys:
        raise ValueError(
            f"{key} is not among the candidates it is ranked against, so its rank is not defined. "
            f"PDS is the rank of the TRUE condition among the candidate set; a candidate set that "
            f"omits it would score every method as if it had been asked a different question.")
    out["pds"] = float(perturbation_discrimination_score(predicted, candidates, keys.index(key)))
    return out


def evaluate_split(data, split: PredictionSplit, predict) -> dict:
    """Every held-out condition of one split, grouped by stratum.

    `predict(condition) -> (n_genes,)` is the method. It is called once per held-out condition and
    never told the stratum, so a method cannot behave differently in the stratum it is scored in.
    """
    control_cells = data.expression[data.control_mask()]
    out: dict = {"index": int(split.index), "seed": int(split.seed), "strata": {}}
    for stratum in STRATA:
        conds = [tuple(sorted(c)) for c in split.held_out.get(stratum, ())]
        entry: dict = {"n": len(conds), "conditions": conds, "per_condition": {}}
        if not conds:
            # An empty stratum is a \TBD row, not a zero: see the module docstring.
            entry.update({f"{m}_mean": float("nan") for m in METRIC_NAMES})
            out["strata"][stratum] = entry
            continue
        candidates = candidate_profiles(data, conds)
        scores: dict[str, list[float]] = {m: [] for m in METRIC_NAMES}
        for c in conds:
            # D-62: "drawn once per condition from the seed's stream". Keyed by the split's seed,
            # the stratum and the condition's own name -- not by its position in `conds` -- so a
            # change to how the stratum is ordered cannot move which controls a condition drew.
            rng = make_rng(int(split.seed), "de-f1-controls", stratum, "+".join(c))
            s = score_condition(data, c, predict(c), candidates=candidates,
                                candidate_conditions=conds, control_cells=control_cells, rng=rng)
            entry["per_condition"]["+".join(c)] = s
            for m in METRIC_NAMES:
                scores[m].append(s[m])
        # `nanmean` over the per-condition values: PDS is `nan` for a stratum holding one
        # condition, and that must not make MAE and DE-F1 `nan` too.
        entry.update({f"{m}_mean": (float(np.mean(scores[m]))
                                    if np.all(np.isfinite(scores[m])) else float("nan"))
                      for m in METRIC_NAMES})
        out["strata"][stratum] = entry
    return out


def prediction_metrics(split_results, suffix: str = "") -> dict:
    """The flat metric dict a result record carries, averaged over splits per stratum.

    The appendix fixes both **10 seeds (0--9) per (method, task, setting)** and **5 random splits**,
    and they are orthogonal: a seed fixes initialisation and shuffling, a split fixes which doubles
    are held out. So one record is one (method, seed) and holds all five splits, the per-stratum
    value is the mean over the splits, and the IQM and the stratified bootstrap run over the ten
    seeds exactly as `PROTOCOL.md` §5 requires -- no second aggregation layer, and
    `latentflow/stats/aggregate.py` is used unchanged.

    A stratum that is empty in every split stays `nan` rather than becoming 0.0, so an absent row
    reaches the table as `\\TBD`.
    """
    s = str(suffix)
    results = list(split_results)
    out: dict = {f"n_splits{s}": float(len(results))}
    for key, stratum in COUNT_KEYS.items():
        counts = [float(r["strata"][stratum]["n"]) for r in results]
        out[f"{key}{s}"] = float(np.mean(counts)) if counts else 0.0
    for key, (m, stratum) in RECORD_KEYS.items():
        vals = [r["strata"][stratum][f"{m}_mean"] for r in results
                if r["strata"][stratum]["n"] > 0]
        out[f"{key}{s}"] = float(np.mean(vals)) if vals else float("nan")
    # Pooled over the strata that have conditions, weighted by how many each contributed: the paper
    # reports per stratum, and this is the single number a table caption or an abstract would use.
    for m in METRIC_NAMES:
        num, den = 0.0, 0.0
        for stratum in STRATA:
            v = out[f"{m}_{stratum}{s}"]
            n = out[f"n_conditions_{stratum}{s}"]
            if n > 0 and np.isfinite(v):
                num += v * n
                den += n
        out[f"{m}{s}"] = float(num / den) if den > 0 else float("nan")
    return out

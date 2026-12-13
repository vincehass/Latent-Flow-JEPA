#!/usr/bin/env python
"""What D-38's option (a) actually measures, in units a reader can check.

ORCHESTRATOR instruction 013 ruled option (a) for `tab:cipe`'s DE-gene F1 column: the predicted
population is the predicted mean plus the observed within-condition residuals of the control
population, then the pre-registered Wilcoxon rank-sum test with Benjamini-Hochberg FDR 0.05.

That construction has a property worth measuring rather than asserting. The predicted population
is the control population plus a constant per gene, so the two samples the rank-sum test compares
are **identical up to that shift**: there is no sampling variability between the groups for the
test to weigh, and its p-value is a deterministic, monotone function of the shift measured against
the control spread. The column is therefore a threshold on the predicted mean shift. This script
finds where that threshold sits, so the paper can state it instead of implying an FDR that does
not mean what it says.

    python scripts/diagnose_de_f1.py --n-cells 32 --n-genes 500

Written under `results/_smoke/`: it is a property of the test and the cell count, not an
experiment, and it uses synthetic unit-variance controls so that the answer is in units of the
control standard deviation and does not depend on one GRN draw.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from latentflow.eval import de_genes, predicted_population_from_mean
from latentflow.eval.metrics import DE_FDR
from latentflow.utils.results import anonymise_path, save_result
from latentflow.utils.seed import make_rng


def threshold_for(n_responding: int, control: np.ndarray, fdr: float,
                  lo: float = 0.0, hi: float = 8.0, steps: int = 40) -> float:
    """The smallest shift, in control standard deviations, at which the first gene is called DE.

    `n_responding` genes are shifted together, because Benjamini-Hochberg is a step-up procedure:
    the line a p-value must fall under is `k/m * fdr`, so the more genes respond, the easier each
    one is to call. A single fixed threshold would therefore be the wrong description, and the
    sweep over `n_responding` is the point.
    """
    n_genes = control.shape[1]
    for _ in range(steps):
        mid = (lo + hi) / 2
        mean = np.zeros(n_genes)
        mean[:n_responding] = mid
        if de_genes(predicted_population_from_mean(mean, control), control, fdr)[0]:
            hi = mid
        else:
            lo = mid
    return hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-cells", type=int, default=32, help="D-14's control population size")
    ap.add_argument("--n-genes", type=int, default=500)
    ap.add_argument("--fdr", type=float, default=DE_FDR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results-root", default="results/_smoke")
    args = ap.parse_args()

    t0 = time.time()
    rng = make_rng(args.seed, "de-f1-threshold")
    # Unit variance per gene, so every shift below is already in control standard deviations.
    control = rng.normal(size=(args.n_cells, args.n_genes))

    metrics: dict[str, float] = {}
    print(f"{args.n_cells} control cells, {args.n_genes} genes, BH FDR {args.fdr}")
    print("responding genes   detection threshold (control sd)")
    for n_responding in (1, 5, 25, 100, args.n_genes):
        if n_responding > args.n_genes:
            continue
        thr = threshold_for(n_responding, control, args.fdr)
        metrics[f"threshold_sd_{n_responding}_responding"] = thr
        print(f"  {n_responding:>6}            {thr:.4f}")

    # Where the p-value stops moving: with 32 against 32 cells the samples separate completely,
    # and every larger shift gives the identical minimum p-value. Two methods whose predicted
    # shifts both exceed this are indistinguishable in this column, however different they are.
    from scipy.stats import ranksums
    saturation, previous = None, None
    for shift in np.arange(0.5, 8.01, 0.05):
        mean = np.zeros(args.n_genes)
        mean[0] = float(shift)
        p = float(ranksums(predicted_population_from_mean(mean, control),
                           control, axis=0).pvalue[0])
        if previous is not None and p == previous and saturation is None:
            saturation = float(shift)
        previous = p
    metrics["p_value_floor"] = previous
    metrics["saturation_shift_sd"] = saturation if saturation is not None else float("nan")
    metrics["n_cells"] = float(args.n_cells)
    metrics["n_genes"] = float(args.n_genes)
    print(f"\np-value floor (complete separation): {previous:.3e}, reached at a shift of "
          f"{saturation} control sd")

    path = save_result(args.results_root, "de-f1-threshold", f"GRN-{args.n_genes}",
                       "option_a_predicted_mean_plus_control_residuals", args.seed,
                       metrics, {"n_cells": args.n_cells, "n_genes": args.n_genes,
                                 "fdr": args.fdr, "controls": "synthetic unit variance",
                                 "decision": "D-38 option (a), instruction 013"},
                       device="cpu", wall_time_s=time.time() - t0)
    print(json.dumps({"record": anonymise_path(path), **metrics}, indent=2, default=float))


if __name__ == "__main__":
    main()

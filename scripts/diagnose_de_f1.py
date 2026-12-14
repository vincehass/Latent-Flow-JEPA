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
experiment. By default it uses synthetic unit-variance controls, so that the answer is in units of
the control standard deviation and does not depend on one GRN draw.

`--real-controls` runs the same analysis on a real GRN-500 unperturbed population -- an all-no-op
plan rolled out from the start pool, which is what a control condition is (VERIFY 024, instruction
014 §3). It answers a question the synthetic run cannot: real genes do not have unit variance, and
some have **no** within-condition spread at all. A gene whose 32 control cells are identical is
called differentially expressed at *any* non-zero predicted shift, because the two samples separate
completely and the rank-sum test has nothing else to weigh. So the column's threshold is not one
number on a real graph, and the spread of it across genes is the thing to report.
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
                  lo: float = 0.0, hi: float = 8.0, steps: int = 40,
                  scale: np.ndarray | None = None,
                  genes: np.ndarray | None = None) -> float:
    """The smallest shift, in control standard deviations, at which the first gene is called DE.

    `n_responding` genes are shifted together, because Benjamini-Hochberg is a step-up procedure:
    the line a p-value must fall under is `k/m * fdr`, so the more genes respond, the easier each
    one is to call. A single fixed threshold would therefore be the wrong description, and the
    sweep over `n_responding` is the point.
    """
    # `scale` carries the unit: with synthetic unit-variance controls it is 1 and the answer is
    # already in control standard deviations; with real controls it is each gene's own spread, so
    # the sweep stays in the same unit and genes of wildly different expression stay comparable.
    # `genes` says which genes respond -- on a real graph the first `n` columns are an arbitrary
    # set that may include silent genes, and a silent gene is called DE at any shift at all.
    which = np.arange(n_responding) if genes is None else np.asarray(genes)[:n_responding]
    # The baseline is the control's OWN mean, not zero. `predicted_population_from_mean` takes an
    # absolute predicted mean, so a zero entry does not say "this gene did not respond" -- it says
    # "this gene is predicted silent". On synthetic unit-variance controls the two readings differ
    # by the sample mean (~0.18 sd) and the error hides; on real GRN-500 controls, whose gene means
    # are around 7.3, every non-responding gene would be handed a 7.3-unit negative shift and called
    # differentially expressed, which is how this was caught.
    base = control.mean(axis=0)
    for _ in range(steps):
        mid = (lo + hi) / 2
        mean = base.copy()
        mean[which] += mid if scale is None else mid * np.asarray(scale)[which]
        # Index the FIRST RESPONDING gene, not gene 0. `de_genes` returns a mask over genes, and
        # `[0]` asks about gene 0 -- which is the same thing only while the responding set starts
        # at index 0, as it does with synthetic controls. With real controls the responding set is
        # chosen by spread, gene 0 is usually not in it, and `[0]` is then always False: the sweep
        # returns its own upper bound and reads like "no shift up to 8 sd is detectable".
        if de_genes(predicted_population_from_mean(mean, control), control, fdr)[which[0]]:
            hi = mid
        else:
            lo = mid
    return hi


def real_controls(graph_seed: int, n_genes: int, n_cells: int,
                  workdir: str | None = None) -> np.ndarray:
    """A real unperturbed population: the all-no-op plan, which is what a control condition is.

    The same horizon and micro-step count as every other condition (`HORIZON` x `MICRO_STEPS`), so
    the spread this measures is the one `tab:cipe`'s DE column actually sees -- a population settled
    for as long as a knockout population is, and not the start pool.
    """
    from latentflow.envs.grn import (
        HORIZON,
        MICRO_STEPS,
        draw_start_cells,
        rollout_plan,
        sample_graph,
        start_state_pool,
    )
    graph = sample_graph(graph_seed, n_genes=n_genes, workdir=workdir)
    pool = start_state_pool(graph, graph_seed)
    rng = make_rng(graph_seed, "de-f1-control")
    x0 = draw_start_cells(pool, rng, n_cells)
    plan = np.zeros((HORIZON, 1), dtype=np.int64)          # action 0 is the no-op (D-35)
    cells, _ = rollout_plan(graph, plan, rng, x0=x0, micro_steps=MICRO_STEPS, n_cells=n_cells)
    return cells


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-cells", type=int, default=32, help="D-14's control population size")
    ap.add_argument("--n-genes", type=int, default=500)
    ap.add_argument("--fdr", type=float, default=DE_FDR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--real-controls", action="store_true",
                    help="use a real GRN-500 unperturbed population instead of unit-variance "
                         "noise: an all-no-op plan from the start pool (VERIFY 024)")
    ap.add_argument("--graph-seed", type=int, default=0, help="--real-controls: which graph")
    ap.add_argument("--workdir", default=None, help="--real-controls: SERGIO scratch")
    args = ap.parse_args()

    t0 = time.time()
    rng = make_rng(args.seed, "de-f1-threshold")
    metrics: dict[str, float] = {}
    if args.real_controls:
        control = real_controls(args.graph_seed, args.n_genes, args.n_cells, args.workdir)
        spread = control.std(axis=0, ddof=1)
        silent = spread <= 0.0
        scale = np.where(silent, 0.0, spread)
        order = np.argsort(-spread)                  # respond on the genes that CAN respond
        metrics["n_genes_with_no_control_spread"] = float(silent.sum())
        metrics["control_spread_median"] = float(np.median(spread))
        metrics["control_spread_min"] = float(spread.min())
        metrics["control_spread_max"] = float(spread.max())
        metrics["control_mean_median"] = float(np.median(control.mean(axis=0)))
        print(f"real controls: graph seed {args.graph_seed}, {int(silent.sum())} of "
              f"{args.n_genes} genes have no within-condition spread; gene spread median "
              f"{np.median(spread):.4f}, min {spread.min():.4g}, max {spread.max():.4f}")
    else:
        # Unit variance per gene, so every shift below is already in control standard deviations.
        control = rng.normal(size=(args.n_cells, args.n_genes))
        scale, order = None, None
    print(f"{args.n_cells} control cells, {args.n_genes} genes, BH FDR {args.fdr}")
    print("responding genes   detection threshold (control sd)")
    for n_responding in (1, 5, 25, 100, args.n_genes):
        if n_responding > args.n_genes:
            continue
        thr = threshold_for(n_responding, control, args.fdr, scale=scale, genes=order)
        metrics[f"threshold_sd_{n_responding}_responding"] = thr
        print(f"  {n_responding:>6}            {thr:.4f}")

    # Where the p-value stops moving: with 32 against 32 cells the samples separate completely,
    # and every larger shift gives the identical minimum p-value. Two methods whose predicted
    # shifts both exceed this are indistinguishable in this column, however different they are.
    from scipy.stats import ranksums
    saturation, previous = None, None
    for shift in np.arange(0.5, 8.01, 0.05):
        mean = control.mean(axis=0).copy()
        gene = 0 if order is None else int(order[0])
        mean[gene] += float(shift) * (1.0 if scale is None else float(scale[gene]))
        p = float(ranksums(predicted_population_from_mean(mean, control),
                           control, axis=0).pvalue[gene])
        if previous is not None and p == previous and saturation is None:
            saturation = float(shift)
        previous = p
    metrics["p_value_floor"] = previous
    metrics["saturation_shift_sd"] = saturation if saturation is not None else float("nan")
    metrics["n_cells"] = float(args.n_cells)
    metrics["n_genes"] = float(args.n_genes)
    print(f"\np-value floor (complete separation): {previous:.3e}, reached at a shift of "
          f"{saturation} control sd")

    # The control source goes in the METHOD, not in the seed index: two runs that differ in what
    # they measure must not sit in one directory as `seed_0` and `seed_1`, where a reader would
    # take them for two seeds of one thing.
    method = "option_a_predicted_mean_plus_control_residuals"
    if args.real_controls:
        method += f"_real_controls_graph{args.graph_seed}"
    path = save_result(args.results_root, "de-f1-threshold", f"GRN-{args.n_genes}",
                       method, args.seed,
                       metrics, {"n_cells": args.n_cells, "n_genes": args.n_genes,
                                 "fdr": args.fdr,
                                 "controls": ("real GRN-500 unperturbed population"
                                              if args.real_controls else
                                              "synthetic unit variance"),
                                 "graph_seed": args.graph_seed if args.real_controls else None,
                                 "decision": "D-38 option (a), instruction 013"},
                       device="cpu", wall_time_s=time.time() - t0)
    print(json.dumps({"record": anonymise_path(path), **metrics}, indent=2, default=float))


if __name__ == "__main__":
    main()

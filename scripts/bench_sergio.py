#!/usr/bin/env python
"""B0.3: does SERGIO simulate a 500-gene graph, and how fast?

Builds a random 500-gene DAG with mean in-degree 4 and Hill coefficients in [2,4] (appendix
section Tasks, GRN-500) and measures one integration micro-step, defined as one dt advance of
the whole 500-gene system. SERGIO's inner loop advances one gene at a time, so we count calls
to `calculate_prod_rate_` (one per gene per dt) and divide by the gene count.

The number this prints drives the GRN-500 data-generation budget in docs/BUDGET.md, so it is a
committed script rather than a one-off: VERIFY re-runs it.

    python scripts/bench_sergio.py --sampling-state 100 --cells 10

Use at least ~1,000 micro-steps (`--sampling-state 100 --cells 10`): a short run is dominated by
the per-level setup and reports a cost that is too high.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

from latentflow.envs.sergio_loader import load_sergio


def write_graph(path_targets: Path, path_regs: Path, n_genes: int, in_degree: int, n_mr: int,
                rng: np.random.Generator) -> int:
    """Random DAG: gene i may only be regulated by genes of lower index, so levels exist.

    Gene ids and the regulator count must be written without a decimal point -- SERGIO parses
    them with int(). K is signed (+ activating, - repressive); the Hill coefficient is a float.
    """
    with open(path_targets, "w", newline="") as fh:
        w = csv.writer(fh)
        for g in range(n_mr, n_genes):
            k = min(in_degree, g)
            parents = rng.choice(g, size=k, replace=False)
            strength = rng.uniform(1.0, 5.0, k) * rng.choice([-1.0, 1.0], k)
            hill = rng.uniform(2.0, 4.0, k)
            w.writerow([g, k] + [int(p) for p in parents]
                       + [round(float(x), 4) for x in strength]
                       + [round(float(h), 4) for h in hill])
    with open(path_regs, "w", newline="") as fh:
        w = csv.writer(fh)
        for g in range(n_mr):
            w.writerow([g, round(float(rng.uniform(0.5, 4.0)), 4)])
    return sum(min(in_degree, g) for g in range(n_mr, n_genes))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sergio", default=None, help="SERGIO clone (default: third_party/SERGIO)")
    ap.add_argument("--genes", type=int, default=500)
    ap.add_argument("--in-degree", type=int, default=4)
    ap.add_argument("--n-mr", type=int, default=20, help="master regulators (no parents)")
    ap.add_argument("--cells", type=int, default=10)
    ap.add_argument("--sampling-state", type=int, default=100)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", default=None, help="where to write the graph input files")
    ap.add_argument("--json", default=None, help="also write the measurements here")
    args = ap.parse_args()

    if args.sergio:
        import os

        os.environ["LF_SERGIO_DIR"] = args.sergio
    sergio = load_sergio()

    rng = np.random.default_rng(args.seed)
    work = Path(args.work).resolve() if args.work else Path.cwd() / "_sergio_bench"
    work.mkdir(parents=True, exist_ok=True)
    targets_f, regs_f = work / "targets.txt", work / "regs.txt"
    n_edges = write_graph(targets_f, regs_f, args.genes, args.in_degree, args.n_mr, rng)
    print(f"graph: {args.genes} genes, {n_edges} edges, "
          f"mean in-degree {n_edges / args.genes:.2f}, {args.n_mr} master regulators")

    sim = sergio(number_genes=args.genes, number_bins=1, number_sc=args.cells, noise_params=1.0,
                 decays=0.8, sampling_state=args.sampling_state, noise_type="dpd", dt=args.dt)
    sim.build_graph(input_file_taregts=str(targets_f), input_file_regs=str(regs_f),
                    shared_coop_state=0)

    calls = {"n": 0}
    original = sim.calculate_prod_rate_

    def counting(*a, **kw):
        calls["n"] += 1
        return original(*a, **kw)

    sim.calculate_prod_rate_ = counting

    with contextlib.redirect_stdout(io.StringIO()):   # SERGIO prints one line per level
        t0 = time.perf_counter()
        sim.simulate()
        wall = time.perf_counter() - t0
    expr = np.asarray(sim.getExpressions())

    gene_steps = calls["n"]
    micro_steps = gene_steps / args.genes
    if micro_steps < 500:
        print(f"WARNING: only {micro_steps:.0f} micro-steps; raise --sampling-state", file=sys.stderr)
    out = {
        "genes": args.genes, "cells": args.cells, "mean_in_degree": n_edges / args.genes,
        "expression_shape": list(expr.shape), "all_finite": bool(np.isfinite(expr).all()),
        "wall_s": wall, "gene_steps": gene_steps, "micro_steps": micro_steps,
        "us_per_gene_step": wall / gene_steps * 1e6,
        "s_per_1000_micro_steps": wall / micro_steps * 1000,
    }
    print(f"expression array       : {expr.shape}  (bins, genes, cells); finite={out['all_finite']}")
    print(f"wall time              : {wall:.2f} s")
    print(f"gene-steps             : {gene_steps:,}")
    print(f"whole-system micro-steps: {micro_steps:,.0f}")
    print(f"per gene-step          : {out['us_per_gene_step']:.2f} us")
    print(f"PER 1,000 MICRO-STEPS  : {out['s_per_1000_micro_steps']:.2f} s "
          f"({args.genes} genes, {args.cells} cells/bin)")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()

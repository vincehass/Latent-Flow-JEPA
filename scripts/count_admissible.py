#!/usr/bin/env python
"""How many of a GRN-500 seed's generated plans are admissible under the compositional split?

VERIFY report 009 note 1 accepts generating without `--split-file` -- the loader filters at load
time (D-22) -- "only if each seed's shards hold >= 35,000 admissible plans". This script answers
that without touching the data: the plan stream is `make_rng(graph_seed, "grn-plan", index)` plus
`sample_uniform_plan`, so admissibility is a function of the index alone and can be counted from
the committed split file. The count sizes the D-22 top-up exactly (ORCHESTRATOR instruction
007 §2) instead of relying on the ~12.5 % estimate.

    python scripts/count_admissible.py --shards 20            # what is on disk now
    python scripts/count_admissible.py --shards 24            # with the top-up

Written under `results/_smoke/`: it is a property of the split and the stream, not an experiment.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from latentflow.envs.grn import sample_uniform_plan
from latentflow.envs.grn_split import SPLIT_PATH, CompositionalSplit
from latentflow.utils.results import save_result
from latentflow.utils.seed import make_rng

NEEDED = 35_000           # 30,000 training + 5,000 validation, app:tasks
N_PLANS_PER_SHARD = 1_750
N_SEEDS = 10


def admissible_count(comp: CompositionalSplit, graph_seed: int, n_indices: int,
                     n_genes: int, horizon: int, block: int = 20_000) -> tuple[int, int]:
    """Returns (admissible, first index at which `NEEDED` admissible plans are reached or -1)."""
    kept = reached = 0
    for start in range(0, n_indices, block):
        stop = min(start + block, n_indices)
        plans = np.stack([
            sample_uniform_plan(make_rng(graph_seed, "grn-plan", idx), n_genes=n_genes,
                                horizon=horizon).reshape(-1)
            for idx in range(start, stop)])
        ok = comp.plans_are_training(plans)
        if not reached:
            cum = np.cumsum(ok)
            hit = np.flatnonzero(cum + kept >= NEEDED)
            if hit.size:
                reached = start + int(hit[0]) + 1
        kept += int(ok.sum())
    return kept, (reached or -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-file", default=str(SPLIT_PATH))
    ap.add_argument("--shards", type=int, default=20, help="shards per seed already generated")
    ap.add_argument("--n-plans", type=int, default=N_PLANS_PER_SHARD)
    ap.add_argument("--n-genes", type=int, default=500)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--results-root", default="results/_smoke")
    args = ap.parse_args()

    comp = CompositionalSplit.load(args.split_file)
    n_indices = args.shards * args.n_plans
    t0, metrics = time.time(), {}
    print(f"split {comp.fingerprint()[:12]}, {comp.n_held_out} held-out pairs; "
          f"{args.shards} shards x {args.n_plans} plans = {n_indices} indices per seed, "
          f"{NEEDED} admissible needed")
    print(f"{'seed':>5} {'admissible':>11} {'fraction':>9} {'short by':>9} "
          f"{'index of the 35,000th':>22}")
    shortest = n_indices
    for seed in range(args.seeds):
        kept, reached = admissible_count(comp, seed, n_indices, args.n_genes, args.horizon)
        metrics[f"admissible_seed{seed}"] = kept
        metrics[f"admissible_fraction_seed{seed}"] = kept / n_indices
        metrics[f"index_of_35000th_admissible_seed{seed}"] = reached
        shortest = min(shortest, kept)
        print(f"{seed:5d} {kept:11d} {kept / n_indices:9.5f} {max(NEEDED - kept, 0):9d} "
              f"{reached if reached > 0 else 'not reached':>22}", flush=True)
    metrics["admissible_min_over_seeds"] = shortest
    metrics["shards_per_seed_needed"] = -(-NEEDED * n_indices // (shortest * args.n_plans))
    print(f"\nthe thinnest seed has {shortest} admissible plans "
          f"({'enough' if shortest >= NEEDED else f'{NEEDED - shortest} short'}); "
          f"{metrics['shards_per_seed_needed']} shards per seed would be enough")
    # the shard count is in the method, so a 20-shard and a 24-shard record coexist
    path = save_result(args.results_root, "grn500-admissible", "GRN-500",
                       f"compositional_split_{args.shards}shards", 0, metrics,
                       {"split_file": args.split_file, "split_sha256": comp.fingerprint(),
                        "shards": args.shards, "n_plans": args.n_plans,
                        "n_genes": args.n_genes, "horizon": args.horizon,
                        "seeds": args.seeds, "needed": NEEDED},
                       device="cpu", wall_time_s=time.time() - t0)
    print(f"-> {path}")


if __name__ == "__main__":
    main()

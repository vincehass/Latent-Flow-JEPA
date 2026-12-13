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
    python scripts/count_admissible.py --from-disk $SCRATCH/.../data/grn500   # the real shards
    python scripts/count_admissible.py --from-disk ... --seed-list 100        # the tuning seed

The index model above assumes every shard holds a contiguous run of the plan stream, admissible or
not. That was true of the first 20 shards per seed; the **D-22 top-up shards were generated with
`--split-file`**, which skips an inadmissible plan *before* paying for its rollout, so their stored
indices have gaps and the model would undercount them. `--from-disk` therefore counts the stored
`plans` arrays instead, which assumes nothing about how a shard was generated. It reads only the
`plans` array out of each npz, so it does not decompress `o_0` or `o_T`: 240 shards in about 20 s.

Written under `results/_smoke/`: it is a property of the split and the stream, not an experiment.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from latentflow.envs.grn import sample_uniform_plan
from latentflow.envs.grn_split import SPLIT_PATH, CompositionalSplit
from latentflow.utils.results import anonymise_path, save_result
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


def admissible_on_disk(comp: CompositionalSplit, data_root: str, seed: int) -> tuple[int, int, int]:
    """(shards, plans stored, plans admissible) for one seed, from the files themselves."""
    shards = sorted(Path(data_root).glob(f"seed_{seed}/shard_*.npz"))
    stored = kept = 0
    for shard in shards:
        with np.load(shard) as z:
            plans = z["plans"]
        stored += len(plans)
        kept += int(comp.plans_are_training(plans).sum())
    return len(shards), stored, kept


def seeds_to_count(args: argparse.Namespace) -> list[int]:
    """Which graph seeds to count: 0..seeds-1, or exactly the seeds `--seed-list` names.

    The tuning seed (`tune.data_seed`, 100) needs the same count as an evaluation seed: phase 1
    loads `n_train_plans` + `n_val_plans` from whichever seed it trains on, and
    `protocol.tuning_budget_fraction` scales the step count, not the dataset (scripts/run.py).
    It is not in `range(10)`, so counting it needs the list form.
    """
    if args.seed_list is None:
        return list(range(args.seeds))
    return [int(s) for s in args.seed_list.split(",") if s.strip()]


def report_from_disk(comp: CompositionalSplit, args: argparse.Namespace) -> None:
    t0, metrics = time.time(), {}
    seeds = seeds_to_count(args)
    print(f"split {comp.fingerprint()[:12]}, {comp.n_held_out} held-out pairs; counting the "
          f"stored plans under {args.from_disk}; {NEEDED} admissible needed per seed")
    print(f"{'seed':>5} {'shards':>7} {'stored':>8} {'admissible':>11} {'margin':>8} "
          f"{'held-out stored':>16}")
    shortest = None
    leaked = 0
    for seed in seeds:
        n_shards, stored, kept = admissible_on_disk(comp, args.from_disk, seed)
        if n_shards == 0:
            raise SystemExit(f"no shards for seed {seed} under {args.from_disk}")
        metrics[f"shards_seed{seed}"] = n_shards
        metrics[f"stored_seed{seed}"] = stored
        metrics[f"admissible_seed{seed}"] = kept
        # A shard generated with --split-file skips an inadmissible plan before rolling it out, so
        # every stored plan should already be admissible and this difference should be 0. A shard
        # generated without it stores the inadmissible plans too and the loader filters at load
        # time (D-22), so a positive difference is expected there and is not a leak. The number is
        # recorded either way; which case a seed is in is a property of how it was generated.
        metrics[f"held_out_stored_seed{seed}"] = stored - kept
        leaked += stored - kept
        shortest = kept if shortest is None else min(shortest, kept)
        print(f"{seed:5d} {n_shards:7d} {stored:8d} {kept:11d} {kept - NEEDED:+8d} "
              f"{stored - kept:16d}", flush=True)
    metrics["held_out_stored_total"] = leaked
    metrics["admissible_min_over_seeds"] = shortest
    metrics["margin_min_over_seeds"] = shortest - NEEDED
    enough = shortest >= NEEDED
    metrics["every_seed_has_enough"] = float(enough)
    print(f"\nthinnest seed: {shortest} admissible, {shortest - NEEDED:+d} against the "
          f"{NEEDED} app:tasks asks for -- {'ENOUGH' if enough else 'NOT ENOUGH'}")
    # The record index is the FIRST seed counted, not a hard 0: the evaluation seeds and the
    # tuning seed are two different measurements, and with a fixed 0 the second one written
    # silently overwrote the first (both landed on seed_0.json). The evaluation run starts at
    # seed 0, so its path is unchanged and the record VERIFY 023 confirmed still matches.
    path = save_result(args.results_root, "grn500-admissible", "GRN-500",
                       "compositional_split_on_disk", seeds[0], metrics,
                       {"split_file": anonymise_path(args.split_file),
                        "split_sha256": comp.fingerprint(),
                        "data_root": anonymise_path(args.from_disk),
                        "seeds": seeds_to_count(args),
                        "needed": NEEDED, "counted": "stored plans, not the index model"},
                       device="cpu", wall_time_s=time.time() - t0)
    print(f"-> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-file", default=str(SPLIT_PATH))
    ap.add_argument("--from-disk", default=None,
                    help="count the stored `plans` arrays under this data root instead of "
                         "modelling the plan stream from indices. The only correct count once "
                         "any shard was generated with --split-file (D-22 top-up)")
    ap.add_argument("--shards", type=int, default=20, help="shards per seed already generated")
    ap.add_argument("--n-plans", type=int, default=N_PLANS_PER_SHARD)
    ap.add_argument("--n-genes", type=int, default=500)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--seed-list", default=None,
                    help="comma-separated graph seeds to count instead of 0..--seeds-1, e.g. "
                         "--seed-list 100 for the tuning dataset. --from-disk only")
    ap.add_argument("--results-root", default="results/_smoke")
    args = ap.parse_args()

    if args.seed_list is not None and not args.from_disk:
        # The index model reconstructs the plan stream from `make_rng(graph_seed, ...)`, so it
        # could count seed 100 too -- but it would say how many plans WOULD be admissible, not how
        # many are on disk, and for the tuning seed only the latter gates the sweep.
        raise SystemExit("--seed-list needs --from-disk")

    comp = CompositionalSplit.load(args.split_file)
    if args.from_disk:
        report_from_disk(comp, args)
        return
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
                       {"split_file": anonymise_path(args.split_file),
                        "split_sha256": comp.fingerprint(), "shards": args.shards, "n_plans": args.n_plans,
                        "n_genes": args.n_genes, "horizon": args.horizon,
                        "seeds": args.seeds, "needed": NEEDED},
                       device="cpu", wall_time_s=time.time() - t0)
    print(f"-> {path}")


if __name__ == "__main__":
    main()

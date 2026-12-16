#!/usr/bin/env python3
"""ESC-014 §1 item 1: the reference points, on the same validation episodes a run is scored on.

Instruction 018 §1 item 1 asks for four references and each one's ratio to the start distance:

| reference | where it comes from |
|---|---|
| a uniform random plan, mean of 32 draws | **this script** |
| the best of 32 uniform plans scored by the **true** simulator | **this script** |
| the greedy oracle | the committed `results/grn500-oracle/GRN-500/greedy_oracle/shard_*.json` |
| the start state | both, and they must agree |

The first two share one set of draws: the mean of the 32 distances is the random reference and
their minimum is the best-of-32 reference, so the second costs nothing beyond the first. That also
makes them *paired* -- the same 32 plans on the same episode -- which is what lets the gap between
them be read as what the search buys.

**This script reads the true simulator**, so it is a diagnostic and never a method and never a
table row, exactly as `scripts/run.py --oracle-shoot` is. The records go under the experiment name
given by `--experiment`, which defaults to a `_smoke/` path for that reason.

The episodes are built the way a **tuning** run builds them -- `protocol.validation_seed`, and a
target drawn from the admissible compositions -- because that is the set ESC-014's success rates
were measured on. `make_grn_episodes` seeds episode `i` from `(eval_seed, "grn-episode", i)`
independently of how many are asked for, so the 50-episode set is a prefix of the greedy oracle's
200 and the two are directly comparable, episode by episode. `--check-nesting` asserts it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.envs.grn import profile, rollout_plan, sample_uniform_plan
from latentflow.envs.grn_cache import cache_path as graph_cache_path
from latentflow.envs.grn_cache import graph_spec, load_or_build
from latentflow.envs.grn_split import CompositionalSplit
from latentflow.eval import make_grn_episodes, make_grn_target
from latentflow.utils.config import load_config
from latentflow.utils.results import anonymise_path, save_result, task_label
from latentflow.utils.seed import make_rng

sys.path.insert(0, str(ROOT / "scripts"))
from greedy_oracle import chunk_id

DRAWS = 32

# Item 1 is specified on 32 draws ("a uniform random plan, mean of 32 draws", "the best of 32").
# `--draws` may exceed it for item 2's 256-plan ranking statistic; the item-1 rows are then taken
# from the first 32 of the same stream so that the two items never disagree about what 32 means.
REFERENCE_DRAWS = 32
GREEDY_ROOT = ROOT / "results" / "grn500-oracle" / "GRN-500" / "greedy_oracle"

# The greedy-oracle shards and this script build the validation episodes independently, from the
# same `(validation_seed, "grn-episode", i)`. On the real task their start distances agree to
# 0.0 exactly, measured. Anything above this is not a tolerance being exercised -- it means the
# two are not scoring the same episodes, and the usual cause is a task override: the committed
# shards are 500-gene, so a 40-gene smoke run disagrees by ~25 and its oracle row would be
# meaningless. The row is then DROPPED rather than printed with a caveat.
START_AGREEMENT_TOL = 1e-9


def episode_references(graph, episode, x_star, draws, micro_steps, n_cells, n_genes, horizon,
                       eval_seed):
    """The `draws` distances for one episode, its start distance, and the plans themselves.

    The plans are returned, and stored, so that §1 item 2's ranking fidelity needs **no further
    simulator rollouts**: the true log reward of draw `j` is exactly `-distance_j ** 2`
    (`latentflow/envs/grn.py::log_reward` is `-sum((x_T - x*) ** 2)`), so a world model's Spearman
    against the truth is computed by scoring these same stored plans under the model. A rollout
    here is 5.3 CPU-s and a model scoring is microseconds; recomputing the truth once per
    configuration would have cost about ten CPU-hours to learn nothing new.

    One rng for the plans and a per-draw rng for the execution noise, the same split
    `scripts/run.py::_oracle_plan_fn` uses: selection and execution must not share a draw, or the
    best-of-k number would be an upper bound nobody can achieve rather than an achievable one.
    """
    rng = make_rng(eval_seed, "esc014-plans", episode.index)
    out, plans = [], []
    for j in range(draws):
        plan = sample_uniform_plan(rng, n_genes=n_genes, horizon=horizon)
        cells, _ = rollout_plan(graph, plan,
                                make_rng(eval_seed, "esc014-exec", episode.index, j),
                                x0=episode.start_cells, micro_steps=micro_steps, n_cells=n_cells)
        out.append(float(np.linalg.norm(profile(cells) - x_star)))
        plans.append(np.asarray(plan).tolist())
    return out, float(np.linalg.norm(episode.o_0 - x_star)), plans


def greedy_oracle_reference(seed: int, n_episodes: int, eval_seed: int) -> dict:
    """The greedy oracle on the SAME episodes, read from the committed shards.

    Each shard carries `config.graph_seed`, `config.episode_seed`, `config.episode_start` and
    `config.episode_count`, and `extra.per_episode.distance` in that block's order -- so episode
    indices are recovered exactly rather than guessed. The shard's own `seed` field is a shard
    index (`shard_23`), **not** a graph seed, which is the trap this function exists to avoid.

    Returns the mean over the first `n_episodes` only. Comparing a 50-episode reference against
    the oracle's 200-episode mean would put the difference between two episode sets into a row
    that claims to be one episode set. When a block is missing the result says `complete: false`
    and carries no mean, rather than averaging whatever happens to be on disk.
    """
    dist: dict[int, float] = {}
    start: dict[int, float] = {}
    seen_episode_seeds: set[int] = set()
    for path in sorted(GREEDY_ROOT.glob("shard_*.json")):
        rec = json.loads(path.read_text())
        conf = rec.get("config") or {}
        if int(conf.get("graph_seed", -1)) != seed:
            continue
        seen_episode_seeds.add(int(conf.get("episode_seed", -1)))
        first = int(conf.get("episode_start", 0))
        pe = (rec.get("extra") or {}).get("per_episode") or {}
        for offset, d in enumerate(pe.get("distance") or []):
            dist[first + offset] = float(d)
        for offset, d in enumerate(pe.get("distance_start") or []):
            start[first + offset] = float(d)

    if not dist:
        return {"complete": False, "n_found": 0,
                "why": f"no greedy-oracle shard carries config.graph_seed == {seed}"}
    if seen_episode_seeds != {eval_seed}:
        # A different episode seed is a different episode set; the rows would not be comparable.
        return {"complete": False, "n_found": len(dist),
                "why": (f"the shards were built with episode_seed {sorted(seen_episode_seeds)} "
                        f"and these references use {eval_seed}")}
    missing = [i for i in range(n_episodes) if i not in dist]
    if missing:
        return {"complete": False, "n_found": n_episodes - len(missing),
                "why": f"{len(missing)} of the first {n_episodes} episodes are not in the shards"}
    return {
        "complete": True,
        "n_found": n_episodes,
        "n_available": len(dist),
        "episode_seed": eval_seed,
        "distance_mean": float(np.mean([dist[i] for i in range(n_episodes)])),
        "distance_start_mean": (float(np.mean([start[i] for i in range(n_episodes)]))
                                if all(i in start for i in range(n_episodes)) else None),
    }


def add_greedy_row(greedy: dict, start_mean: float) -> dict:
    """The greedy-oracle columns, or none of them, with the reason recorded either way.

    The oracle reference is only comparable if it was measured on the same episodes, and the start
    distance is the shared quantity that proves it. Over the tolerance, the columns are dropped and
    `greedy_oracle_dropped_why` says so, because a reference table is read as one episode set and a
    caveat in a different file does not travel with the row.
    """
    if not greedy.get("complete"):
        return {"greedy_oracle_dropped_why": str(greedy.get("why", "shards incomplete"))}
    oracle_start = greedy.get("distance_start_mean")
    if oracle_start is None:
        return {"greedy_oracle_dropped_why": "the shards carry no per-episode start distance, so "
                                             "that these are the same episodes cannot be checked"}
    gap = abs(oracle_start - start_mean)
    if gap > START_AGREEMENT_TOL:
        return {"greedy_oracle_dropped_why": (
            f"the oracle shards' mean start distance is {oracle_start:.6f} and these episodes' is "
            f"{start_mean:.6f}, a gap of {gap:.6g} > {START_AGREEMENT_TOL:g}: the two are not "
            f"scoring the same episodes (a task override is the usual cause), so the oracle row "
            f"is dropped rather than reported")}
    return {"greedy_oracle_distance_mean": greedy["distance_mean"],
            "greedy_oracle_ratio_to_start": greedy["distance_mean"] / start_mean,
            "greedy_oracle_start_mean": oracle_start,
            "start_mean_agreement_abs": gap}


def pool_shards(results_root, experiment, seed: int, n_episodes: int, eval_seed: int,
                cell: str = "GRN-500") -> dict:
    """Reassemble one graph seed's shards into the seed-level references.

    Refuses a partial set rather than averaging what is present: a reference row computed over
    whichever chunks happened to finish is a different measurement from the one it claims to be,
    and it would silently flatter or punish whichever episodes ran.
    """
    folder = Path(results_root) / experiment / cell / "references"
    rnd: dict[int, float] = {}
    best: dict[int, float] = {}
    start: dict[int, float] = {}
    # The draws themselves, so that the pooled record is what `scripts/run.py --rank-fidelity`
    # reads. Without these the pooled file carries the item-1 row and nothing item 2 can use, and
    # the 256-draw array -- the only run there is -- would have to be re-rolled chunk by chunk at
    # 5.3 CPU-s a rollout to answer item 2. The shards already hold them; dropping them here was
    # the whole cost.
    dist: dict[int, list] = {}
    plan: dict[int, list] = {}
    draws: set[int] = set()
    for path in sorted(folder.glob("shard_*.json")):
        rec = json.loads(path.read_text())
        conf = rec.get("config") or {}
        if int(conf.get("graph_seed", -1)) != seed:
            continue
        if int(conf.get("validation_seed", -1)) != eval_seed:
            raise SystemExit(f"{path.name} was built with a different validation seed")
        draws.add(int(conf.get("draws", -1)))
        first = int(conf.get("episode_start") or 0)
        pe = (rec.get("extra") or {}).get("per_episode") or {}
        for off, v in enumerate(pe.get("random_mean") or []):
            rnd[first + off] = float(v)
        for off, v in enumerate(pe.get("best_of_k") or []):
            best[first + off] = float(v)
        for off, v in enumerate(pe.get("distance_start") or []):
            start[first + off] = float(v)
        for off, v in enumerate(pe.get("distances") or []):
            dist[first + off] = list(v)
        for off, v in enumerate(pe.get("plans") or []):
            plan[first + off] = list(v)

    missing = [i for i in range(n_episodes) if i not in rnd or i not in best or i not in start]
    if missing:
        raise SystemExit(
            f"seed {seed}: {len(missing)} of {n_episodes} episodes have no shard "
            f"(first missing: {missing[:5]}). Selecting a mean over a partial episode set is not "
            f"the reference it claims to be; run the missing chunks.")
    if len(draws) != 1:
        raise SystemExit(f"seed {seed}: shards disagree on --draws ({sorted(draws)})")

    r = [rnd[i] for i in range(n_episodes)]
    b = [best[i] for i in range(n_episodes)]
    s0 = [start[i] for i in range(n_episodes)]
    # Pooling the summary rows but not the draws would produce a file that LOOKS complete and
    # refuses at the far end with "carries no stored plans", an hour after the array finished.
    # Refused here, naming the episodes, unless every shard carried them.
    missing_draws = [i for i in range(n_episodes) if i not in dist or i not in plan]
    if missing_draws:
        raise SystemExit(
            f"seed {seed}: {len(missing_draws)} of {n_episodes} episodes have no stored plans "
            f"(first: {missing_draws[:5]}). The shards were written before the plans were kept, "
            f"so item 2 cannot be answered from them; re-run the chunks.")
    d = [dist[i] for i in range(n_episodes)]
    pl = [plan[i] for i in range(n_episodes)]
    if any(len(x) != len(d[0]) for x in d):
        raise SystemExit(
            f"seed {seed}: the shards hold different numbers of draws per episode "
            f"({sorted({len(x) for x in d})}); they are not one sample.")
    start_mean = float(np.mean(s0))
    metrics = {
        "n_episodes": n_episodes,
        "draws_per_episode": draws.pop(),
        "reference_draws": REFERENCE_DRAWS,
        "random_plan_distance_mean": float(np.mean(r)),
        "best_of_k_distance_mean": float(np.mean(b)),
        "distance_start_mean": start_mean,
        "random_plan_ratio_to_start": float(np.mean(r)) / start_mean,
        "best_of_k_ratio_to_start": float(np.mean(b)) / start_mean,
        "start_ratio_to_start": 1.0,
    }
    greedy = greedy_oracle_reference(seed, n_episodes, eval_seed)
    metrics.update(add_greedy_row(greedy, start_mean))
    return {"metrics": metrics, "per_episode": {"random_mean": r, "best_of_k": b,
                                                "distance_start": s0,
                                                "distances": d, "plans": pl}, "greedy": greedy}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="grn500")
    ap.add_argument("--seed", type=int, required=True, help="the GRAPH seed (0, 1, 2, ...)")
    ap.add_argument("--episodes", type=int, default=None,
                    help="default: protocol.validation_episodes")
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--experiment", default="_smoke/esc014-references")
    ap.add_argument("--graph-cache", default=None)
    ap.add_argument("--require-graph-cache", action="store_true")
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--episode-start", type=int, default=None,
                    help="run a CHUNK of this seed's episodes, starting here. The record is a "
                         "shard, not a seed, and --pool reassembles the chunks. Uses the same "
                         "chunk_id and the same tiling rule as scripts/greedy_oracle.py.")
    ap.add_argument("--episode-count", type=int, default=None,
                    help="how many episodes the chunk holds; defaults to --episodes")
    ap.add_argument("--pool", action="store_true",
                    help="reassemble this seed's shards into one seed record and exit")
    ap.add_argument("override", nargs="*", default=[],
                    help="bare key=value overrides, as scripts/run.py takes them")
    args = ap.parse_args()

    # The same layer order `scripts/run.py` uses: base, method, then task last (a task owns
    # task-level facts). The method layer is irrelevant here -- nothing below reads it -- but
    # loading the stack the runner loads is what keeps `n_cells`, `micro_steps` and the protocol
    # block identical to the run these references are compared against.
    cfg = load_config(ROOT / "configs/base.yaml",
                      ROOT / "configs/methods/lf_shoot.yaml",
                      ROOT / f"configs/tasks/{args.task}.yaml",
                      overrides=[f"seed={args.seed}", *args.override])
    task = cfg["task"]
    protocol = cfg["protocol"]
    n_genes = int(task["n_genes"])
    horizon = int(task["horizon"])
    micro_steps = int(task["micro_steps"])
    n_cells = int(task["n_cells"])
    n_episodes = args.episodes or int(protocol["validation_episodes"])
    eval_seed = int(protocol["validation_seed"])

    if args.pool:
        pooled = pool_shards(args.results_root, args.experiment, args.seed, n_episodes,
                             eval_seed, cell=task_label(cfg))
        for k, v in pooled["metrics"].items():
            print(f"  {k} = {v}")
        save_result(args.results_root, args.experiment, task_label(cfg), "references",
                    args.seed, metrics=pooled["metrics"],
                    config={"task": args.task, "graph_seed": int(args.seed),
                            # `draws` in the same place a shard carries it, so a reader does not
                            # have to know which of the two kinds of record it is holding.
                            "draws": int(pooled["metrics"]["draws_per_episode"]),
                            "validation_seed": eval_seed, "episode_set": "validation",
                            "episodes": n_episodes, "pooled_from": "shard_*.json"},
                    device="cpu", wall_time_s=0.0,
                    extra={"per_episode": pooled["per_episode"],
                           "greedy_oracle_lookup": pooled["greedy"]})
        return 0

    gspec = graph_spec(args.seed, n_genes=n_genes,
                       mean_in_degree=int(task["mean_in_degree"]), micro_steps=micro_steps)
    if args.require_graph_cache and not graph_cache_path(args.graph_cache, gspec).is_file():
        raise SystemExit(
            f"--require-graph-cache: no prepared graph for seed {args.seed} at "
            f"{anonymise_path(str(graph_cache_path(args.graph_cache, gspec)))}. Prepare it on Fir "
            f"with `scripts/prepare_graph.py --task {args.task} --seed {args.seed}`.")
    t0 = time.time()
    graph, pool, hit = load_or_build(
        args.graph_cache, gspec, use_cache=True,
        workdir=Path(os.environ.get("SCRATCH_DIR", ROOT)) / f"scratch/esc014_ref_{args.seed}")
    print(f"[ref] graph seed {args.seed}: {graph.n_edges} edges, pool {len(pool)}"
          f"{' (prepared)' if hit else ' (built here)'}")

    split = CompositionalSplit.load(args.split_file) if args.split_file else None
    target = make_grn_target(graph, pool, eval_seed, horizon=horizon, n_cells=n_cells,
                             micro_steps=micro_steps, split=split)
    episodes = make_grn_episodes(pool, eval_seed, n_episodes=n_episodes, n_cells=n_cells)
    chunk = None
    if args.episode_start is not None:
        count = args.episode_count or n_episodes
        chunk = (args.episode_start, count)
        episodes = episodes[args.episode_start:args.episode_start + count]
        if len(episodes) != count:
            raise SystemExit(
                f"chunk [{args.episode_start}, {args.episode_start + count}) runs past the "
                f"{n_episodes} validation episodes; chunks must tile the list exactly")
    x_star = np.asarray(target.x_star)

    per_episode_mean, per_episode_best, starts = [], [], []
    all_distances, all_plans = [], []
    for ep in episodes:
        dists, d_start, plans = episode_references(graph, ep, x_star, args.draws, micro_steps,
                                                   n_cells, n_genes, horizon, eval_seed)
        # Item 1 is defined on 32 draws. When --draws is larger the first 32 are still exactly a
        # 32-draw sample -- one rng stream, consumed in order -- so the item-1 rows come from the
        # prefix and the item-2 rows from all of them, and the report says which is which.
        head = dists[:REFERENCE_DRAWS]
        per_episode_mean.append(float(np.mean(head)))
        per_episode_best.append(float(np.min(head)))
        starts.append(d_start)
        all_distances.append(dists)
        all_plans.append(plans)
        print(f"[ref] episode {ep.index}: random mean {per_episode_mean[-1]:.4f}, "
              f"best-of-{args.draws} {per_episode_best[-1]:.4f}, start {d_start:.4f}", flush=True)

    start_mean = float(np.mean(starts))
    metrics = {
        "n_episodes": len(episodes),
        "draws_per_episode": args.draws,
        "reference_draws": REFERENCE_DRAWS,
        "random_plan_distance_mean": float(np.mean(per_episode_mean)),
        "best_of_k_distance_mean": float(np.mean(per_episode_best)),
        "distance_start_mean": start_mean,
        "random_plan_ratio_to_start": float(np.mean(per_episode_mean)) / start_mean,
        "best_of_k_ratio_to_start": float(np.mean(per_episode_best)) / start_mean,
        "start_ratio_to_start": 1.0,
    }
    greedy = greedy_oracle_reference(args.seed, len(episodes), eval_seed)
    metrics.update(add_greedy_row(greedy, start_mean))

    for k, v in metrics.items():
        print(f"  {k} = {v}")

    stem = "seed" if chunk is None else "shard"
    index = args.seed if chunk is None else chunk_id(args.seed, chunk[0], chunk[1])
    # `task_label(cfg)`, never a literal: a reduced-size run must not file itself under the real
    # task's directory, where a reader would take its numbers for GRN-500's.
    save_result(args.results_root, args.experiment, task_label(cfg), "references", index, stem=stem,
                metrics=metrics,
                config={"task": args.task, "draws": args.draws, "episodes": len(episodes),
                        "validation_seed": eval_seed, "episode_set": "validation",
                        # `graph_seed` is unambiguous; on a chunk the record's own index is the
                        # CHUNK id, exactly as in scripts/greedy_oracle.py, and a reader must not
                        # take it for the graph seed.
                        "graph_seed": int(args.seed),
                        "episode_start": None if chunk is None else chunk[0],
                        "episode_count": None if chunk is None else chunk[1],
                        "split_file": args.split_file},
                device="cpu", wall_time_s=time.time() - t0,
                extra={"per_episode": {"random_mean": per_episode_mean,
                                       "best_of_k": per_episode_best,
                                       "distance_start": starts,
                                       # all of them, and the plans that produced them: item 2
                                       # reads these instead of rolling out again
                                       "distances": all_distances,
                                       "plans": all_plans},
                       "greedy_oracle_lookup": greedy,
                       "graph_cache_hit": bool(hit)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

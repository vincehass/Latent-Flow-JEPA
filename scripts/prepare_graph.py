#!/usr/bin/env python
"""Build a seed's graph and start-state pool on a CPU, so no GPU job has to.

Instruction 016 3, the ruling on ESC-011. `scripts/run.py` opens with ~75 seconds of SERGIO
calibration and burn-in integration -- `fixed_overhead_s` 75.01 in the GPU cost probe of
2026-12-14 -- during which the GPU does nothing. A run is now a chain of ten-minute GPU jobs
because ten-minute jobs are the only ones that start on Fir (~15 minutes' wait, against 13.9
hours for a two-hour request), so that overhead is 12.5 % of every link and is paid at every
link. This script pays it once, in the CPU partition, where the wait is minutes.

    python scripts/prepare_graph.py --task grn500 --seed 0
    slurm/submit.sh cpu "python scripts/prepare_graph.py --task grn500 --seed" 0-9

It writes nothing a result depends on that `run.py` would not have computed itself: the cache key
covers every argument of `sample_graph` and `start_state_pool` and the commit that wrote the file,
`run.py` refuses an entry whose specification is not equal to the one it asks for, and a miss just
costs the 75 seconds. `tests/test_grn_cache.py` pins that the prepared graph and a graph built in
the run are the same arrays.

The key carries the git sha, so a commit that changes `latentflow/envs/grn.py` invalidates every
prepared graph -- deliberately, because such a commit changes the network. Re-run this before the
chain, not after; a chain's links all share one commit.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from latentflow.envs.grn_cache import cache_key, cache_path, graph_spec, load, load_or_build, save
from latentflow.utils.config import load_config
from latentflow.utils.results import anonymise_path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="grn500", help="configs/tasks/<task>.yaml")
    ap.add_argument("--seed", type=int, required=True,
                    help="the graph seed: a final run's own seed, or the single tuning graph")
    ap.add_argument("--graph-cache", default=None, help="where to write; see grn_cache.cache_root")
    ap.add_argument("--force", action="store_true",
                    help="rebuild and overwrite an entry that is already there")
    # Bare key=value, the same form `scripts/run.py` takes, and read through the same loader. The
    # key has to be built from the resolved task, so a run that overrides `task.micro_steps` and a
    # prepare job that does not would be two different graphs; passing the overrides to both is
    # the only way they agree. Optional flags must come before these: argparse cannot resume a
    # `nargs="*"` positional.
    ap.add_argument("overrides", nargs="*", default=[],
                    help="task overrides, e.g. task.n_genes=60 -- the same ones the run gets")
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{args.task}.yaml",
                      overrides=args.overrides)
    task = cfg["task"]
    spec = graph_spec(args.seed, n_genes=int(task["n_genes"]),
                      mean_in_degree=int(task["mean_in_degree"]),
                      micro_steps=int(task["micro_steps"]))
    path = cache_path(args.graph_cache, spec)
    if path.is_file() and not args.force:
        # Reading it back is the point: an entry that cannot be loaded is worse than none, because
        # the GPU link would discover it. `load` also re-checks the stored specification.
        graph, pool = load(args.graph_cache, spec)
        print(f"[prepare] already there: {anonymise_path(path)} "
              f"({graph.n_edges} edges, pool {pool.shape})")
        return 0

    t0 = time.time()
    tag = os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"
    graph, pool, _ = load_or_build(
        args.graph_cache, spec, use_cache=False,
        workdir=Path(os.environ.get("SCRATCH_DIR", ROOT)) / f"scratch/grn_prepare_{args.seed}_{tag}")
    built = time.time() - t0
    written = save(args.graph_cache, spec, graph, pool)
    # Read back what was written, from disk, before saying it is done: the arrays have to come
    # back as the arrays that went in, or the GPU chain inherits a bad graph.
    again, again_pool = load(args.graph_cache, spec)
    assert again.n_edges == graph.n_edges, "the graph did not survive the round trip"
    assert (again_pool == pool).all(), "the start-state pool did not survive the round trip"
    assert (again.steady_state == graph.steady_state).all(), "the steady state changed on disk"
    print(f"[prepare] seed {args.seed}: {graph.n_edges} edges, pool {pool.shape}, "
          f"{built:.1f} s to build, key {cache_key(spec)[:12]} -> {anonymise_path(written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

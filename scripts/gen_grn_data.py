#!/usr/bin/env python
"""GRN-500 end-point dataset generation, and the CPU-cost pilot behind the BUDGET row (M1.1).

The appendix (section Tasks, GRN-500) asks for 30,000 training and 5,000 validation plans per
seed, half uniform and half from the expert, storing only `(o_0, a_{0:4}, o_5)`. This script
generates the **uniform** half and measures what generation costs. The expert half is blocked on
the DP expert (see ESCALATIONS.md); `--source` will take `expert` once that exists.

Two modes, same code path:

* `--mode pilot` (default): roll out `--n-plans` plans, write no dataset, and record CPU seconds
  per plan / per micro-step / per graph, peak RSS, the reward scale and a convergence curve for
  the 1,000 micro-steps. The record goes to `results/_smoke/` -- it is a cost measurement, never
  a paper number.
* `--mode data`: roll out plans and write the end-point dataset shard to `--out`.

    python scripts/gen_grn_data.py --mode pilot --graph-seed 0 --n-plans 60 --shard 0

The last positional-looking argument is `--shard`, which `slurm/fir_cpu_array.sbatch` appends as
`$SLURM_ARRAY_TASK_ID`, so the array index selects the shard of the plan stream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

# 500-element numpy ops gain nothing from threads and a thread pool would corrupt the
# per-plan CPU-second measurement, which is the point of the pilot.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # imported after the env block above on purpose

from latentflow.envs.grn import (
    HORIZON,
    MICRO_STEPS,
    N_CELLS,
    N_GENES,
    log_reward,
    profile,
    rollout_plan,
    sample_graph,
    sample_uniform_plan,
)
from latentflow.utils.results import save_result
from latentflow.utils.seed import make_rng

TRAIN_PLANS = 30_000
VAL_PLANS = 5_000


def graph_fingerprint(graph) -> str:
    """A hash of the calibrated network, so VERIFY can confirm every shard built the same graph."""
    h = hashlib.sha256()
    for part in (graph.edge_reg, graph.edge_target, graph.edge_k_abs, graph.edge_hill,
                 graph.edge_half, graph.basal, graph.decay, graph.noise_q, graph.steady_state):
        h.update(np.ascontiguousarray(np.asarray(part, dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


def peak_rss_mb() -> float:
    """Peak RSS of this process. ru_maxrss is bytes on macOS, kibibytes on Linux."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024**2) if os.uname().sysname == "Darwin" else raw / 1024


def target_profile(graph, graph_seed: int, micro_steps: int, horizon: int,
                   n_cells: int) -> np.ndarray:
    """x*: the profile of a held-out target state (appendix section Tasks).

    One plan drawn from a stream disjoint from the dataset's, rolled out in the true environment.
    """
    rng = make_rng(graph_seed, "grn-target")
    plan = sample_uniform_plan(rng, n_genes=graph.n_genes, horizon=horizon)
    cells, _ = rollout_plan(graph, plan, rng, micro_steps=micro_steps, n_cells=n_cells)
    return profile(cells)


def convergence_curve(traces: np.ndarray) -> dict:
    """How far each recorded step is from the end of its own 1,000-step segment.

    `traces` is (n_plans, n_segments, n_records, n_genes). For record r of a segment,
    d(r) = ||x_r - x_last|| / ||x_last||; the curve is the median over plans and segments. The
    dynamics are stochastic, so d never reaches 0: the floor is estimated from the last fifth of
    the records, and `steps_to_within_2x_floor` is the first record at twice that floor. If that
    is well below the end, fewer micro-steps would change no appendix value except the stated
    1,000 -- which would be a deviation, so it is only ever *proposed* here.
    """
    flat = traces.reshape(-1, traces.shape[-2], traces.shape[-1])
    last = flat[:, -1:, :]
    d = np.linalg.norm(flat - last, axis=-1) / np.maximum(np.linalg.norm(last, axis=-1), 1e-12)
    curve = np.median(d, axis=0)
    floor = float(np.mean(curve[max(1, len(curve) * 4 // 5):]))
    within = np.flatnonzero(curve <= 2.0 * floor)
    return {
        "curve_median_rel_distance_to_segment_end": [float(v) for v in curve],
        "curve_q90_rel_distance_to_segment_end": [float(v) for v in np.quantile(d, 0.9, axis=0)],
        "noise_floor_rel": floor,
        "first_record_within_2x_floor": int(within[0]) if within.size else -1,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["pilot", "data"], default="pilot")
    ap.add_argument("--graph-seed", type=int, default=0, help="seed k: one fixed graph per seed")
    ap.add_argument("--n-plans", type=int, default=60, help="plans this shard rolls out")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--source", choices=["uniform"], default="uniform",
                    help="expert plans are blocked on the DP expert (ESCALATIONS.md)")
    ap.add_argument("--n-genes", type=int, default=N_GENES)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--micro-steps", type=int, default=MICRO_STEPS)
    ap.add_argument("--n-cells", type=int, default=N_CELLS, help="cells per condition (D-14)")
    ap.add_argument("--record-every", type=int, default=0,
                    help="pilot: record the state every N micro-steps for the convergence curve")
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--out", default=None, help="--mode data: .npz path for this shard")
    ap.add_argument("--save-cells", action="store_true",
                    help="also store the final cell population; the DE-gene F1 column needs it, "
                         "so the compositional eval set is generated with this on")
    ap.add_argument("--shard", type=int, default=0, help="appended by fir_cpu_array.sbatch")
    args = ap.parse_args()

    t_graph = time.process_time()
    w_graph = time.perf_counter()
    # Per-shard workdir: every array task builds the same graph from the same seed, but they
    # would otherwise write SERGIO's input files to the same path at the same time.
    graph = sample_graph(args.graph_seed, n_genes=args.n_genes,
                         workdir=Path("scratch") / f"grn_graph_{args.graph_seed}_{args.shard}")
    cpu_graph_s = time.process_time() - t_graph
    wall_graph_s = time.perf_counter() - w_graph

    x_star = target_profile(graph, args.graph_seed, args.micro_steps, args.horizon,
                            args.n_cells)

    t0 = time.process_time()
    w0 = time.perf_counter()
    plans, ends, traces, log_rewards, populations = [], [], [], [], []
    for i in range(args.n_plans):
        idx = args.shard * args.n_plans + i      # disjoint slices of one plan stream
        rng = make_rng(args.graph_seed, "grn-plan", idx)
        plan = sample_uniform_plan(rng, n_genes=args.n_genes, horizon=args.horizon)
        cells, tr = rollout_plan(graph, plan, rng, micro_steps=args.micro_steps,
                                 n_cells=args.n_cells, record_every=args.record_every)
        x_T = profile(cells)
        plans.append(plan.reshape(-1))
        ends.append(x_T.astype(np.float32))
        log_rewards.append(log_reward(x_T, x_star))
        if args.save_cells:
            populations.append(cells.astype(np.float32))
        if tr is not None:
            traces.append(tr.reshape(args.horizon, -1, args.n_genes))
    cpu_plans_s = time.process_time() - t0
    wall_plans_s = time.perf_counter() - w0

    plans_arr = np.asarray(plans, dtype=np.int16)
    ends_arr = np.asarray(ends, dtype=np.float32)
    micro_steps_total = args.n_plans * args.horizon * args.micro_steps

    metrics = {
        "n_plans": args.n_plans,
        "cpu_s_per_plan": cpu_plans_s / max(args.n_plans, 1),
        "cpu_s_per_micro_step": cpu_plans_s / max(micro_steps_total, 1),
        "cpu_s_per_graph_incl_steady_state": cpu_graph_s,
        "wall_s_per_graph_incl_steady_state": wall_graph_s,
        "wall_s_per_plan": wall_plans_s / max(args.n_plans, 1),
        "peak_rss_mb": peak_rss_mb(),
        "log_reward_median": float(np.median(log_rewards)),
        "log_reward_max": float(np.max(log_rewards)),
        "bytes_per_plan_stored": float(plans_arr.itemsize * args.horizon
                                       + ends_arr.itemsize * args.n_genes),
        "n_cells": args.n_cells,
        # projections: one graph per seed, 30,000 train + 5,000 validation plans, 10 seeds
        "projected_cpu_h_per_seed": (cpu_graph_s + (TRAIN_PLANS + VAL_PLANS)
                                     * cpu_plans_s / max(args.n_plans, 1)) / 3600.0,
        "projected_cpu_h_all_10_seeds": 10 * (cpu_graph_s + (TRAIN_PLANS + VAL_PLANS)
                                              * cpu_plans_s / max(args.n_plans, 1)) / 3600.0,
    }
    if traces:
        metrics.update(convergence_curve(np.asarray(traces)))

    config = {
        "mode": args.mode, "source": args.source, "graph_seed": args.graph_seed,
        "n_genes": args.n_genes, "horizon": args.horizon, "micro_steps": args.micro_steps,
        "n_cells": args.n_cells,
        "n_plans": args.n_plans, "n_shards": args.n_shards, "shard": args.shard,
        "record_every": args.record_every,
        "n_edges": graph.n_edges, "mean_in_degree": graph.mean_in_degree,
        "graph_fingerprint": graph_fingerprint(graph),
    }

    if args.mode == "data":
        out = Path(args.out or f"data/grn500/seed_{args.graph_seed}/shard_{args.shard}.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"x0": graph.steady_state.astype(np.float32), "plans": plans_arr,
                   "x_T": ends_arr, "x_star": x_star.astype(np.float32),
                   "log_reward": np.asarray(log_rewards)}
        if populations:
            payload["cells_T"] = np.asarray(populations)
        np.savez_compressed(out, **payload)
        metrics["shard_bytes_on_disk"] = float(out.stat().st_size)

    path = save_result(args.results_root, "pilot-grn-cost", f"GRN-{args.n_genes}", args.source,
                       args.shard, metrics, config, device="cpu",
                       wall_time_s=wall_graph_s + wall_plans_s)
    print(json.dumps({"result": str(path), **{k: v for k, v in metrics.items()
                                              if not k.startswith("curve_")}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

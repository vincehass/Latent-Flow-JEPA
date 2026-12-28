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
    N_POOL_CELLS,
    draw_start_cells,
    initial_cells,
    integrate,
    log_reward,
    profile,
    rollout_plan,
    sample_graph,
    sample_uniform_plan,
    start_state_pool,
)
from latentflow.utils.results import anonymise_path, peak_rss_mb, save_result
from latentflow.utils.seed import make_rng

TRAIN_PLANS = 30_000
VAL_PLANS = 5_000
# The appendix asks for "30,000 training and 5,000 validation plans" per seed. The split is by
# position in the plan stream: index < 30,000 is training, the rest validation. The stream is
# `make_rng(graph_seed, "grn-plan", index)`, so the split is a property of the index and does not
# depend on how the generation was sharded.
TRAIN_PLAN_INDEX_BELOW = TRAIN_PLANS


def graph_fingerprint(graph) -> str:
    """A hash of the calibrated network, so VERIFY can confirm every shard built the same graph."""
    h = hashlib.sha256()
    for part in (graph.edge_reg, graph.edge_target, graph.edge_k_abs, graph.edge_hill,
                 graph.edge_half, graph.basal, graph.decay, graph.noise_q, graph.steady_state):
        h.update(np.ascontiguousarray(np.asarray(part, dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


def target_profile(graph, graph_seed: int, micro_steps: int, horizon: int,
                   n_cells: int) -> np.ndarray:
    """One reference `x*` per seed, used **only** to report the reward scale in the pilot.

    It is not part of the dataset: `app:tasks` stores `(o_0, a_{0:4}, o_5)` and nothing else, and
    the evaluation episodes draw their own targets from the separate `eval_seed`. Having one here
    is what lets the pilot say what `log R` looks like (ESC-004).
    """
    rng = make_rng(graph_seed, "grn-target")
    plan = sample_uniform_plan(rng, n_genes=graph.n_genes, horizon=horizon)
    cells, _ = rollout_plan(graph, plan, rng, micro_steps=micro_steps, n_cells=n_cells)
    return profile(cells)


def convergence_curve(traces: np.ndarray) -> dict:
    """Does a 1,000-micro-step segment finish relaxing, and is 1,000 steps enough?

    `traces` is (n_plans, n_segments, n_records, n_genes) of *profiles*. Three numbers, because
    the obvious one is misleading: the chemical Langevin equation has a stationary **distribution**,
    not a fixed point, so a profile never stops moving and distance-to-the-endpoint can never
    reach 0.

    * `start_to_end_rel`: ||x_first - x_last|| / ||x_last|| within a segment -- how far the
      profile travels over the whole segment.
    * `half_to_half_rel`: ||mean(first half) - mean(second half)|| / ||mean(second half)|| --
      whether the profile's *level* is still moving. Small means the segment has relaxed and the
      rest is fluctuation; large means 1,000 micro-steps is not enough.
    * the curve of distance-to-the-endpoint, for the record, with its floor estimated from the
      records before the last (which is identically 0 and would drag the floor down).
    """
    flat = traces.reshape(-1, traces.shape[-2], traces.shape[-1])
    last = flat[:, -1:, :]
    d = np.linalg.norm(flat - last, axis=-1) / np.maximum(np.linalg.norm(last, axis=-1), 1e-12)
    curve = np.median(d, axis=0)
    n_rec = flat.shape[1]
    half = n_rec // 2
    m1, m2 = flat[:, :half].mean(axis=1), flat[:, half:].mean(axis=1)
    half_to_half = np.linalg.norm(m1 - m2, axis=-1) / np.maximum(np.linalg.norm(m2, axis=-1), 1e-12)
    start_to_end = d[:, 0]
    tail = curve[max(1, n_rec * 4 // 5):max(2, n_rec - 1)]
    floor = float(np.mean(tail)) if tail.size else float("nan")
    return {
        "curve_median_rel_distance_to_segment_end": [float(v) for v in curve],
        "noise_floor_rel": floor,
        "start_to_end_rel_median": float(np.median(start_to_end)),
        "half_to_half_rel_median": float(np.median(half_to_half)),
        "half_to_half_rel_q90": float(np.quantile(half_to_half, 0.9)),
    }


def convergence_probe(graph, graph_seed: int, micro_steps: int, n_cells: int,
                      n_plans: int, windows: int = 3) -> dict:
    """Is 1,000 micro-steps enough for a knockout to finish taking effect?

    Apply one knockout and integrate `windows` consecutive segments of `micro_steps` without any
    further intervention, then compare each window's mean profile with the last window's. If the
    relaxation finished inside the first window, window 1 already agrees with window 3 to within
    the fluctuation that separates window 2 from window 3 -- the latter is the noise yardstick,
    since nothing happens between them. If it did not, window 1 sits further away.
    """
    rng = make_rng(graph_seed, "grn-convergence-probe")
    rel = []
    for _ in range(n_plans):
        gene = int(rng.integers(0, graph.n_genes))
        knocked = np.zeros(graph.n_genes, dtype=bool)
        knocked[gene] = True
        x = initial_cells(graph, n_cells)
        means = []
        for _w in range(windows):
            x, tr = integrate(x, graph, micro_steps, rng, knocked,
                              record_every=max(1, micro_steps // 20))
            means.append(tr.mean(axis=0))
        means = np.asarray(means)
        ref = means[-1]
        rel.append(np.linalg.norm(means - ref, axis=-1) / np.linalg.norm(ref))
    rel = np.asarray(rel)                                  # (n_plans, windows)
    med = np.median(rel, axis=0)
    return {
        "probe_windows": windows,
        "probe_window_rel_distance_to_last_median": [float(v) for v in med],
        # window-to-window fluctuation with nothing happening: the yardstick
        "probe_noise_yardstick_rel": float(med[-2]) if windows >= 2 else float("nan"),
        "probe_first_window_rel": float(med[0]),
        "probe_relaxed_within_one_window": bool(windows >= 2 and med[0] <= 2.0 * med[-2]),
    }


def admissible_uniform_plan(rng, comp, n_genes: int, horizon: int, max_draws: int = 100):
    """A uniform plan the compositional split accepts, or None if `max_draws` all failed.

    About 12.5 % of uniform plans knock out a held-out pair, so a redraw is rare and 100
    consecutive failures cannot happen by chance.
    """
    for _ in range(max_draws):
        plan = sample_uniform_plan(rng, n_genes=n_genes, horizon=horizon)
        if comp is None or bool(comp.plans_are_training(plan.reshape(1, -1))[0]):
            return plan
    return None


def expert_plan(graph, rng, comp, n_genes: int, horizon: int, micro_steps: int, n_cells: int,
                start_cells, x_star, k: int):
    """`app:tasks`'s expert half: the best of `k` plans **scored in the true simulator**.

    Instruction 015 §5 (Vincent, 2026-12-14) names this the "cheap expert", against D-29's greedy
    oracle which searches all 501 actions at every step. It depends only on `o_0` -- through
    `start_cells` -- and on the graph and the target, which is what `app:tasks` requires of the
    expert and what `ass:unconf` needs of the data: it never sees the plan index, the split's
    held-out side, or anything the world model will later be asked to predict.

    Every candidate is drawn through `admissible_uniform_plan`, so no expert plan knocks out a
    held-out pair -- D-22 keeps those out of training by construction, and an expert that reached
    for them would put them in training through the back door, which is exactly the breach
    `tab:cipe`'s seen/unseen gap would then fail to measure.

    Selection and execution use **different** noise draws, so the stored `x_T` is a fresh outcome
    the expert did not get to select against. Returning the selection rollout instead would store
    the best of `k` noise draws as if it were one draw, which biases every end point the world
    model trains on towards luck.
    """
    best, best_d = None, np.inf
    for j in range(k):
        plan = admissible_uniform_plan(rng, comp, n_genes, horizon)
        if plan is None:
            return None
        cells, _ = rollout_plan(graph, plan, rng, x0=start_cells, micro_steps=micro_steps,
                                n_cells=n_cells)
        d = float(np.linalg.norm(profile(cells) - x_star))
        if d < best_d:
            best, best_d = plan, d
    return best


def task_expert_fraction(path: str | Path = "configs/tasks/grn500.yaml") -> float:
    """`expert_fraction` as the task config declares it, so the generator reads the real number."""
    import yaml
    with open(Path(__file__).resolve().parents[1] / path) as handle:
        return float(yaml.safe_load(handle)["task"]["expert_fraction"])


def expert_plans_per_seed(expert_fraction: float, n_train: int = TRAIN_PLANS,
                          n_val: int = VAL_PLANS) -> int:
    """How many of a seed's plans come from the expert.

    `configs/tasks/grn500.yaml` has carried `expert_fraction: 0.5` since M1.1 and **no code read
    it** -- a grep found the key in that file and nowhere else (ESC-009 part 3). This is the
    function that reads it, so the pre-registered split of `app:tasks` ("half uniformly at random
    and half from the expert") is a number the code uses rather than a comment.
    """
    if not 0.0 <= expert_fraction <= 1.0:
        raise ValueError(f"expert_fraction must be in [0, 1], got {expert_fraction}")
    return round(expert_fraction * (n_train + n_val))


def enumerated_plan(source: str, idx: int, comp, n_genes: int, horizon: int):
    """Main-2's evaluation conditions, by index: deterministic, not sampled.

    `app:extra`'s Main-2 is evaluated on the compositional split's **held-out pairs** -- plans
    that by construction never appear in training (D-22), so they cannot come from the training
    stream and have to be enumerated. `app:metrics` CIPE: "For a held-out gene pair (g,h):
    (1/G)||x_hat_T - x_T||_2 for the double knockout".

    The two knockouts go at **steps 0 and 1**, the rest of the horizon being no-ops. The appendix
    says "the double knockout" without placing it, and the placement is not free: `rollout_plan`
    integrates `micro_steps` after every action, no-ops included, so a knockout at step 0 has four
    more integration windows to settle than one at step 4. Earliest is the choice that makes
    `x_T` closest to the pair's settled state, which is what the end-point metric is about.
    Recorded as D-35. `singles` is the same with one knockout, for Main-2's "single-gene marginal
    difference between splits" and for GEARS' single-gene training data.

    Returns `None` once `idx` runs past the list, which is how a shard knows it is done.
    """
    plan = np.zeros((horizon, 1), dtype=np.int64)
    if source == "control":
        # The unperturbed condition: the all-no-op plan, which is what a control IS (VERIFY 024,
        # instruction 014 section 3). `tab:cipe`'s DE-gene F1 tests both the true and the predicted
        # population against it, so it is one condition per seed, not one per pair -- the control
        # does not depend on which pair is being scored, and drawing a fresh one per pair would add
        # sampling noise to the comparison rather than remove any. Action 0 is the no-op (D-35), so
        # the zeros the plan is initialised with are already the plan.
        return plan if idx == 0 else None
    if source == "singles":
        if idx >= n_genes:
            return None
        plan[0, 0] = idx + 1                       # action g+1 knocks out gene g
        return plan
    if source == "held_out_pairs":
        if comp is None:
            raise ValueError("--source held_out_pairs needs --split-file: the pairs are the "
                             "split's, and a different split is a different evaluation set")
        if idx >= comp.n_held_out:
            return None
        g, h = (int(v) for v in comp.held_out_pairs[idx])
        if horizon < 2:
            raise ValueError(f"a double knockout needs horizon >= 2, got {horizon}")
        plan[0, 0], plan[1, 0] = g + 1, h + 1
        return plan
    raise ValueError(f"unknown source {source!r}")


def plans_per_seed(source: str, comp, n_genes: int, expert_fraction: float | None = None) -> int:
    """How many plans one seed of `source` actually holds.

    The uniform stream is `app:tasks`'s 30,000 + 5,000. An enumerated evaluation source is as long
    as the thing it enumerates: the split's held-out pairs, or one plan per gene.
    """
    if source == "uniform":
        return TRAIN_PLANS + VAL_PLANS
    if source == "expert":
        # `app:tasks`: "half uniformly at random and half from the expert". The fraction is read,
        # not assumed -- that is the whole point of `expert_plans_per_seed`.
        if expert_fraction is None:
            raise ValueError("the expert's share of a seed needs expert_fraction")
        return expert_plans_per_seed(expert_fraction)
    if source == "control":
        return 1
    if source == "singles":
        return int(n_genes)
    if source == "held_out_pairs":
        if comp is None:
            raise ValueError("held_out_pairs needs the split to know how many pairs there are")
        return int(comp.n_held_out)
    raise ValueError(f"unknown source {source!r}")


def _projections(source: str, comp, n_genes: int, cpu_graph_s: float, cpu_pool_s: float,
                 cpu_s_per_plan: float, expert_fraction: float | None = None,
                 shoot_k: int | None = None) -> dict:
    """Per-seed and 10-seed CPU-hour projections for `source`, named so they cannot be confused."""
    n = plans_per_seed(source, comp, n_genes, expert_fraction)
    per_seed = (cpu_graph_s + cpu_pool_s + n * cpu_s_per_plan) / 3600.0
    out = {"projected_plans_per_seed": n,
           "projected_cpu_h_per_seed": per_seed,
           "projected_cpu_h_all_10_seeds": 10 * per_seed}
    if source == "expert":
        # The expert half is needed for the ten run seeds AND for tuning seed 100 (instruction
        # 015 §5's own arithmetic), and 11 seeds is the number its 300-CPU-h cap is set against.
        out["projected_cpu_h_all_11_seeds"] = 11 * per_seed
        out["expert_fraction_used"] = float(expert_fraction)
        out["shoot_k"] = shoot_k
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["pilot", "data"], default="pilot")
    ap.add_argument("--graph-seed", type=int, default=0, help="seed k: one fixed graph per seed")
    ap.add_argument("--n-plans", type=int, default=60, help="plans this shard rolls out")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--source",
                    choices=["uniform", "expert", "held_out_pairs", "singles", "control"],
                    default="uniform",
                    help="uniform: the training stream. expert: `app:tasks`'s expert half, the "
                         "best of --shoot-k plans scored in the true simulator (instruction 015 "
                         "§5). held_out_pairs / singles: Main-2's evaluation conditions, "
                         "enumerated from --split-file rather than sampled, so every shard is "
                         "reproducible from its index alone. control: the single unperturbed "
                         "condition (the all-no-op plan), which `tab:cipe`'s DE-gene F1 tests both "
                         "populations against; use it with --save-cells, since the population is "
                         "the whole point of it")
    ap.add_argument("--shoot-k", type=int, default=10,
                    help="--source expert: how many candidate plans one expert plan picks from. "
                         "One expert plan costs about k uniform rollouts, so this IS the cost "
                         "multiplier instruction 015 §5 caps")
    ap.add_argument("--expert-fraction", type=float, default=None,
                    help="what share of a seed's plans the expert supplies; default is "
                         "configs/tasks/grn500.yaml's `expert_fraction`. Read by "
                         "`expert_plans_per_seed`, which the cost projection uses")
    ap.add_argument("--n-genes", type=int, default=N_GENES)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--micro-steps", type=int, default=MICRO_STEPS)
    ap.add_argument("--n-cells", type=int, default=N_CELLS, help="cells per condition (D-14)")
    ap.add_argument("--n-pool-cells", type=int, default=N_POOL_CELLS,
                    help="start-state pool per graph seed (D-17)")
    ap.add_argument("--convergence-probe", type=int, default=0,
                    help="pilot: also run this many 3-window knockout probes (is 1,000 enough?)")
    ap.add_argument("--record-every", type=int, default=0,
                    help="pilot: record the state every N micro-steps for the convergence curve")
    ap.add_argument("--record-steps", action="store_true",
                    help="--mode data: also store o_steps, the profiles at t = 1..T-1, which "
                         "D-85's multi-step term needs and no shipped shard carries (DEV-028). "
                         "The machinery already existed -- `--record-every` collects exactly these "
                         "profiles and `convergence_curve` reduces them to three numbers before "
                         "they are discarded -- so this costs no extra integration and the shards "
                         "are bit-identical in every other array.")
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--data-root", default="data/grn500",
                    help="--mode data: the shard path is <root>/seed_<k>/shard_<s>.npz, so the "
                         "array index can decide the file name (use $SCRATCH on Fir). An "
                         "enumerated --source must be written to its OWN root (e.g. "
                         "data/grn500_main2): the loader reads every shard under a seed, so "
                         "evaluation conditions sitting beside the training stream would join "
                         "the same validation split")
    ap.add_argument("--out", default=None,
                    help="--mode data: an explicit .npz path, overriding --data-root")
    ap.add_argument("--save-cells", action="store_true",
                    help="also store the final cell population; the DE-gene F1 column needs it, "
                         "so the compositional eval set is generated with this on")
    ap.add_argument("--shard", type=int, default=0, help="appended by fir_cpu_array.sbatch")
    ap.add_argument("--split-file", default=None,
                    help="data/splits/grn500_compositional.npz: skip any plan whose knockouts "
                         "contain a held-out gene pair, so the shard holds only plans admissible "
                         "in training (app:tasks, D-22). About 12.5%% of uniform plans are "
                         "skipped, and skipping them before the rollout is what makes it cheap")
    ap.add_argument("--split", choices=["stream", "train", "validation"], default="stream",
                    help="'stream' writes whatever plan indices this shard owns and records which "
                         "of them are training (index < 30,000); the other two are for re-running "
                         "one side of the split on its own")
    args = ap.parse_args()
    if args.record_steps:
        # The flag has to switch the recording ON, or `rollout_plan` returns no trace and the key
        # would be silently absent from a shard generated with it. Refused rather than coerced when
        # `--record-every` is already set to something that does not divide a plan step: the
        # reshape to (horizon, records_per_action, n_genes) is exact only then, and a coarser
        # setting yields fewer than one record per action.
        if args.record_every == 0:
            args.record_every = args.micro_steps
        elif args.micro_steps % args.record_every != 0:
            raise SystemExit(
                f"--record-steps with --record-every {args.record_every}: it must divide "
                f"--micro-steps ({args.micro_steps}) so that each plan step ends on a recorded "
                f"profile. o_steps is taken as the last record of each step.")

    # `expert_fraction` comes from the task config unless the flag overrides it. Read here rather
    # than defaulted in `add_argument`, so that the number the paper pre-registered lives in one
    # place (`configs/tasks/grn500.yaml`) and the generator reads it -- ESC-009 part 3 found that
    # key in the config file and in no code at all.
    expert_fraction = args.expert_fraction
    if expert_fraction is None:
        expert_fraction = float(task_expert_fraction())

    t_graph = time.process_time()
    w_graph = time.perf_counter()
    # Per-shard workdir: every array task builds the same graph from the same seed, but they
    # would otherwise write SERGIO's input files to the same path at the same time.
    graph = sample_graph(args.graph_seed, n_genes=args.n_genes,
                         workdir=Path("scratch") / f"grn_graph_{args.graph_seed}_{args.shard}")
    cpu_graph_s = time.process_time() - t_graph
    wall_graph_s = time.perf_counter() - w_graph

    t_pool = time.process_time()
    pool = start_state_pool(graph, args.graph_seed, args.n_pool_cells, args.micro_steps)
    cpu_pool_s = time.process_time() - t_pool
    x_star = target_profile(graph, args.graph_seed, args.micro_steps, args.horizon,
                            args.n_cells)

    t0 = time.process_time()
    w0 = time.perf_counter()
    comp = None
    if args.split_file:
        from latentflow.envs.grn_split import CompositionalSplit
        comp = CompositionalSplit.load(args.split_file)
    plans, ends, traces, log_rewards, populations, starts = [], [], [], [], [], []
    step_profiles: list = []
    kept_indices, n_skipped = [], 0
    for i in range(args.n_plans):
        idx = args.shard * args.n_plans + i      # disjoint slices of one plan stream
        rng = make_rng(args.graph_seed, "grn-plan", idx)
        if args.source == "uniform":
            plan = sample_uniform_plan(rng, n_genes=args.n_genes, horizon=args.horizon)
            if comp is not None and not comp.plans_are_training(plan.reshape(1, -1))[0]:
                n_skipped += 1                    # a held-out pair: not admissible in training
                continue
        elif args.source == "expert":
            # The start state is drawn BEFORE the plan, because the expert may only see `o_0`
            # (`app:tasks`, ass:unconf) -- the uniform branch below draws it after the plan, which
            # is fine there because a uniform plan does not look at anything.
            start = draw_start_cells(pool, rng, args.n_cells)
            plan = expert_plan(graph, rng, comp, args.n_genes, args.horizon, args.micro_steps,
                               args.n_cells, start, x_star, args.shoot_k)
            if plan is None:
                n_skipped += 1
                continue
            kept_indices.append(idx)
            starts.append(profile(start).astype(np.float32))
            cells, tr = rollout_plan(graph, plan, rng, x0=start, micro_steps=args.micro_steps,
                                     n_cells=args.n_cells, record_every=args.record_every)
            x_T = profile(cells)
            plans.append(plan.reshape(-1))
            ends.append(x_T.astype(np.float32))
            log_rewards.append(log_reward(x_T, x_star))
            if args.save_cells:
                populations.append(cells.astype(np.float32))
            if tr is not None:
                reshaped = tr.reshape(args.horizon, -1, args.n_genes)
                traces.append(reshaped)
                if args.record_steps:
                    # The profile at the END of each action, and the first T-1 of them: t = T is
                    # `o_T`'s and t = 0 is `o_0`'s. `[:, -1]` rather than `[:, 0]` so the slice is
                    # right even if `--record-every` is finer than one record per action.
                    step_profiles.append(reshaped[:-1, -1, :].astype(np.float32))
            continue
        else:
            plan = enumerated_plan(args.source, idx, comp, args.n_genes, args.horizon)
            if plan is None:                      # this shard runs past the end of the list
                break
        kept_indices.append(idx)
        start = draw_start_cells(pool, rng, args.n_cells)       # this episode's o_0 (D-17)
        starts.append(profile(start).astype(np.float32))
        cells, tr = rollout_plan(graph, plan, rng, x0=start, micro_steps=args.micro_steps,
                                 n_cells=args.n_cells, record_every=args.record_every)
        x_T = profile(cells)
        plans.append(plan.reshape(-1))
        ends.append(x_T.astype(np.float32))
        log_rewards.append(log_reward(x_T, x_star))
        if args.save_cells:
            populations.append(cells.astype(np.float32))
        if tr is not None:
            reshaped = tr.reshape(args.horizon, -1, args.n_genes)
            traces.append(reshaped)
            if args.record_steps:
                step_profiles.append(reshaped[:-1, -1, :].astype(np.float32))
    cpu_plans_s = time.process_time() - t0
    wall_plans_s = time.perf_counter() - w0

    plans_arr = np.asarray(plans, dtype=np.int16)
    ends_arr = np.asarray(ends, dtype=np.float32)

    n_rolled = len(plans)                     # args.n_plans, less any skipped by the split
    metrics = {
        "n_plans": args.n_plans,
        "n_plans_rolled_out": n_rolled,
        "n_plans_skipped_held_out_pair": n_skipped,
        "cpu_s_per_plan": cpu_plans_s / max(n_rolled, 1),
        "cpu_s_per_micro_step": cpu_plans_s / max(n_rolled * args.horizon * args.micro_steps, 1),
        "cpu_s_per_graph_incl_steady_state": cpu_graph_s,
        "cpu_s_per_start_state_pool": cpu_pool_s,
        "wall_s_per_graph_incl_steady_state": wall_graph_s,
        "wall_s_per_plan": wall_plans_s / max(n_rolled, 1),
        "peak_rss_mb": peak_rss_mb(),
        "log_reward_median": float(np.median(log_rewards)),
        "log_reward_max": float(np.max(log_rewards)),
        "bytes_per_plan_stored": float(plans_arr.itemsize * args.horizon
                                       + 2 * ends_arr.itemsize * args.n_genes),
        # a seed needs 35,000 *admissible* plans, so the raw stream must be longer (D-22). Only
        # the uniform stream has an admissible fraction: an enumerated source skips nothing and
        # merely stops when the shard runs past the end of its list, so `n_rolled / n_plans` there
        # is "how much of the last shard was in range" wearing the name of a rejection rate --
        # 0.515 on the singles shard that covers 170 of 330 indices. Absent rather than misread.
        **({"admissible_fraction": n_rolled / max(args.n_plans, 1) if comp is not None else 1.0}
           if args.source == "uniform" else
           {"enumerated_conditions_written": n_rolled,
            "enumerated_indices_past_end": args.n_plans - n_rolled}),
        "n_cells": args.n_cells,
        # Projections, and they are the *source's* own size. The uniform stream's seed is 30,000
        # train + 5,000 validation plans; an enumerated evaluation source is the conditions the
        # split actually holds, which is 1,650 held-out pairs or 500 single genes -- a seed of
        # Main-2 is 2,150 conditions, not 35,000. Projecting 35,000 for it reported **344 CPU-h**
        # for a set that costs 22 (job 10469361_0), and a record that carries a number looking
        # like this job's cost and is 15x it is how a wrong figure reaches a budget row.
        **_projections(args.source, comp, args.n_genes, cpu_graph_s, cpu_pool_s,
                       cpu_plans_s / max(n_rolled, 1), expert_fraction, args.shoot_k),
    }
    if traces:
        metrics.update(convergence_curve(np.asarray(traces)))
    if args.convergence_probe:
        metrics.update(convergence_probe(graph, args.graph_seed, args.micro_steps,
                                         args.n_cells, args.convergence_probe))

    config = {
        "mode": args.mode, "source": args.source, "graph_seed": args.graph_seed,
        "n_genes": args.n_genes, "horizon": args.horizon, "micro_steps": args.micro_steps,
        "n_cells": args.n_cells,
        "n_plans": args.n_plans, "n_shards": args.n_shards, "shard": args.shard,
        "record_every": args.record_every, "data_root": anonymise_path(args.data_root),
        "split_file": anonymise_path(args.split_file),
        # instruction 007 2: the split's SHA-256 travels with every shard and every record, so a
        # shard generated under a different split cannot be loaded under this one unnoticed.
        "split_sha256": None if comp is None else comp.fingerprint(),
        "n_edges": graph.n_edges, "mean_in_degree": graph.mean_in_degree,
        "graph_fingerprint": graph_fingerprint(graph),
    }

    if args.mode == "data":
        out = Path(args.out or (Path(args.data_root) / f"seed_{args.graph_seed}"
                                / f"shard_{args.shard}.npz"))
        out.parent.mkdir(parents=True, exist_ok=True)
        indices = (np.asarray(kept_indices, dtype=np.int64) if comp is not None
                   else np.arange(args.shard * args.n_plans,
                                  args.shard * args.n_plans + args.n_plans))
        # app:tasks: "Only (o_0, a_{0:4}, o_5) is stored for end-point training."
        payload = {"o_0": np.asarray(starts), "plans": plans_arr, "o_T": ends_arr,
                   "unperturbed_profile": graph.steady_state.astype(np.float32),
                   "x_star_diagnostic": x_star.astype(np.float32),
                   "log_reward_diagnostic": np.asarray(log_rewards),
                   "plan_index": indices,
                   # An enumerated source is an *evaluation* set: `held_out_pairs` are the plans
                   # D-22 keeps out of training by construction, and `singles` measure the
                   # single-gene marginal. Their indices start at 0, so the uniform stream's
                   # `index < 30,000` rule would mark every one of them a training plan and the
                   # loader would train on the held-out pairs -- silently, and fatally for P2.
                   # An expert plan is a TRAINING plan -- it is half of `app:tasks`'s training
                   # stream -- so it follows the same index rule as the uniform half. Only the
                   # enumerated evaluation sources are never training.
                   "is_train": (indices < TRAIN_PLAN_INDEX_BELOW
                                if args.source in ("uniform", "expert")
                                else np.zeros(len(indices), dtype=bool)),
                   "plan_source": np.array(args.source),
                   "split_sha256": np.array("" if comp is None else comp.fingerprint())}
        if populations:
            payload["cells_T"] = np.asarray(populations)
        if step_profiles:
            # Absent, not empty, when the flag is off: a (0,)-shaped array would make the loader's
            # "does this shard carry it" test read as yes.
            payload["o_steps"] = np.asarray(step_profiles, dtype=np.float32)
        np.savez_compressed(out, **payload)
        metrics["shard_bytes_on_disk"] = float(out.stat().st_size)

    # `stem="shard"`: this index is a shard of one graph seed, not a run seed, and
    # `latentflow/stats/aggregate.py` reads `seed_*.json` (VERIFY report 006, note 4).
    #
    # The graph seed is in the *method*, not only in the record: without it all 10 graph seeds
    # write `.../uniform/shard_<s>.json` and only the last writer of each shard index survives.
    # The first full run lost 180 of its 200 cost records that way -- and, because the pilot's
    # records are committed under the same path, overwrote those in the clone's working tree.
    # Build report 013 §8 item 1.
    method = f"{args.source}_graph{args.graph_seed}" if args.mode == "data" else args.source
    path = save_result(args.results_root, "pilot-grn-cost", f"GRN-{args.n_genes}", method,
                       args.shard, metrics, config, device="cpu",
                       wall_time_s=wall_graph_s + wall_plans_s, stem="shard")
    print(json.dumps({"result": str(path), **{k: v for k, v in metrics.items()
                                              if not k.startswith("curve_")}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

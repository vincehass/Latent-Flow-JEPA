#!/usr/bin/env python
"""D-29's greedy oracle: calibrate `tau` and `R*`, and measure what an expert plan costs (ESC-009).

Two modes.

    # one seed: run the expert on this seed's validation episodes and store every episode
    python scripts/greedy_oracle.py --task grn500 --seed 0 --episodes 200

    # pool the seeds into the one calibration the eval code reads
    python scripts/greedy_oracle.py --task grn500 --pool

and one measurement mode that answers instruction 015 section 2 without calibrating anything:

    python scripts/greedy_oracle.py --task grn500 --seed 0 --cost-probe 2 --shoot-k 10

`tau` and `R*` are pooled over **all** validation episodes of **all** seeds, because
`app:metrics` defines one threshold per task. The episodes are the **validation** set
(`protocol.validation_seed`, with an admissible target -- ESC-008), never the test set: a
threshold calibrated on the episodes the paper reports would be fitted to them.

Instruction 015 sets the calibration size at 200 episodes x 10 seeds. That is deliberately larger
than the 50 validation episodes a tuning run scores on: a threshold is a maximum over episodes,
and a maximum keeps moving as episodes are added long after a mean has settled.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from latentflow.envs.grn import (
    profile,
    rollout_plan,
    sample_graph,
    sample_uniform_plan,
    start_state_pool,
)
from latentflow.envs.grn_split import CompositionalSplit
from latentflow.eval import evaluate_grn, make_grn_episodes, make_grn_target
from latentflow.eval.calibration import CALIBRATION_METHOD, calibrate, tau_from_distances
from latentflow.eval.greedy_oracle import greedy_oracle_plan
from latentflow.utils.config import load_config
from latentflow.utils.results import anonymise_path, save_result, task_label
from latentflow.utils.seed import make_rng

ROOT = Path(__file__).resolve().parents[1]
ORACLE_METHOD = "greedy_oracle"
CALIBRATION_EPISODES = 200        # instruction 015 section 1
CALIBRATION_SEEDS = tuple(range(10))


def cpu_seconds() -> float:
    """CPU seconds used by this process **and its workers**.

    `time.process_time()` counts this process only, so with `--workers 10` it would report a tenth
    of the work. Wall time has the opposite problem. `RUSAGE_CHILDREN` closes a finished pool's
    accounting into the parent, which is why this is read after the pool has exited.
    """
    return sum(getattr(resource.getrusage(who), field)
               for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
               for field in ("ru_utime", "ru_stime"))


def _plan_one(payload):
    """One episode's expert plan, in a worker process.

    Top-level so it pickles. Episodes are independent and every RNG here is derived from
    `(eval_seed, tag, episode.index, step)`, never from a shared stream or from how many episodes
    came before, so planning in parallel gives bit-identical plans to planning in series --
    `tests/test_greedy_oracle.py::test_parallel_planning_matches_serial_planning_exactly` is the
    check, because "it should be deterministic" is how a parallel rewrite usually stops being so.
    """
    graph, episode, x_star, horizon, micro_steps = payload
    return episode.index, greedy_oracle_plan(graph, episode, x_star, horizon=horizon,
                                             micro_steps=micro_steps)


def expert_plans(graph, episodes, x_star, horizon: int, micro_steps: int,
                 workers: int = 1) -> dict[int, np.ndarray]:
    """`{episode index: plan}`. One greedy episode is ~500 rollouts, so this is the whole cost.

    Parallel over episodes rather than over the 501 candidates at a step: an episode is coarse
    enough that process startup is noise, and it needs nothing shared.
    """
    payloads = [(graph, ep, x_star, horizon, micro_steps) for ep in episodes]
    if workers <= 1:
        return dict(_plan_one(p) for p in payloads)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_plan_one, payloads))


def build_task(cfg: dict, seed: int, workdir: Path):
    """The graph, start-state pool, validation target and validation episodes for one seed.

    Mirrors `scripts/run.py`'s tuning branch: the same `validation_seed`, the same admissible
    target, the same `make_grn_episodes`. It loads no dataset -- the expert reads the simulator,
    not the shards -- which is why this runs without the 125 MB of `.npz` a training run needs.
    """
    task = cfg["task"]
    n_genes, horizon = int(task["n_genes"]), int(task["horizon"])
    micro_steps, n_cells = int(task["micro_steps"]), int(task.get("n_cells", 32))
    graph = sample_graph(seed, n_genes=n_genes, mean_in_degree=int(task["mean_in_degree"]),
                         workdir=workdir)
    pool = start_state_pool(graph, seed, burn_in=micro_steps)
    split_file = ROOT / task["split_file"] if task.get("split_file") else None
    split = CompositionalSplit.load(split_file) if split_file is not None else None
    episode_seed = int(cfg["protocol"]["validation_seed"])
    target = make_grn_target(graph, pool, episode_seed, horizon=horizon, n_cells=n_cells,
                             micro_steps=micro_steps, split=split)
    return graph, pool, target, episode_seed, horizon, micro_steps, n_cells, n_genes


def cost_probe(graph, pool, target, episodes, horizon, micro_steps, n_cells, n_genes,
               shoot_k: int, n_plans: int, seed: int) -> dict:
    """Seconds per plan for the three plan sources instruction 015 section 2 compares.

    A uniform plan is the unit: it is what `scripts/gen_grn_data.py` writes today. The greedy
    expert and the best-of-k shooting expert are the two candidates for the expert half of the
    training data, and the point of measuring all three in one process is that they then share a
    machine, a graph and a cell count, so the ratios are comparable.
    """
    x_star = np.asarray(target.x_star)
    probe_episodes = episodes[:n_plans]

    t0 = time.time()
    for ep in probe_episodes:
        rng = make_rng(seed, "cost-uniform", ep.index)
        plan = sample_uniform_plan(rng, n_genes=n_genes, horizon=horizon)
        rollout_plan(graph, plan, make_rng(seed, "cost-uniform-exec", ep.index),
                     x0=ep.start_cells, micro_steps=micro_steps, n_cells=n_cells)
    uniform_s = (time.time() - t0) / len(probe_episodes)

    t0 = time.time()
    for ep in probe_episodes:
        rng = make_rng(seed, "cost-shoot", ep.index)
        best_d = np.inf
        for j in range(shoot_k):
            plan = sample_uniform_plan(rng, n_genes=n_genes, horizon=horizon)
            cells, _ = rollout_plan(graph, plan, make_rng(seed, "cost-shoot-exec", ep.index, j),
                                    x0=ep.start_cells, micro_steps=micro_steps, n_cells=n_cells)
            best_d = min(best_d, float(np.linalg.norm(profile(cells) - x_star)))
    shoot_s = (time.time() - t0) / len(probe_episodes)

    t0 = time.time()
    for ep in probe_episodes:
        greedy_oracle_plan(graph, ep, x_star, horizon=horizon, micro_steps=micro_steps)
    greedy_s = (time.time() - t0) / len(probe_episodes)

    # 17,500 expert plans per seed is half of GRN-500's 35,000 (30,000 train + 5,000 validation)
    # at `expert_fraction: 0.5`; 11 seeds is the 10 run seeds plus tuning seed 100.
    n_expert_plans, n_seeds = 17_500, 11
    total = n_expert_plans * n_seeds
    return {
        # Serial: `cost_probe` runs one plan at a time, so wall and CPU agree here. The names say
        # CPU because that is what a budget row needs, and `--workers` does not reach this path.
        "cost_probe_n_plans": len(probe_episodes),
        "cost_probe_shoot_k": shoot_k,
        "seconds_per_uniform_plan": uniform_s,
        "seconds_per_shoot_plan": shoot_s,
        "seconds_per_greedy_plan": greedy_s,
        "shoot_over_uniform": shoot_s / uniform_s if uniform_s else float("nan"),
        "greedy_over_uniform": greedy_s / uniform_s if uniform_s else float("nan"),
        "projected_cpu_hours_uniform_all_seeds": total * uniform_s / 3600.0,
        "projected_cpu_hours_shoot_all_seeds": total * shoot_s / 3600.0,
        "projected_cpu_hours_greedy_all_seeds": total * greedy_s / 3600.0,
    }


def chunk_id(seed: int, start: int, count: int) -> int:
    """A global index for one chunk, so two seeds' chunks never share a file name."""
    if start % count:
        raise SystemExit(
            f"--episode-start {start} is not a multiple of --episode-count {count}; chunks must "
            f"tile the episode list exactly or the pool would double-count or miss episodes")
    return int(seed) * 1000 + start // count


def episode_slice(args) -> tuple[int, int] | None:
    """`(start, count)` for a chunked task, or None for a whole seed.

    Chunks exist because one greedy episode costs ~0.49 CPU-h, so a seed's 200 episodes are ~8 h
    of wall time even at 16 workers, and on this cluster a multi-hour request waits where a
    40-minute one runs. A chunk is `--episode-start` plus `--episode-count` episodes of the same
    seed; the records are filed under `stem="shard"`, which `latentflow/stats/aggregate.py`
    deliberately does not glob, and `--pool` reassembles them by the graph seed each one records.
    """
    if args.episode_start is None:
        return None
    count = args.episode_count or args.episodes
    return int(args.episode_start), int(count)


def run_one_seed(args, cfg) -> Path:
    workdir = Path(args.workdir or (ROOT / "scratch")) / f"grn_graph_oracle_{args.seed}"
    (graph, pool, target, episode_seed, horizon, micro_steps, n_cells,
     n_genes) = build_task(cfg, args.seed, workdir)
    # The whole seed's episode list is built first and then sliced, so a chunk's episodes are the
    # SAME episodes with the same indices as in an unchunked run -- `make_grn_episodes` keys each
    # start state on its index, so slicing cannot shift them. A chunk that rebuilt a shorter list
    # would silently re-run episodes 0..C-1 under different names.
    episodes = make_grn_episodes(pool, episode_seed, n_episodes=args.episodes, n_cells=n_cells)
    chunk = episode_slice(args)
    if chunk is not None:
        start, count = chunk
        episodes = episodes[start:start + count]
        if not episodes:
            raise SystemExit(
                f"--episode-start {start} is past the end of this seed's {args.episodes} "
                f"episodes, so this task would write an empty record")

    t0 = time.time()
    cpu0 = cpu_seconds()
    metrics: dict = {}
    extra: dict = {}
    if args.cost_probe:
        metrics.update(cost_probe(graph, pool, target, episodes, horizon, micro_steps, n_cells,
                                  n_genes, args.shoot_k, args.cost_probe, args.seed))
        metrics["n_episodes"] = 0
    else:
        # Plan first (the expensive part, parallel), then execute through the SAME `evaluate_grn`
        # every method is scored by -- under the episode's own execution noise, which the expert
        # did not get to select against. See latentflow/eval/greedy_oracle.py on why that is what
        # makes tau achievable rather than a winner's-curse artefact.
        plans = expert_plans(graph, episodes, target.x_star, horizon, micro_steps, args.workers)
        plan_seconds = time.time() - t0
        outcome = evaluate_grn(episodes, lambda ep: plans[ep.index],
                               graph, target, micro_steps=micro_steps, n_cells=n_cells)
        d, lr = outcome["distance"], outcome["log_reward"]
        metrics.update({
            "n_episodes": len(d),
            "distance_mean": float(d.mean()), "distance_max": float(d.max()),
            "log_reward_mean": float(lr.mean()),
            "distance_start_mean": float(outcome["distance_start"].mean()),
            "distance_ratio_to_start": float(d.mean() / outcome["distance_start"].mean()),
            # This seed's threshold alone. The one the eval code reads is the pooled `--pool`
            # value; this is here so the per-seed spread is visible in the record.
            "tau_seed": tau_from_distances(d),
            "R_star_seed": float(lr.mean()),
            # WALL and CPU are different numbers as soon as --workers > 1, and only the second
            # one belongs in a budget. Job 10475095 recorded 226.6 "seconds_per_episode" at 10
            # workers; multiplied by 2,000 episodes that reads as 126 CPU-h against an actual
            # ~1,259 core-h -- understated tenfold, in the cheap direction, by a name that did not
            # say which clock it meant. So both are recorded and both say so.
            "wall_seconds_per_episode": (time.time() - t0) / max(len(d), 1),
            "cpu_seconds_per_episode": (cpu_seconds() - cpu0) / max(len(d), 1),
            # the planning half alone, which is what scales with the 501-action search
            "plan_wall_seconds_per_episode": plan_seconds / max(len(d), 1),
            "workers": int(args.workers),
        })
        extra["per_episode"] = {k: np.asarray(v).tolist() for k, v in outcome.items()
                                if k not in ("x_T",)}
    wall = time.time() - t0
    # A chunk is filed as a shard, indexed by the chunk id, with the graph seed in the config --
    # the convention `scripts/gen_grn_data.py` already uses for a shard of one graph seed. A whole
    # seed keeps `stem="seed"` and its own index, so an unchunked run is unchanged.
    stem = "seed" if chunk is None else "shard"
    index = args.seed if chunk is None else chunk_id(args.seed, chunk[0], chunk[1])
    return save_result(
        args.results_root, args.experiment, task_label(cfg), ORACLE_METHOD, index, metrics,
        {"task": args.task, "episodes": args.episodes, "episode_seed": episode_seed,
         "episode_set": "validation", "horizon": horizon, "micro_steps": micro_steps,
         "n_cells": n_cells, "n_genes": n_genes, "expert": "greedy_one_step_lookahead",
         "decision": "D-29", "escalation": "ESC-009",
         # `graph_seed` is the seed whose graph and episodes these are, and is the field `--pool`
         # groups by. On a chunk the record's own `seed` field is the CHUNK id, so a reader must
         # not take it for the graph seed -- hence a separate, unambiguous name.
         "graph_seed": int(args.seed),
         "episode_start": None if chunk is None else chunk[0],
         "episode_count": None if chunk is None else chunk[1],
         "cost_probe": int(args.cost_probe), "shoot_k": int(args.shoot_k),
         "workdir": anonymise_path(workdir)},
        "cpu", wall, extra or None, stem=stem)


def merge_chunks(records: list[dict], episodes_per_seed: int) -> list[dict]:
    """One record per graph seed, with the chunks of a seed concatenated in episode order.

    The tiling is checked rather than assumed: the chunks of a seed must start at 0, be
    contiguous, not overlap, and -- unless the seed is short, which the caller reports -- cover
    the whole episode list. A missing chunk in the middle would otherwise pool a seed whose
    `n_episodes` looked plausible and whose hardest episode was simply not there, and tau is a
    maximum, so a quietly absent episode lowers the threshold for every method in the paper.
    """
    by_seed: dict[int, list[dict]] = {}
    for record in records:
        seed = int((record.get("config") or {}).get("graph_seed", record["seed"]))
        by_seed.setdefault(seed, []).append(record)
    merged = []
    for seed, group in sorted(by_seed.items()):
        whole = [r for r in group if (r.get("config") or {}).get("episode_start") is None]
        chunks = [r for r in group if (r.get("config") or {}).get("episode_start") is not None]
        if whole and chunks:
            raise SystemExit(
                f"seed {seed} has both a whole-seed record and {len(chunks)} chunk record(s). One "
                f"of the two is from an earlier run; delete it rather than pooling both, which "
                f"would count its episodes twice.")
        if whole:
            if len(whole) > 1:
                raise SystemExit(f"seed {seed} has {len(whole)} whole-seed records")
            merged.append(whole[0])
            continue
        chunks.sort(key=lambda r: int(r["config"]["episode_start"]))
        at = 0
        for r in chunks:
            start = int(r["config"]["episode_start"])
            if start != at:
                raise SystemExit(
                    f"seed {seed}'s chunks do not tile: expected one starting at {at}, found "
                    f"{start}. tau is a maximum over episodes, so a gap is a threshold calibrated "
                    f"on the episodes that happened to run.")
            at += int(r["metrics"]["n_episodes"])
        per_episode: dict[str, list] = {}
        for r in chunks:
            for key, values in r["extra"]["per_episode"].items():
                per_episode.setdefault(key, []).extend(values)
        distances = np.asarray(per_episode["distance"], dtype=float)
        log_rewards = np.asarray(per_episode["log_reward"], dtype=float)
        first = chunks[0]
        merged.append({
            **first,
            "seed": seed,
            "config": {**first["config"], "episode_start": 0, "episode_count": at,
                       "merged_from_chunks": [int(r["seed"]) for r in chunks]},
            "metrics": {**first["metrics"], "n_episodes": at,
                        "distance_mean": float(distances.mean()),
                        "distance_max": float(distances.max()),
                        "tau_seed": tau_from_distances(distances),
                        "R_star_seed": float(log_rewards.mean())},
            "extra": {**first.get("extra", {}), "per_episode": per_episode},
        })
    return merged


def pool_seeds(args, cfg) -> Path:
    label = task_label(cfg)
    folder = Path(args.results_root) / args.experiment / label / ORACLE_METHOD
    # Both shapes: a whole seed is `seed_<k>.json`, a chunk is `shard_<id>.json`. They are
    # reassembled by `config.graph_seed`, never by the record's own `seed` field, which on a chunk
    # is the chunk id.
    paths = sorted(folder.glob("seed_*.json")) + sorted(folder.glob("shard_*.json"))
    records = [json.loads(p.read_text()) for p in paths]
    records = [r for r in records if int(r["metrics"].get("n_episodes", 0)) > 0]
    if not records:
        raise SystemExit(
            f"no greedy-oracle records with episodes in {folder}; run the per-seed mode first "
            "(a --cost-probe record stores no episodes and cannot calibrate a threshold)")
    records = merge_chunks(records, args.episodes)
    short = sorted((int(r["seed"]), int(r["metrics"]["n_episodes"])) for r in records
                   if int(r["metrics"]["n_episodes"]) < args.episodes)
    if short and not args.allow_partial:
        raise SystemExit(
            f"these seeds have fewer than {args.episodes} episodes: {short}. A canary run (1 seed "
            f"x 10 episodes, instruction 015 1) writes a record in exactly this place, and tau is "
            f"a MAXIMUM over episodes -- pooling a canary would set the threshold from 10 episodes "
            f"while the record claimed the calibration size. Re-run them at --episodes "
            f"{args.episodes}, or pass --allow-partial and say so in DEVIATIONS.md.")
    missing = sorted(set(CALIBRATION_SEEDS) - {int(r["seed"]) for r in records})
    if missing and not args.allow_partial:
        raise SystemExit(
            f"seeds {missing} have no greedy-oracle record. tau is a maximum over episodes, so a "
            "partial pool is a threshold calibrated on easier episodes than it claims. Re-run the "
            "missing seeds, or pass --allow-partial and say so in DEVIATIONS.md.")
    cal = calibrate(records)
    print(f"[greedy-oracle] tau={cal.tau!r} R*={cal.r_star!r} over {cal.n_episodes} episodes "
          f"of seeds {list(cal.seeds)}")
    print(f"[greedy-oracle] per-seed tau: {list(cal.tau_per_seed)}")

    # Instruction 016 §6 (VERIFY 031 note 2). tau is a MAXIMUM over episodes, pooled over seeds, so
    # one graph whose greedy expert happens to reach much further sets the threshold for all ten --
    # and success rate is measured against that threshold. A single dominating graph would mean SR
    # reads "the planner came within reach of the best of ten graphs' experts" rather than "of a
    # typical one". The comparison is the MEDIAN per-seed tau, not the mean, because the mean is
    # moved by the very outlier being looked for; 2x is the factor the instruction names. Computed
    # and recorded here so a report quotes the record rather than recomputing it. It feeds
    # PAPER_TODO 13, where a looser greedy tau may saturate SR.
    per_seed = [float(t) for t in cal.tau_per_seed]
    median_tau = float(statistics.median(per_seed)) if per_seed else float("nan")
    dominating = [
        {"seed": int(seed), "tau_seed": t, "times_median": (t / median_tau if median_tau else None)}
        for seed, t in zip(cal.seeds, per_seed, strict=True)
        if median_tau and t > 2.0 * median_tau]
    if median_tau:
        print(f"[greedy-oracle] median per-seed tau {median_tau!r}; "
              f"pooled tau is {cal.tau / median_tau:.3f}x it")
    else:
        print("[greedy-oracle] no per-seed tau to compare")
    if dominating:
        print(f"[greedy-oracle] WARNING: {len(dominating)} graph(s) exceed twice the median "
              f"per-seed tau and so set the pooled threshold for all of them: "
              f"{[(d['seed'], round(d['times_median'], 2)) for d in dominating]}. "
              f"Report this (instruction 016 §6); it is what PAPER_TODO 13 is about.")
    else:
        print("[greedy-oracle] no graph exceeds twice the median per-seed tau")

    return save_result(
        args.results_root, args.experiment, label, CALIBRATION_METHOD, 0,
        {"tau": cal.tau, "R_star": cal.r_star, "n_episodes": cal.n_episodes,
         "tau_median_per_seed": median_tau,
         "tau_pooled_over_median": (cal.tau / median_tau) if median_tau else float("nan"),
         "n_graphs_over_twice_median_tau": float(len(dominating))},
        {"task": args.task, "seeds": list(cal.seeds), "episode_set": "validation",
         "expert": "greedy_one_step_lookahead", "decision": "D-29", "escalation": "ESC-009",
         "partial": bool(missing)},
        "cpu", 0.0, {"tau_per_seed": list(cal.tau_per_seed),
                     "tau_median_per_seed": median_tau,
                     "graphs_over_twice_median_tau": dominating,
                     "source_records": [p.name for p in paths]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="grn500")
    ap.add_argument("--experiment", default="grn500-oracle")
    ap.add_argument("--seed", type=int, default=0, help="graph seed; the run seeds are 0-9")
    ap.add_argument("--episodes", type=int, default=CALIBRATION_EPISODES)
    ap.add_argument("--pool", action="store_true", help="pool the per-seed records into tau/R*")
    ap.add_argument("--allow-partial", action="store_true",
                    help="pool fewer than 10 seeds (needs a DEVIATIONS.md entry)")
    ap.add_argument("--cost-probe", type=int, default=0, metavar="N",
                    help="measure seconds per plan over N plans instead of calibrating")
    ap.add_argument("--shoot-k", type=int, default=10,
                    help="k for the best-of-k shooting expert in --cost-probe")
    ap.add_argument("--episode-start", type=int, default=None,
                    help="run a CHUNK of this seed's episodes, starting here. The record is a "
                         "shard, not a seed, and `--pool` reassembles the chunks.")
    ap.add_argument("--episode-count", type=int, default=None,
                    help="how many episodes the chunk holds; defaults to --episodes")
    ap.add_argument("--workers", type=int, default=1,
                    help="plan this many episodes at once. One episode is about 500 rollouts of "
                         "the true simulator, so a seed's 200 episodes are ~140 CPU-h in series "
                         "and will not fit a queue slot; episodes are independent and seeded "
                         "per index, so this changes the wall time and not the plans.")
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    ap.add_argument("--workdir", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{args.task}.yaml",
                      overrides=args.overrides)
    path = pool_seeds(args, cfg) if args.pool else run_one_seed(args, cfg)
    # Anonymised, like `scripts/run.py`'s equivalent. This line gets pasted into BUILD reports,
    # and on Fir the oracle runs out of a worktree that is not `$PROJECT_DIR`, so the raw path
    # reads `/project/<allocation>/<user>/Latent-Flow-JEPA-wt-tau/...` -- the two things
    # `prompts/BUILD.md` forbids most plainly, in a line written to be copied.
    print(f"[greedy-oracle] wrote {anonymise_path(path)}")


if __name__ == "__main__":
    main()

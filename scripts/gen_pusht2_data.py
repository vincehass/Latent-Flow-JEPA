"""Generate PushT-2's end-point shards (M3.1, `tab:twoagent`'s second task group).

One episode is a start state, a goal for the block, one open-loop plan of `(HORIZON, n_pushers)`
5x5 grid indices, and the end state the true simulator reached. Only `(o_0, a_{0:T-1}, o_T, goal)`
is used for training; the trace is not stored.

Mirrors `scripts/gen_maze_data.py`: the same shard layout, the same split-by-index convention so a
shard labels its own episodes without seeing the rest, and the same per-shard cost record.

**Two things this records that the maze generator has no need to.**

`reference_plan` returns a CONTINUOUS plan, `(T, n_pushers, 2)`, while the pre-registered action
space is the 5x5 grid (`envs.pusht.N_ACTIONS`, 25 per pusher). The goal-directed half is therefore
quantised with `grid_index`, and the quantisation is **not** free: the statistics of both the
continuous plan and its quantisation are recorded per shard, so the cost is a number in the record
rather than an assumption. Pixel Push-T's equivalent measurement (build report 051 §6) found the
grid kept 83 % of the demonstrator's success rate there.

The counts and the mixture are **D-76's, not the appendix's** -- see `latentflow/data/pusht2.py`.
"""
from __future__ import annotations

import argparse
import os
import resource
import time
from pathlib import Path

import numpy as np

from latentflow.data.pusht2 import (
    GOAL_DIRECTED_FRACTION,
    N_TRAIN_EPISODES,
    N_VAL_EPISODES,
)
from latentflow.envs.pusht import (
    N_ACTIONS,
    N_PUSHERS,
    PushT2,
    PushTConfig,
    grid_index,
    reference_plan,
)
from latentflow.utils.results import anonymise_path, peak_rss_mb, save_result
from latentflow.utils.seed import make_rng


def quantise(plan: np.ndarray) -> np.ndarray:
    """A continuous `(T, n_pushers, 2)` plan as `(T, n_pushers)` grid indices.

    `grid_index` is the inverse of `grid_action` on the grid's own points and the nearest cell
    otherwise, so this is where the demonstrator loses whatever the 5x5 grid cannot express. The
    loss is measured per shard rather than assumed.
    """
    plan = np.asarray(plan, dtype=float)
    return np.stack([[grid_index(a) for a in row] for row in plan]).astype(np.int16)


def search_plan(env: PushT2, state, goal, rng: np.random.Generator, epsilon: float,
                best_of: int, search_epsilon: float) -> np.ndarray:
    """The best of `best_of` perturbed reference plans, scored **after quantisation**.

    **DEV-025, approved 2026-12-27.** `app:tasks` describes both task families' goal-directed half
    as coming "from the expert", and GRN-500's expert is a greedy oracle *search* over the simulator
    (DEV-001) while this one was a single scripted push with no search at all -- its own docstring
    calls it "a data-coverage device and a calibration probe, not an oracle". Report 080 measured
    what that asymmetry costs: the data succeeds on **0.090** of its episodes against the **0.700**
    the same constants admit under a best-of-192 search, and E9's seventy runs reproduce the data's
    modal episode, which is the block finishing where it started.

    **The score is the QUANTISED plan's end state, not the continuous plan's**, and that is the one
    design decision here that is not merely "add a search". The shard stores `quantise(cont)` and
    the end state `rollout_discrete` reaches from it; `median_quantisation_block_gap` is **0.0579**
    against a success radius of **0.050** (`PAPER_TODO` row 81), so a search that optimises the
    continuous plan hands its winner to a quantiser able to push it back out of the goal. Scoring
    what is stored is the only version that cannot be undone downstream.

    **Candidate 0 is this episode's own plan, unperturbed beyond `epsilon`, and ties go to the
    earliest candidate.** So at `best_of = 1` this function is `reference_plan` -- the same call,
    the same arguments, one draw from the same generator, therefore the same plan bit for bit and
    the same stream afterwards -- and at any K it can never return a plan that reaches the goal
    *less* well than the scripted expert's. Neither property is an accident and both are tested.
    """
    cont = reference_plan(env, state, goal, rng, epsilon=epsilon)
    if best_of <= 1:
        return cont
    best, best_d = cont, _quantised_distance(env, state, cont, goal)
    for _ in range(best_of - 1):
        cand = reference_plan(env, state, goal, rng, epsilon=search_epsilon)
        d = _quantised_distance(env, state, cand, goal)
        if d < best_d:
            best, best_d = cand, d
    return best


def _quantised_distance(env: PushT2, state, cont: np.ndarray, goal) -> float:
    """How far the block ends from `goal` when this plan is run **as the shard will store it**."""
    end, _ = env.rollout_discrete(state, quantise(cont))
    return float(np.linalg.norm(end.block_pose[:2] - np.asarray(goal, dtype=float)[:2]))


def generate(env: PushT2, n_episodes: int, first_index: int, data_seed: int,
             goal_directed_fraction: float, epsilon: float, best_of: int = 1,
             search_epsilon: float = 0.35, record_steps: bool = False) -> dict:
    cfg = env.cfg
    o0, plans, oT, goals, index, is_train = [], [], [], [], [], []
    o_steps: list = []
    n_success = n_success_cont = n_success_directed = 0
    rewards, displacement, quant_gap = [], [], []
    for i in range(n_episodes):
        idx = first_index + i
        rng = make_rng(data_seed, f"pusht2-{cfg.n_pushers}", idx)
        state, goal = env.sample_episode(rng)
        directed = rng.random() < goal_directed_fraction
        if directed:
            cont = search_plan(env, state, goal, rng, epsilon, best_of, search_epsilon)
            plan = quantise(cont)
            # What the grid cost on THIS episode: the same plan, continuous against quantised, in
            # the true simulator. Measured on the goal-directed half only, because a uniform plan
            # is drawn on the grid already and has no continuous counterpart to lose anything to.
            end_cont, _ = env.rollout(state, np.asarray(cont))
            n_success_cont += int(env.success(end_cont, goal))
        else:
            plan = rng.integers(0, N_ACTIONS, size=(cfg.horizon, cfg.n_pushers)).astype(np.int16)
        if record_steps:
            # DEV-028 / D-85. `rollout`'s own trace is `block_pose` alone, so the states have to
            # be kept and observed here.
            end, states = env.rollout_discrete_states(state, plan)
            # **A GENERATOR OF ITS OWN, and this is the whole design of the flag.** `observe`
            # draws noise, so taking T-1 extra observations from `rng` would move the episode
            # stream and every later episode with it -- the corpus would differ at `--record-steps`
            # on in ways that have nothing to do with the recording. Derived from the episode's own
            # index, so it is deterministic and reproduces, and disjoint from `rng`, so the
            # episodes are bit-identical with the flag on and off. A test asserts that rather than
            # trusting this comment.
            step_rng = make_rng(data_seed, f"pusht2-{cfg.n_pushers}-steps", idx)
            o_steps.append(np.stack([st.observe(step_rng, cfg.sigma) for st in states[:-1]]))
        else:
            end, _ = env.rollout_discrete(state, plan)
        if directed:
            quant_gap.append(float(np.linalg.norm(end.block_pose[:2] - end_cont.block_pose[:2])))
        o0.append(state.observe(rng, cfg.sigma))
        plans.append(plan)
        oT.append(end.observe(rng, cfg.sigma))
        goals.append(np.asarray(goal, dtype=np.float32).reshape(-1))
        index.append(idx)
        is_train.append(idx < N_TRAIN_EPISODES)
        hit = int(env.success(end, goal))
        n_success += hit
        if directed:
            n_success_directed += hit
        rewards.append(env.reward(end, goal))
        displacement.append(float(np.linalg.norm(
            end.block_pose[:2] - state.block_pose[:2])))
    n_directed = len(quant_gap)
    return {
        "o_0": np.stack(o0).astype(np.float32),
        "plans": np.stack(plans),
        "o_T": np.stack(oT).astype(np.float32),
        "goals": np.stack(goals).astype(np.float32),
        "episode_index": np.asarray(index, dtype=np.int64),
        "is_train": np.asarray(is_train, dtype=bool),
        # Absent, not empty, when the flag is off: `np.savez` would store a (0,)-shaped array and
        # the loader's "does this shard carry it" test would read as yes.
        **({} if not o_steps else {"o_steps": np.stack(o_steps).astype(np.float32)}),
        "_stats": {
            "success_rate_of_the_data": n_success / max(n_episodes, 1),
            "mean_reward_of_the_data": float(np.mean(rewards)),
            "median_block_displacement": float(np.median(displacement)),
            "fraction_block_moved": float(np.mean([d > 1e-6 for d in displacement])),
            # The grid's cost, on the goal-directed half alone.
            "n_goal_directed": float(n_directed),
            # The pair the grid's cost is read from: the SAME plans, quantised and not, on the
            # same episodes under the same simulator. **At `best_of > 1` the pair stops measuring
            # the grid's cost** -- the winner was chosen for its quantised end state, so its
            # continuous counterpart is no longer a demonstrator the grid was applied to, and the
            # columns invert (0.6552 quantised against 0.2759 continuous at K=192). `PAPER_TODO`
            # row 81's claim is therefore sourced to a K=1 shard, not to this pair.
            "success_rate_goal_directed_quantised":
                n_success_directed / max(n_directed, 1) if n_directed else 0.0,
            "success_rate_goal_directed_continuous":
                n_success_cont / max(n_directed, 1) if n_directed else 0.0,
            "median_quantisation_block_gap":
                float(np.median(quant_gap)) if quant_gap else 0.0,
            # DEV-025: what the expert was, beside what it produced. `best_of` 1 is the scripted
            # demonstrator this task shipped with, and a shard that does not say which it drew
            # cannot be compared with one that does.
            "expert_best_of": float(best_of),
            "expert_search_epsilon": float(search_epsilon),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pushers", type=int, default=N_PUSHERS)
    ap.add_argument("--n-episodes", type=int, default=N_TRAIN_EPISODES + N_VAL_EPISODES)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0, help="appended by the array sbatch")
    ap.add_argument("--data-seed", type=int, default=0,
                    help="the data stream's seed; not a run seed (app:common seeds 0-9 are runs)")
    ap.add_argument("--data-root", default=None,
                    help="default $SCRATCH_DIR/data/pusht2, else data/pusht2")
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--goal-directed-fraction", type=float, default=GOAL_DIRECTED_FRACTION)
    ap.add_argument("--best-of", type=int, default=1,
                    help="DEV-025: draw the goal-directed half as a best-of-K search over perturbed "
                         "reference plans, scored after quantisation. 1 is the scripted "
                         "demonstrator and is bit-identical to the shards generated before DEV-025")
    ap.add_argument("--search-epsilon", type=float, default=0.35,
                    help="perturbation of candidates 1..K-1; 0.35 is `diagnose_pusht.py --mode sr`'s, "
                         "the value the 2026-12-12 calibration record measured 0.700 at")
    ap.add_argument("--epsilon", type=float, default=0.0,
                    help="per-sub-action chance of replacing the reference plan's action with a "
                         "uniform one. D-26 uses 0.1 on Maze2D-N; here the reference plan is "
                         "already quantised onto a 25-cell grid, which is itself a perturbation, "
                         "so the default is 0 and the value is recorded either way")
    ap.add_argument("--record-steps", action="store_true",
                    help="also store o_steps: the observations at t = 1..T-1, which D-85's "
                         "multi-step term needs and no shipped shard carries (DEV-028). The "
                         "episodes are bit-identical with this on or off -- the extra "
                         "observations draw their noise from a separate generator.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else (
        Path(os.environ["SCRATCH_DIR"]) / "data/pusht2" if os.environ.get("SCRATCH_DIR")
        else Path("data/pusht2"))
    per_shard = args.n_episodes // args.n_shards
    if per_shard * args.n_shards != args.n_episodes:
        raise SystemExit(f"--n-episodes {args.n_episodes} is not a multiple of "
                         f"--n-shards {args.n_shards}")
    print(f"[pusht2-data] {per_shard} episodes in shard {args.shard} of {args.n_shards} -> {root}")
    if args.dry_run:
        return

    cfg = PushTConfig(n_pushers=args.n_pushers)
    env = PushT2(cfg)
    t0 = time.time()
    cpu0 = resource.getrusage(resource.RUSAGE_SELF).ru_utime
    data = generate(env, per_shard, args.shard * per_shard, args.data_seed,
                    args.goal_directed_fraction, args.epsilon,
                    best_of=args.best_of, search_epsilon=args.search_epsilon,
                    record_steps=args.record_steps)
    stats = data.pop("_stats")
    wall = time.time() - t0
    cpu = resource.getrusage(resource.RUSAGE_SELF).ru_utime - cpu0
    out = root / f"n_{args.n_pushers}" / f"shard_{args.shard}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    metrics = {
        "cpu_seconds_per_episode": cpu / max(per_shard, 1),
        "cpu_seconds_total": cpu,
        "wall_seconds_total": wall,
        "episodes": float(per_shard),
        "peak_rss_mb": peak_rss_mb(),
        "shard_bytes_on_disk": float(out.stat().st_size),
        **stats,
    }
    config = {"task": f"pusht2-{args.n_pushers}", "n_pushers": args.n_pushers,
              "horizon": int(cfg.horizon), "n_actions": int(N_ACTIONS),
              "observation_sigma": float(cfg.sigma),
              "goal_directed_fraction": args.goal_directed_fraction,
              "epsilon": args.epsilon, "data_seed": args.data_seed,
              "n_episodes": args.n_episodes, "n_shards": args.n_shards, "shard": args.shard,
              # D-76, and said to be D-76's rather than app:tasks's, so a reader of the record does
              # not take the counts for pre-registered ones.
              "n_train_episodes": N_TRAIN_EPISODES, "n_val_episodes": N_VAL_EPISODES,
              "counts_decided_by": "D-76 (BUILD), mirroring app:tasks's Maze2D-N counts"}
    save_result(args.results_root, "pusht2-data", f"PushT-2-{args.n_pushers}",
                "uniform+reference", args.shard, metrics, config, device="cpu", wall_time_s=wall,
                extra={"shard_path": anonymise_path(out)})
    print(f"[pusht2-data] {per_shard} episodes in {wall:.1f}s "
          f"({metrics['cpu_seconds_per_episode'] * 1e3:.1f} ms CPU each), "
          f"data SR={stats['success_rate_of_the_data']:.3f}, "
          f"block moved in {stats['fraction_block_moved']:.3f}, "
          f"median displacement {stats['median_block_displacement']:.4f} -> {out}")


if __name__ == "__main__":
    main()

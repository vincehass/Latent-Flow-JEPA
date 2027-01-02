"""The random-plan control for GRN-500: what a planner is worth against one uniform draw.

**This control already existed and had never been run.** `scripts/run.py::_oracle_plan_fn` with
`k=1` is exactly it -- one uniform plan, no world model, no search -- and its own docstring says it
answers "when a planner does badly, is that the world model or the search?". ESC-016 had spent four
levers on the world model without ever establishing that the planner beats the null.

It needs no model, so it is driven standalone here rather than through `run.py`: building a world
model to ignore it would cost GRN-500's expensive half for nothing, and the plan this draws does not
depend on one. The primitives are `run.py`'s own (`sample_uniform_plan`, `rollout_plan`, `profile`)
and the streams are `run.py`'s own (`make_rng(eval_seed, "oracle-plans", episode.index)` and
`make_rng(eval_seed, "oracle-exec", episode.index, j)`), so this is that function and not an
imitation of it.

**Pairing is the whole instrument and it is checked, not assumed.** Every GRN-500 seed builds its own
graph (`data_seed = args.seed`), so a control run at seed s must share that seed's graph, pool,
target and start states with the record it is compared against, or the difference is between two
problems rather than two planners. The written record carries a `graph_identity` block -- the graph
seed, its edge count, mean in-degree, and sha256 prefixes of the edge list, the edge weights, the
steady state, the start-state pool and `x_star` -- so a later reader can check the pairing without
rerunning anything.

**The episodes are matched but the floats are not byte-equal.** `distance_start` agrees with
`lf_shoot`'s to a maximum absolute difference of 7.11e-15, a JSON float round-trip, so the acceptance
criterion is a tolerance on that maximum and never a hash. A sha over serialised floats tests JSON
round-tripping, not episode identity.

Usage, one data seed per process (the SERGIO workdir is NOT safe to share -- parallel builds in one
workdir die in `sim.build_graph`, which `scripts/run.py` warns about in a comment):

    python scripts/random_plan_control.py --data-seed 0 --episodes 100 --best-of 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import yaml

from latentflow.envs.grn import profile, rollout_plan, sample_uniform_plan
from latentflow.envs.grn_cache import graph_spec, load_or_build
from latentflow.eval import evaluate_grn, grn_metrics, make_grn_episodes, make_grn_target
from latentflow.utils.seed import make_rng

ROOT = Path(__file__).resolve().parents[1]


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()[:16]


def graph_identity(graph, pool, x_star) -> dict:
    """Enough of the problem instance to check a pairing claim without rerunning the generator."""
    return {
        "graph_seed": int(graph.graph_seed),
        "n_genes": int(graph.n_genes),
        "n_edges": int(graph.n_edges),
        "mean_in_degree": float(graph.mean_in_degree),
        "edges_sha256": _sha(np.stack([np.asarray(graph.edge_reg), np.asarray(graph.edge_target)])),
        "edge_weights_sha256": _sha(graph.edge_k_abs),
        "steady_state_sha256": _sha(np.asarray(graph.steady_state, dtype=float)),
        "pool_sha256": _sha(np.asarray(pool, dtype=float)),
        "x_star_sha256": _sha(np.asarray(x_star, dtype=float)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-seed", type=int, required=True,
                    help="the GRN-500 seed whose graph, pool, target and start states to reuse")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--best-of", type=int, default=1, metavar="K",
                    help="K uniform draws scored on the TRUE simulator. K=1 is the control proper; "
                         "K>1 measures what search is worth when the model is taken out of it.")
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--constant-plan", default=None, metavar="G1,G2,...",
                    help="run the DEGENERATE policy instead of a random draw: this exact action "
                         "list at every episode, consulting neither the state nor the dynamics. "
                         "R10 requires declaring the strongest degenerate policy, and on this task "
                         "it matches the oracle (F-31), so it is a first-class control rather "
                         "than a curiosity. The list is TARGET-SPECIFIC -- two eval seeds have "
                         "disjoint best lists -- so one carried across constructions measures "
                         "nothing. Recomputed per construction or not quoted.")
    ap.add_argument("--work-root", default="/tmp/random-plan-control",
                    help="per-seed scratch; one process per seed, never a shared workdir")
    ap.add_argument("--out", default="results/grn500-random-plan-control/GRN-500/random_plan")
    args = ap.parse_args()

    task = yaml.safe_load((ROOT / "configs" / "tasks" / "grn500.yaml").read_text())["task"]
    n_genes, horizon = int(task["n_genes"]), int(task["horizon"])
    n_cells, micro = int(task["n_cells"]), int(task["micro_steps"])

    work = Path(args.work_root) / f"seed_{args.data_seed}"
    work.mkdir(parents=True, exist_ok=True)
    cache = work / "graph.pkl"
    if cache.exists():
        graph, pool = pickle.loads(cache.read_bytes())
    else:
        t0 = time.time()
        graph, pool, _ = load_or_build(None, graph_spec(
            args.data_seed, n_genes=n_genes, mean_in_degree=int(task["mean_in_degree"]),
            micro_steps=micro), workdir=str(work / "wd"))
        print(f"graph+pool built in {time.time() - t0:.1f}s", flush=True)
        cache.write_bytes(pickle.dumps((graph, pool)))

    target = make_grn_target(graph, pool, args.eval_seed, horizon=horizon, n_cells=n_cells,
                             micro_steps=micro, split=None)
    episodes = make_grn_episodes(pool, args.eval_seed, n_episodes=args.episodes, n_cells=n_cells)
    x_star = np.asarray(target.x_star)

    def random_plan_fn(episode):
        rng = make_rng(args.eval_seed, "oracle-plans", episode.index)
        best, best_d = None, np.inf
        for j in range(args.best_of):
            plan = sample_uniform_plan(rng, n_genes=n_genes, horizon=horizon)
            cells, _ = rollout_plan(graph, plan,
                                    make_rng(args.eval_seed, "oracle-exec", episode.index, j),
                                    x0=episode.start_cells, micro_steps=micro, n_cells=n_cells)
            d = float(np.linalg.norm(profile(cells) - x_star))
            if d < best_d:
                best, best_d = plan, d
        return best

    def constant_plan_fn_from(spec: str):
        genes = [int(g) for g in str(spec).split(",") if g != ""]
        if len(genes) != horizon:
            raise SystemExit(f"--constant-plan needs {horizon} actions for this task's horizon, "
                             f"got {len(genes)}; a short list would be padded with no-ops and the "
                             f"row would not be the policy it claims to be")
        bad = [g for g in genes if not 0 <= g <= n_genes]
        if bad:
            raise SystemExit(f"actions {bad} are outside 0..{n_genes} (0 is the no-op, g+1 knocks "
                             f"out gene g)")
        const = np.asarray(genes, dtype=np.int64).reshape(horizon, 1)

        def plan_fn(episode):                      # noqa: ARG001 -- ignoring it IS the policy
            return const
        return plan_fn

    plan_fn = (constant_plan_fn_from(args.constant_plan) if args.constant_plan is not None
               else random_plan_fn)

    t0 = time.time()
    outcome = evaluate_grn(episodes, plan_fn, graph, target, micro_steps=micro, n_cells=n_cells)
    metrics = grn_metrics(outcome)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rec = {
        "experiment": "grn500-random-plan-control", "task": "GRN-500", "method": "random_plan",
        "seed": args.data_seed, "index_kind": "eval", "device": "cpu",
        "config": {"eval_seed": args.eval_seed, "episodes": args.episodes,
                   "best_of": args.best_of,
                   "plan_source": "scripts/run.py::_oracle_plan_fn, k=best_of, no world model",
                   "graph_identity": graph_identity(graph, pool, x_star)},
        "metrics": {**metrics, "seconds": round(time.time() - t0, 1)},
        "extra": {"per_episode": {k: outcome[k].tolist() for k in
                                  ("distance", "distance_start", "log_reward", "log_reward_start")}},
    }
    path = out / (f"seed_{args.data_seed}.json" if args.best_of == 1
                  else f"seed_{args.data_seed}_k{args.best_of}.json")
    path.write_text(json.dumps(rec, indent=1))
    print(json.dumps({"seed": args.data_seed, "best_of": args.best_of,
                      "distance_ratio_to_start": metrics["distance_ratio_to_start"],
                      "seconds": rec["metrics"]["seconds"], "path": str(path)}), flush=True)


if __name__ == "__main__":
    main()

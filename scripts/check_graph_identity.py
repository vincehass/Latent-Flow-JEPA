"""Rebuild one GRN-500 graph from its seed and compare it with the committed identity.

ORCHESTRATOR instruction 102 §0. This is the gate that runs on a new machine BEFORE any data is
regenerated there: the whole corpus costs 413 CPU-h (`docs/BUDGET.md`), and a graph build is about a
minute, so a mismatch is worth finding for a minute rather than for 413 hours.

What it proves and what it does not. The nine fields reproduce exactly in two containers of the
project's own image, so the generator is deterministic from the seed -- `steady_state_sha256` and
`pool_sha256` included, which are the two that come out of a simulation rather than an RNG draw. That
says nothing about a DIFFERENT machine, which is the only thing this script exists to test: a
different BLAS, a different libm or a different SERGIO build can move a float and change a hash.

**Read a mismatch by WHICH fields differ, not how many: four of the nine are free, and only the
other five discriminate.**
Across the ten committed references `n_genes`, `n_edges` (1,920) and `mean_in_degree` (3.84) are
identical on every seed, and `graph_seed` is the input rather than a result, so a machine that built
a different graph while keeping the edge count still prints four OK lines. The five hashes each take
ten distinct values across the seeds -- seed 0's edges are `52cdb82f02f2f423` and seed 7's
`9844caeb3ed19c08` -- which is also why one seed tests nothing about another. Counted over the ten references
directly rather than taken from a probe: `graph_seed` and the five digests each take ten distinct
values, and since `graph_seed` is an input and not a result, **five fields discriminate and four are
free**. (Measured by VERIFY,
report 133 addendum.)

`--all-seeds` runs the ten IN SERIES, about nine minutes, which does not fit a 15-minute test
partition once the environment build is counted. On such a partition run ten single-seed
invocations in parallel instead, one per allocated CPU; the per-seed workdir default already keeps
them from sharing a SERGIO scratch directory, which is the thing that breaks when builds run at
once.

Acceptance is all nine fields equal, exactly. These are hashes, so no tolerance is available and a
near miss is a different environment. On a mismatch, stop: the arm needs a different plan, not a
repair. `config.graph_identity` is written by `scripts/random_plan_control.py::graph_identity`, and
the reference is read out of a committed record rather than hard-coded here, so this script cannot
disagree with the corpus it checks.

Needs numpy, scipy, pyyaml, **networkx** (SERGIO imports it) and the SERGIO clone -- NOT torch. It
builds no model. The versions that produced the committed fingerprints are numpy 2.5.3, scipy
1.18.1, pyyaml 6.0.3, networkx 3.7 on CPython 3.13.18; pin them when checking on a new machine,
because the steady state comes out of a simulation and a different numerical library is the likeliest
thing to move a hash. networkx was missing from an earlier version of this list and the install line
built from it failed partway (found by the coordinator session before it reached the cluster).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from latentflow.envs.grn_cache import graph_spec, load_or_build  # noqa: E402
from latentflow.eval.episodes import make_grn_target  # noqa: E402
from latentflow.utils.results import save_result  # noqa: E402
from random_plan_control import graph_identity  # noqa: E402


def reference(seed: int) -> dict:
    """The committed identity for this seed, from the random-plan control records."""
    path = REPO / "results" / "grn500-random-plan-control" / "GRN-500" / "random_plan" / f"seed_{seed}.json"
    if not path.exists():
        raise SystemExit(f"no committed identity for seed {seed}: {path} does not exist. "
                         "The ten random-plan-control records are seeds 0-9.")
    return json.loads(path.read_text())["config"]["graph_identity"]


def check(seed: int, task: dict, workdir_arg: str | None, results_root: str) -> bool:
    """Rebuild one seed's graph and compare. Returns True if all nine fields match."""
    import tempfile

    want = reference(seed)
    workdir = workdir_arg or str(Path(tempfile.gettempdir()) / f"lf-gid/seed{seed}")

    t0 = time.time()
    graph, pool, _ = load_or_build(
        None,
        graph_spec(seed, n_genes=int(task["n_genes"]),
                   mean_in_degree=int(task["mean_in_degree"]),
                   micro_steps=int(task["micro_steps"])),
        workdir=workdir,
    )
    build_seconds = time.time() - t0
    target = make_grn_target(graph, pool, 12345, horizon=int(task["horizon"]),
                             n_cells=int(task.get("n_cells", 1)),
                             micro_steps=int(task["micro_steps"]), split=None)
    got = graph_identity(graph, pool, np.asarray(target.x_star))

    differing = sorted(k for k in want if got.get(k) != want[k])
    print(f"--- seed {seed}")
    for k in want:
        print(f"{'OK  ' if k not in differing else 'DIFF'} {k}: {want[k]} -> {got.get(k)}")
    print(f"built in {build_seconds:.1f} s")

    metrics = {
        "fields_compared": len(want),
        "fields_matching": len(want) - len(differing),
        "identity_reproduces": not differing,
        "differing_fields": differing,
        "build_seconds": build_seconds,
    }
    path = save_result(results_root, "roihu-graph-identity", f"GRN-{task['n_genes']}",
                       "graph_identity", seed,
                       metrics, {"graph_identity": got, "reference": want, "task": task},
                       device="cpu", wall_time_s=build_seconds)
    print(f"record: {path}\n")
    return not differing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0, help="graph seed, 0-9")
    ap.add_argument("--all-seeds", action="store_true",
                    help="check all ten seeds instead of one. THE IDENTITY IS PER-SEED: every "
                         "GRN-500 seed builds its own graph, pool and x_star, so one seed passing "
                         "says nothing about the other nine. Ten builds are about nine minutes "
                         "against the 413 CPU-h the generation costs, so this is the default worth "
                         "paying for before a full run. (VERIFY report 133.)")
    ap.add_argument("--workdir", default=None,
                    help="SERGIO scratch directory. MUST be per-seed: three parallel builds sharing "
                         "one workdir all died in sim.build_graph (D-75's neighbour, build report "
                         "062). Defaults to a per-seed path under the system temp directory.")
    ap.add_argument("--results-root", default="results/_smoke",
                    help="where the record is written; the record is written whichever way the "
                         "comparison goes, because a mismatch is the more valuable result")
    args = ap.parse_args()

    task = yaml.safe_load((REPO / "configs" / "tasks" / "grn500.yaml").read_text())["task"]

    seeds = list(range(10)) if args.all_seeds else [args.seed]
    if args.all_seeds and args.workdir:
        raise SystemExit("--workdir with --all-seeds would share one SERGIO scratch directory "
                         "across ten builds; three parallel builds sharing one already died in "
                         "sim.build_graph. Leave it unset and each seed gets its own.")

    failed = [s for s in seeds if not check(s, task, args.workdir, args.results_root)]

    if failed:
        print(f"FAIL: seeds {failed} do not reproduce. Do NOT generate data here.")
        return 1
    print(f"PASS: all nine fields reproduce on {len(seeds)} seed(s): {seeds}. "
          "Generation on this machine is on the same graphs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The graph and the start-state pool, built once on a CPU and read by every GPU job that needs them.

`scripts/run.py` opens with ~75 seconds of work that has nothing to do with a GPU: one SERGIO
steady-state run to calibrate the network (`sample_graph`) and 1,024 cells integrated through a
burn-in segment (`start_state_pool`). Measured on Fir's H100 node on 2026-12-14, that is the
`fixed_overhead_s` of 75.01 in the GPU cost probe -- a GPU sits idle for all of it.

That did not matter while a run was one eight-hour job. It matters now that a run is a chain of
ten-minute jobs (instruction 016 3, ESC-011): 75 seconds is 12.5 % of every link, paid again at
every link, and the GPU hours it burns are the scarcest thing this project has -- a 10-minute GPU
request waits ~15 minutes on Fir, a 2-hour request 13.9 hours.

Both pieces are pure functions of the seed and the task's parameters, so they are cached to disk
and built by `scripts/prepare_graph.py` in a CPU job beforehand. What makes reading a cached graph
safe rather than merely fast:

* the key is a hash of every argument that reaches `sample_graph` or `start_state_pool`, plus the
  git sha and dirty flag of the tree that wrote it. A commit that changes how a graph is built
  therefore misses rather than silently serving the old network -- the same rule
  `latentflow/utils/wm_cache.py` follows, for the same reason;
* the file stores that specification verbatim and `load` refuses one that is not *equal* to the
  specification asked for, so a hash collision or a hand-edited file cannot substitute another
  graph;
* a miss costs time, never correctness: `load_or_build` builds the graph exactly as `run.py`
  always did. `tests/test_grn_cache.py` pins that the two paths agree bit for bit.

The cache lives outside the repository (`$SCRATCH_DIR/graph_cache` on Fir, `data/graph_cache`
locally, both git-ignored). A graph is not evidence of anything; the record is.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from dataclasses import fields
from pathlib import Path

import numpy as np

from latentflow.envs.grn import GRNGraph, sample_graph, start_state_pool
from latentflow.utils.results import git_state_at_import

# The declared fields of `GRNGraph`; everything else it carries is derived in `__post_init__`
# from these, so storing these and rebuilding is exact and the derived arrays never go stale.
ARRAY_FIELDS = ("is_mr", "basal", "decay", "noise_q", "edge_target", "edge_reg", "edge_k_abs",
                "edge_repressive", "edge_hill", "edge_half", "steady_state")


def cache_root(explicit: str | Path | None = None) -> Path:
    """Where prepared graphs live: the flag, then `$LF_GRAPH_CACHE`, then `$SCRATCH_DIR`, then `data/`."""
    if explicit:
        return Path(explicit)
    env = os.environ.get("LF_GRAPH_CACHE")
    if env:
        return Path(env)
    scratch = os.environ.get("SCRATCH_DIR")
    return Path(scratch) / "graph_cache" if scratch else Path("data/graph_cache")


# The defaults are read off the two builders' own signatures rather than written out again.
# `run.py` passes only the seed, the gene count, the mean in-degree and the micro-step count and
# takes every other argument's default; if that default changed and this module held a copy, the
# key would stop describing the graph it names -- which is the one way a cache like this can do
# damage. A test pins that these are the signatures' values.
_SAMPLE = inspect.signature(sample_graph).parameters
_POOL = inspect.signature(start_state_pool).parameters


def graph_spec(seed: int, *, n_genes: int, mean_in_degree: int, micro_steps: int,
               n_pool: int = _POOL["n_pool"].default,
               dt: float = _SAMPLE["dt"].default,
               n_mr: int = _SAMPLE["n_mr"].default,
               hill_range=_SAMPLE["hill_range"].default,
               sampling_state: int = _SAMPLE["sampling_state"].default,
               decay: float = _SAMPLE["decay"].default,
               noise_params: float = _SAMPLE["noise_params"].default,
               sergio_cells: int = _SAMPLE["n_cells"].default) -> dict:
    """Every argument that reaches `sample_graph` or `start_state_pool`, plus the commit.

    Not a summary. `sergio_cells` is `sample_graph`'s `n_cells`, which is the number of cells
    SERGIO simulates to calibrate the half-responses -- a different quantity from the task's
    `n_cells`, and one that changes the network it hands back.
    """
    sha, dirty = git_state_at_import()
    return {"seed": int(seed), "n_genes": int(n_genes), "mean_in_degree": int(mean_in_degree),
            "micro_steps": int(micro_steps), "n_pool": int(n_pool), "dt": float(dt),
            "n_mr": int(n_mr), "hill_range": [float(h) for h in hill_range],
            "sampling_state": int(sampling_state), "decay": float(decay),
            "noise_params": float(noise_params), "sergio_cells": int(sergio_cells),
            "git": [sha, bool(dirty)], "format": 1}


def canonical(spec: dict) -> str:
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)


def cache_key(spec: dict) -> str:
    return hashlib.blake2b(canonical(spec).encode(), digest_size=16).hexdigest()


def cache_path(root: str | Path | None, spec: dict) -> Path:
    key = cache_key(spec)
    return cache_root(root) / f"seed{spec['seed']}" / f"{key}.npz"


def save(root: str | Path | None, spec: dict, graph: GRNGraph, pool: np.ndarray) -> Path:
    """Write the graph, the pool and the specification, atomically.

    Atomically because ten prepare jobs may run as one array and a reader must never see a
    half-written file: the temporary lands in the destination directory, on the same filesystem,
    and `os.replace` is the rename.
    """
    path = cache_path(root, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.asarray(getattr(graph, name)) for name in ARRAY_FIELDS}
    tmp = path.with_name(f".{path.name}.partial.{os.getpid()}")
    with tmp.open("wb") as fh:
        np.savez(fh, pool=np.asarray(pool), n_genes=np.asarray(graph.n_genes),
                 graph_seed=np.asarray(graph.graph_seed),
                 spec=np.asarray(canonical(spec)), **arrays)
    os.replace(tmp, path)
    return path


def load(root: str | Path | None, spec: dict) -> tuple[GRNGraph, np.ndarray] | None:
    """The cached graph and pool, or None if there is none. Refuses a file that does not match."""
    path = cache_path(root, spec)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        stored = json.loads(str(data["spec"]))
        if stored != spec:
            raise RuntimeError(
                f"the prepared graph at {path} does not match the specification asked for. "
                f"Stored {canonical(stored)}; asked for {canonical(spec)}. The file is keyed by "
                f"a hash of the specification, so this is a collision or a hand-edited file, not "
                f"a stale entry -- do not delete it, report it.")
        known = {f.name for f in fields(GRNGraph)}
        graph = GRNGraph(n_genes=int(data["n_genes"]), graph_seed=int(data["graph_seed"]),
                         **{name: data[name] for name in ARRAY_FIELDS if name in known})
        return graph, np.asarray(data["pool"])


def load_or_build(root: str | Path | None, spec: dict, *, workdir: str | Path | None,
                  use_cache: bool = True) -> tuple[GRNGraph, np.ndarray, bool]:
    """`(graph, pool, hit)`. On a miss the two are built exactly as `run.py` has always built them.

    The build is not written back here. A GPU link that misses has already paid the 75 seconds,
    and writing from several concurrent links would multiply SERGIO workdir races for no gain;
    `scripts/prepare_graph.py` is the one writer, and it runs on a CPU.
    """
    if use_cache:
        hit = load(root, spec)
        if hit is not None:
            return hit[0], hit[1], True
    graph = sample_graph(spec["seed"], n_genes=spec["n_genes"],
                         mean_in_degree=spec["mean_in_degree"], n_mr=spec["n_mr"],
                         hill_range=tuple(spec["hill_range"]),
                         n_cells=spec["sergio_cells"], sampling_state=spec["sampling_state"],
                         dt=spec["dt"], decay=spec["decay"],
                         noise_params=spec["noise_params"], workdir=workdir)
    pool = start_state_pool(graph, spec["seed"], n_pool=spec["n_pool"],
                            burn_in=spec["micro_steps"], dt=spec["dt"])
    return graph, pool, False

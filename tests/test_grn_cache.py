"""The prepared graph has to be the graph the run would have built, or it is damage, not a saving.

`latentflow/envs/grn_cache.py` exists to keep 75 seconds of SERGIO calibration and burn-in
integration out of every ten-minute GPU link (instruction 016 3). The saving is worth nothing if a
cached entry can differ from what `sample_graph` and `start_state_pool` produce, so the first test
here is a bit-for-bit comparison of the two paths, and the rest are about the ways a cache goes
wrong quietly: a key that does not cover an argument, a stale entry after a commit, a file that
cannot be told apart from another seed's.

A 60-gene network with 20 micro-steps, because what is tested is the plumbing; `sample_graph`'s 20
master regulators need more genes than a 12-gene toy.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from latentflow.envs import grn_cache
from latentflow.envs.grn import sample_graph, start_state_pool
from latentflow.envs.sergio_loader import sergio_dir

ROOT = Path(__file__).resolve().parents[1]
requires_sergio = pytest.mark.skipif(not (sergio_dir() / "SERGIO" / "sergio.py").is_file(),
                                     reason="SERGIO clone absent (docs/DATA.md)")
SMALL = {"n_genes": 60, "mean_in_degree": 4, "micro_steps": 20}
POOL = 8


def spec(seed: int = 0, **over):
    return grn_cache.graph_spec(seed, n_pool=POOL, **{**SMALL, **over})


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The graph and pool as `run.py` builds them, with no cache in sight."""
    s = spec()
    graph, pool, hit = grn_cache.load_or_build(
        tmp_path_factory.mktemp("nocache"), s, use_cache=False,
        workdir=tmp_path_factory.mktemp("wd"))
    assert hit is False
    return s, graph, pool


@requires_sergio
def test_a_prepared_graph_is_the_same_graph(built, tmp_path):
    """The claim the whole module rests on: round-tripping changes nothing.

    Every array, not a checksum of some of them -- a cache that got `edge_half` right and
    `steady_state` wrong would produce plausible numbers for a different network, and nothing
    downstream would notice.
    """
    s, graph, pool = built
    grn_cache.save(tmp_path, s, graph, pool)
    again, again_pool = grn_cache.load(tmp_path, s)
    assert again.n_genes == graph.n_genes
    assert again.graph_seed == graph.graph_seed
    assert again.n_edges == graph.n_edges
    for name in grn_cache.ARRAY_FIELDS:
        assert np.array_equal(np.asarray(getattr(again, name)), np.asarray(getattr(graph, name))), name
    assert np.array_equal(again_pool, pool)


@requires_sergio
def test_the_derived_arrays_are_rebuilt_not_stored(built, tmp_path):
    """`GRNGraph.__post_init__` groups edges by target and precomputes the Hill powers.

    Storing those would be storing a cache of a cache; rebuilding them from the declared fields is
    what makes a stored graph impossible to desynchronise from itself. So the test is that they
    come back identical anyway.
    """
    s, graph, pool = built
    grn_cache.save(tmp_path, s, graph, pool)
    again, _ = grn_cache.load(tmp_path, s)
    with np.load(grn_cache.cache_path(tmp_path, s), allow_pickle=False) as data:
        assert "_half_pow" not in data and "_starts" not in data
    assert np.array_equal(again._half_pow, graph._half_pow)
    assert np.array_equal(again._starts, graph._starts)
    assert again._uniform_deg == graph._uniform_deg


@requires_sergio
def test_the_pool_is_the_pool_the_run_would_have_integrated(built, tmp_path):
    """The second half of the 75 seconds: 1,024 cells through a burn-in segment.

    It is a separate draw from a separate function, so it gets its own check against a fresh
    integration rather than riding on the graph's.
    """
    s, graph, _ = built
    fresh = start_state_pool(graph, s["seed"], n_pool=POOL, burn_in=s["micro_steps"], dt=s["dt"])
    _, cached_pool, _ = grn_cache.load_or_build(tmp_path, s, use_cache=False, workdir=tmp_path)
    assert np.array_equal(fresh, cached_pool)


@requires_sergio
def test_a_hit_is_reported_as_a_hit_and_a_miss_builds(built, tmp_path):
    s, graph, pool = built
    _g1, _p1, hit1 = grn_cache.load_or_build(tmp_path, s, use_cache=True, workdir=tmp_path)
    assert hit1 is False, "an empty cache reported a hit"
    grn_cache.save(tmp_path, s, graph, pool)
    g2, p2, hit2 = grn_cache.load_or_build(tmp_path, s, use_cache=True, workdir=tmp_path)
    assert hit2 is True
    assert np.array_equal(p2, pool) and g2.n_edges == graph.n_edges
    _, _, hit3 = grn_cache.load_or_build(tmp_path, s, use_cache=False, workdir=tmp_path)
    assert hit3 is False, "--no-graph-cache read the cache anyway"


def test_no_prepared_graph_is_not_an_error(tmp_path):
    assert grn_cache.load(tmp_path, spec()) is None


# ------------------------------------------------------------------ what the key has to cover
@pytest.mark.parametrize("field", ["seed", "n_genes", "mean_in_degree", "micro_steps", "n_pool",
                                   "dt", "n_mr", "sampling_state", "decay", "noise_params",
                                   "sergio_cells"])
def test_every_argument_that_changes_the_graph_changes_the_key(field):
    """A key that misses an argument serves one graph under another graph's name.

    `sergio_cells` is in the list because it is `sample_graph`'s `n_cells` -- the number of cells
    SERGIO simulates to calibrate the half-responses, not the task's 32 -- and it changes the
    network that comes back.
    """
    base = spec()
    other = dict(base)
    other[field] = base[field] + (1 if field != "dt" else 0.005)
    assert grn_cache.cache_key(other) != grn_cache.cache_key(base)


def test_the_hill_range_is_in_the_key():
    base = spec()
    other = dict(base, hill_range=[2.0, 5.0])
    assert grn_cache.cache_key(other) != grn_cache.cache_key(base)


def test_a_commit_invalidates_a_prepared_graph():
    """The sha is in the key on purpose: a commit that changes `grn.py` changes the network.

    `latentflow/utils/wm_cache.py` carries the git state for the same reason. The cost is that
    `scripts/prepare_graph.py` is re-run after such a commit, which is a CPU job of 75 seconds a
    seed; the alternative cost is a paper's worth of numbers from a network nobody can rebuild.
    """
    base = spec()
    assert "git" in base and len(base["git"]) == 2
    assert grn_cache.cache_key(dict(base, git=["0" * 40, False])) != grn_cache.cache_key(base)


def test_the_spec_defaults_are_the_builders_own_defaults():
    """If this module held copies of the defaults they could drift from the functions it calls.

    That drift is the one failure a cache cannot survive: the key would describe arguments the
    build did not use. So the defaults are read off the signatures, and this test says so.
    """
    import inspect
    s = spec()
    sample = inspect.signature(sample_graph).parameters
    pool = inspect.signature(start_state_pool).parameters
    assert s["n_mr"] == sample["n_mr"].default
    assert s["sampling_state"] == sample["sampling_state"].default
    assert s["decay"] == sample["decay"].default
    assert s["noise_params"] == sample["noise_params"].default
    assert s["sergio_cells"] == sample["n_cells"].default
    assert s["dt"] == sample["dt"].default == pool["dt"].default
    assert grn_cache.graph_spec(0, **SMALL)["n_pool"] == pool["n_pool"].default


@requires_sergio
def test_a_file_whose_spec_disagrees_is_refused_not_loaded(built, tmp_path):
    """A hash collision or a hand-edited file must fail loudly, as in the world-model cache.

    The file is written under one seed's key and then asked for under another's, which is what a
    collision would look like from the inside.
    """
    s, graph, pool = built
    grn_cache.save(tmp_path, s, graph, pool)
    other = dict(s, seed=7)
    path = grn_cache.cache_path(tmp_path, other)
    path.parent.mkdir(parents=True, exist_ok=True)
    grn_cache.cache_path(tmp_path, s).rename(path)
    with pytest.raises(RuntimeError, match="does not match the specification"):
        grn_cache.load(tmp_path, other)


@requires_sergio
def test_a_half_written_file_cannot_be_read_as_a_prepared_graph(built, tmp_path):
    """`save` writes a partial file beside the destination and renames it.

    Ten prepare jobs may run as one array, and a GPU link that reads a half-written npz would
    either crash or -- worse -- read a truncated pool.
    """
    s, graph, pool = built
    grn_cache.save(tmp_path, s, graph, pool)
    partials = list(grn_cache.cache_path(tmp_path, s).parent.glob(".*partial*"))
    assert partials == [], "a partial file was left behind"
    assert grn_cache.cache_path(tmp_path, s).is_file()


def test_the_cache_root_falls_back_in_the_documented_order(tmp_path, monkeypatch):
    monkeypatch.delenv("LF_GRAPH_CACHE", raising=False)
    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    assert grn_cache.cache_root() == Path("data/graph_cache")
    monkeypatch.setenv("SCRATCH_DIR", str(tmp_path))
    assert grn_cache.cache_root() == tmp_path / "graph_cache"
    monkeypatch.setenv("LF_GRAPH_CACHE", str(tmp_path / "elsewhere"))
    assert grn_cache.cache_root() == tmp_path / "elsewhere"
    assert grn_cache.cache_root(tmp_path / "flag") == tmp_path / "flag"


# ---------------------------------------------------------------- scripts/prepare_graph.py
@requires_sergio
def test_the_prepare_script_writes_an_entry_the_run_can_read(tmp_path):
    """The CPU job and the GPU link have to agree on the key, which they only do if they build
    the specification the same way -- from the task file, not from flags typed twice."""
    out = subprocess.run(
        [sys.executable, "scripts/prepare_graph.py", "--task", "grn500", "--seed", "0",
         "--graph-cache", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, check=False,
        env={**__import__("os").environ, "LF_GRAPH_CACHE": str(tmp_path)})
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
    files = list(tmp_path.rglob("*.npz"))
    assert len(files) == 1, out.stdout
    with np.load(files[0], allow_pickle=False) as data:
        stored = json.loads(str(data["spec"]))
    assert stored["n_genes"] == 500 and stored["micro_steps"] == 1000
    assert files[0] == grn_cache.cache_path(tmp_path, stored)
    # a second call does not rebuild
    again = subprocess.run(
        [sys.executable, "scripts/prepare_graph.py", "--task", "grn500", "--seed", "0",
         "--graph-cache", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert again.returncode == 0, again.stderr[-2000:]
    assert "already there" in again.stdout

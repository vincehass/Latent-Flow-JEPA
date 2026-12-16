#!/usr/bin/env python
"""Byte parity between the commit-sha graph key and the proposed content key (instruction 021 §9.1).

ORCHESTRATOR instruction 021 §9 asks BUILD to propose a graph cache key computed from the graph's
own determinants rather than from the repository commit, so that an ordinary commit stops
invalidating every prepared graph and the loop stops needing a live Fir connection for every one.
§9.1 criterion 1 is the condition for believing it:

> **Byte parity.** Re-derive an existing prepared graph on Fir under the new key and compare the
> `.npz` **array by array**, not by file size. The stored spec dict must be identical apart from
> the key field. One seed suffices, provided it is one already prepared at a known sha.

That is what this does, and it answers the question in the only place it can be answered -- on the
machine that prepared the graph, since the Fir/LUMI SERGIO gap (VERIFY 032 note 2) means the
arrays are not bit-identical across clusters. **This is not a licence to prepare on LUMI: D-51
stands unchanged**, and the new key removes commit churn and nothing else.

    python scripts/graph_key_parity.py --task grn500 --seed 0

It takes an entry that is ALREADY on disk under the sha key, rebuilds the graph and pool from that
entry's own stored specification with the cache switched off, writes the rebuild under the content
key, and then compares the two files array by array. Nothing is deleted and the sha-keyed entry is
never touched, so running this on a cluster mid-campaign is safe.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from latentflow.envs.grn_cache import (
    ARRAY_FIELDS,
    cache_root,
    canonical,
    graph_spec,
    load_or_build,
    save,
    source_digest,
)
from latentflow.utils.config import load_config
from latentflow.utils.results import anonymise_path, save_result, task_label

ROOT = Path(__file__).resolve().parents[1]

# The fields that differ between the two modes BY DESIGN. Everything else in the two stored specs
# must be equal, which is §9.1 criterion 1's second sentence.
PROVENANCE_FIELDS = ("git", "content", "hashed", "sergio", "format")


def find_prepared(root: Path, seed: int) -> list[Path]:
    """Every prepared entry for one seed, newest first."""
    folder = cache_root(root) / f"seed{seed}"
    return sorted(folder.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)


def compare_arrays(a: Path, b: Path) -> tuple[dict, list[str]]:
    """Array by array, not by file size. Returns `(per_array, mismatches)`."""
    per, bad = {}, []
    with np.load(a, allow_pickle=False) as da, np.load(b, allow_pickle=False) as db:
        names = sorted(set(da.files) | set(db.files))
        for name in names:
            if name == "spec":                     # compared separately, field by field
                continue
            if name not in da.files or name not in db.files:
                bad.append(f"{name}: present in only one file")
                continue
            x, y = np.asarray(da[name]), np.asarray(db[name])
            if x.shape != y.shape or x.dtype != y.dtype:
                bad.append(f"{name}: {x.shape}/{x.dtype} against {y.shape}/{y.dtype}")
                per[name] = {"equal": False, "shape_a": list(x.shape), "shape_b": list(y.shape)}
                continue
            equal = bool(np.array_equal(x, y))
            entry = {"equal": equal, "shape": list(x.shape), "dtype": str(x.dtype)}
            if not equal and np.issubdtype(x.dtype, np.floating):
                entry["max_abs_diff"] = float(np.max(np.abs(x - y)))
                entry["n_differing"] = int(np.count_nonzero(x != y))
            if not equal:
                bad.append(f"{name}: arrays differ")
            per[name] = entry
    return per, bad


def compare_specs(a: dict, b: dict) -> list[str]:
    """Identical apart from the provenance fields, which differ by design."""
    bad = []
    keys = (set(a) | set(b)) - set(PROVENANCE_FIELDS)
    for k in sorted(keys):
        if a.get(k) != b.get(k):
            bad.append(f"spec.{k}: {a.get(k)!r} against {b.get(k)!r}")
    if a.get("format") == b.get("format"):
        bad.append(f"spec.format is {a.get('format')} in both: §9.1 criterion 4 wants it bumped, "
                   f"so that a stale sha-keyed entry misses rather than being read as a hit")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="grn500")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--graph-cache", default=None)
    ap.add_argument("--entry", default=None,
                    help="the prepared .npz to compare against; default the newest for this seed")
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--experiment", default="_smoke/graph-key-parity")
    ap.add_argument("overrides", nargs="*", default=[])
    args = ap.parse_args()

    # The config supplies the task label the record is filed under and validates the overrides; the
    # arguments compared below come off the stored entry, not off it (see the rebuild comment).
    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{args.task}.yaml",
                      overrides=args.overrides)

    if args.entry:
        entry = Path(args.entry)
    else:
        found = find_prepared(args.graph_cache, args.seed)
        if not found:
            raise SystemExit(
                f"no prepared graph for seed {args.seed} under "
                f"{anonymise_path(str(cache_root(args.graph_cache)))}. This check compares against "
                f"an entry that already exists at a known sha; prepare one first.")
        entry = found[0]
    with np.load(entry, allow_pickle=False) as data:
        stored_spec = json.loads(str(data["spec"]))
    print(f"[parity] comparing against {anonymise_path(str(entry))}")
    print(f"[parity] its spec: {canonical(stored_spec)}")
    if "git" not in stored_spec:
        raise SystemExit(
            f"{anonymise_path(str(entry))} was not written under the commit-sha key "
            f"(format {stored_spec.get('format')}), so there is no parity to show. "
            f"Point --entry at a sha-keyed entry.")

    # Rebuild from the STORED specification's own arguments, not from the config: the entry is the
    # thing parity is claimed against, and reading the arguments off the config would compare a
    # rebuild of something else if the two ever drifted.
    content_spec = graph_spec(
        int(stored_spec["seed"]), key_mode="content",
        n_genes=int(stored_spec["n_genes"]), mean_in_degree=int(stored_spec["mean_in_degree"]),
        micro_steps=int(stored_spec["micro_steps"]), n_pool=int(stored_spec["n_pool"]),
        dt=float(stored_spec["dt"]), n_mr=int(stored_spec["n_mr"]),
        hill_range=tuple(stored_spec["hill_range"]),
        sampling_state=int(stored_spec["sampling_state"]), decay=float(stored_spec["decay"]),
        noise_params=float(stored_spec["noise_params"]),
        sergio_cells=int(stored_spec["sergio_cells"]))
    print(f"[parity] content spec: {canonical(content_spec)}")

    t0 = time.time()
    workdir = Path(os.environ.get("SCRATCH_DIR", ROOT)) / f"scratch/graph_parity_{args.seed}"
    graph, pool, hit = load_or_build(args.graph_cache, content_spec, use_cache=False,
                                     workdir=workdir)
    assert hit is False
    written = save(args.graph_cache, content_spec, graph, pool)
    print(f"[parity] rebuilt and wrote {anonymise_path(str(written))} "
          f"in {time.time() - t0:.1f}s")

    per, bad_arrays = compare_arrays(entry, written)
    bad_spec = compare_specs(stored_spec, content_spec)
    for name in sorted(per):
        e = per[name]
        print(f"  {name:16s} {'OK ' if e['equal'] else 'DIFF'} "
              f"shape {e.get('shape', e.get('shape_a'))} {e.get('dtype', '')}"
              + (f"  max|diff| {e['max_abs_diff']:.3g}" if "max_abs_diff" in e else ""))
    for line in bad_spec:
        print(f"  SPEC {line}")

    ok = not bad_arrays and not bad_spec
    print(f"[parity] {len(per)} arrays compared, {len(bad_arrays)} differing; "
          f"spec mismatches {len(bad_spec)} -> {'PARITY' if ok else 'NO PARITY'}")
    save_result(args.results_root, args.experiment, task_label(cfg), "graph_key_parity",
                args.seed,
                metrics={"arrays_compared": float(len(per)),
                         "arrays_differing": float(len(bad_arrays)),
                         "spec_mismatches": float(len(bad_spec)),
                         "parity": 1.0 if ok else 0.0},
                config={"task": args.task, "graph_seed": int(stored_spec["seed"]),
                        "sha_entry": anonymise_path(str(entry)),
                        "content_entry": anonymise_path(str(written)),
                        "stored_spec": stored_spec, "content_spec": content_spec,
                        "source_digest": source_digest(),
                        "array_fields": list(ARRAY_FIELDS)},
                device="cpu", wall_time_s=time.time() - t0,
                extra={"per_array": per, "array_mismatches": bad_arrays,
                       "spec_mismatches": bad_spec})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Does one graph seed give the SAME network and start-state pool on LUMI as it does on Fir?

Instruction 017 section 2, last bullet: "SERGIO on LUMI CPU: check that the pinned SERGIO commit
gives identical outputs to Fir on one seed before any LUMI-generated data is used."

Why it is not obvious that it does. The pinned commit (docs/DATA.md) fixes SERGIO's source, and
`sample_graph` reseeds `np.random` so SERGIO draws the same numbers -- but SERGIO's calibration and
the start-state integration are floating-point work done by numpy and scipy, and the two clusters
run different builds of both. Fir has python 3.11.5 with the module stack's numpy; the LUMI
container has python 3.12.3, numpy 2.3.5 and scipy 1.18.1. A different BLAS, a different reduction
order or a fused multiply-add is enough to move the last bits of a sum, and the Euler-Maruyama
integration in `start_state_pool` runs 1,000 micro-steps, each one a chance for a last-bit
difference to grow.

What that would mean. The GRN-500 shards on Fir's scratch were generated there, and `tau` is being
calibrated there now. Every method is evaluated on those episodes. If a LUMI-generated shard came
from a measurably different graph, the comparison between methods would no longer be the paired
comparison the protocol specifies -- and nothing in a result record would say so. Hence: the check
runs before any LUMI-generated data is used, not after a number looks wrong.

How it checks. It builds the graph and the pool for one seed with the cache turned off, then
digests every array `GRNGraph` declares, plus the pool, as sha256 over the raw bytes together with
dtype and shape. Bytes, not `allclose`: the question asked here is whether the two clusters agree
exactly, and a tolerance would answer a different and easier question. When they do not agree, the
record also carries max absolute and relative differences per array, so the next decision -- a
documented tolerance, or generating everything on one cluster -- rests on the size of the gap.

    # on each cluster, with that cluster's results root
    python scripts/check_sergio_parity.py --seed 0
    # then, on either, with the other's record
    python scripts/check_sergio_parity.py --seed 0 --reference <the other record>.json

Exit code 0 if the digests agree (or if there is nothing to compare against yet), 1 if they do
not. Written under `results/_smoke/`: this is a platform check, not an experiment, and must never
be aggregated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from latentflow.envs.grn_cache import ARRAY_FIELDS, graph_spec
from latentflow.envs.grn_cache import load_or_build as build_graph
from latentflow.envs.sergio_loader import sergio_dir
from latentflow.utils.config import load_config
from latentflow.utils.results import anonymise_path, save_result

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "sergio-parity"


def digest(a: np.ndarray) -> dict:
    """sha256 over the raw bytes, with the dtype and shape that make those bytes mean something.

    `ascontiguousarray` so that a view and its base hash alike; the dtype string is part of the
    digest's identity rather than of the hash, so that a float32/float64 difference is reported as
    what it is instead of as a mismatch of unexplained bytes.
    """
    arr = np.ascontiguousarray(a)
    return {"sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "dtype": str(arr.dtype), "shape": list(arr.shape)}


def summary(a: np.ndarray) -> dict:
    """A few numbers per array, so that two records can be compared and not merely matched.

    The digests answer "do these agree?" and nothing else: two sha256s that differ say nothing
    about how far apart the arrays are, and the arrays themselves are 125 MB and are not going in
    a record. These summaries are what makes a mismatch diagnosable from the two records alone --
    and the distinction they buy is the one that decides what to do. If `edge_target` or
    `edge_reg` differ, the two clusters sampled *different graphs* and no tolerance can help; if
    only `pool` differs, and in the 15th digit, the integration drifted and a documented tolerance
    is a real option. `head` is the first few entries in order, which catches a permutation that
    leaves every statistic alone.
    """
    arr = np.ascontiguousarray(a).astype(np.float64, copy=False).ravel()
    if arr.size == 0:
        return {"n": 0}
    # `sha256_zero_normalised` is the digest again after adding 0.0, which maps -0.0 to +0.0 and
    # leaves every other value alone. It exists because the first real cross-cluster comparison
    # (seed 0, 2026-12-14) found three arrays whose bytes differed while min, max, mean, sum and
    # the first eight values agreed to the last bit -- which is only possible if the differing
    # entries compare equal, and the one way a float64 can differ in its bytes and compare equal is
    # the sign of zero. Without this field the record could say "they differ" and not whether the
    # difference is arithmetic or representational, and those two findings mean opposite things:
    # one says the integration drifted, the other says the two platforms agree on every value and
    # spell one of them two ways.
    return {"n": int(arr.size), "min": float(arr.min()), "max": float(arr.max()),
            "mean": float(arr.mean()), "sum": float(arr.sum()),
            "head": [float(x) for x in arr[:8]],
            "n_neg_zero": int(np.sum(np.signbit(arr) & (arr == 0.0))),
            "n_zero": int(np.sum(arr == 0.0)),
            "n_nan": int(np.sum(np.isnan(arr))),
            "sha256_zero_normalised": hashlib.sha256(
                np.ascontiguousarray(arr + 0.0).tobytes()).hexdigest()}


def gaps(here: dict, there: dict) -> dict:
    """Per-array distance between two summaries, as absolute and relative differences."""
    out = {}
    for key in ("min", "max", "mean", "sum"):
        if key in here and key in there:
            a, b = here[key], there[key]
            scale = max(abs(a), abs(b))
            out[key] = {"abs": abs(a - b), "rel": (abs(a - b) / scale) if scale > 0 else 0.0}
    if "head" in here and "head" in there and len(here["head"]) == len(there["head"]):
        out["head_max_abs"] = max((abs(x - y) for x, y in zip(here["head"], there["head"])),
                                 default=0.0)
    for key in ("n_neg_zero", "n_zero", "n_nan"):
        if key in here and key in there:
            out[key] = [here[key], there[key]]
    # The question the three-array mismatch of 2026-12-14 could not answer from the record alone.
    if "sha256_zero_normalised" in here and "sha256_zero_normalised" in there:
        out["equal_once_signed_zero_is_normalised"] = (
            here["sha256_zero_normalised"] == there["sha256_zero_normalised"])
    return out


def _ulp_order(a: np.ndarray) -> np.ndarray:
    """IEEE-754 float64 bits remapped so that adjacent representable values are adjacent integers.

    Reinterpreting a float64 as an int64 is already monotone across the non-negatives, but the
    negatives run backwards (the sign bit makes -0.0 the most negative int64). The standard
    remapping folds them: `i -> INT64_MIN - i` for i < 0, computed in uint64 to avoid the overflow
    at the extreme. The distance between two values in this ordering is the count of representable
    doubles between them -- the ULP gap, which is the only scale-free way to say how far apart two
    results of the same computation are when the values themselves span 15 orders of magnitude.
    """
    i = np.ascontiguousarray(a, dtype=np.float64).view(np.int64)
    return np.where(i < 0, np.int64(np.uint64(1) << np.uint64(63)) - i, i)


def elementwise(here: np.ndarray, there: np.ndarray) -> dict:
    """How far apart two arrays of the same computation actually are, element by element.

    This is the half `gaps()` cannot do. `gaps()` compares the two records' SUMMARIES, and the
    first real cross-cluster check found three arrays whose min, max, mean, sum and first eight
    values agreed to the last bit while 169,750 of 512,000 elements differed -- so the record said
    `max: {abs: 0.0}` about arrays that disagree, which reads as agreement (VERIFY report 032
    note 2). Summaries of a 512,000-element array are not sensitive to last-digit differences in a
    third of it; the elements are. That needs the other side's arrays and not its record, which is
    what `--reference-arrays` is for.

    `max_rel` divides by the larger magnitude of the pair, so it is bounded by 1 and a disagreement
    about a value near zero cannot inflate it. `max_ulp` is reported next to it because relative
    error is the wrong unit for a value that legitimately underflows: 4.9e-13 relative sounds like
    drift and 3,584 ULP says how many representable doubles apart the two sit.
    """
    if here.shape != there.shape:
        return {"comparable": False, "reason": "shape",
                "shape": [list(here.shape), list(there.shape)]}
    if here.dtype != there.dtype:
        return {"comparable": False, "reason": "dtype",
                "dtype": [str(here.dtype), str(there.dtype)]}
    a = np.ascontiguousarray(here).ravel()
    b = np.ascontiguousarray(there).ravel()
    out = {"comparable": True, "n": int(a.size)}
    if not np.issubdtype(a.dtype, np.floating):
        # Integer arrays -- the network's topology. A single differing element here is a different
        # graph and the magnitudes below would be beside the point.
        diff = a != b
        out.update({"n_differing": int(diff.sum()), "exact": bool(not diff.any()),
                    "max_abs": float(np.abs(a[diff].astype(np.int64)
                                            - b[diff].astype(np.int64)).max()) if diff.any()
                                else 0.0})
        return out
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    both_nan = np.isnan(af) & np.isnan(bf)
    diff = (af != bf) & ~both_nan
    out["n_differing"] = int(diff.sum())
    out["n_nan_both"] = int(both_nan.sum())
    out["fraction_differing"] = float(diff.sum()) / float(a.size) if a.size else 0.0
    out["exact"] = bool(out["n_differing"] == 0)
    if out["n_differing"] == 0:
        out.update({"max_abs": 0.0, "max_rel": 0.0, "max_ulp": 0})
        return out
    x, y = af[diff], bf[diff]
    absd = np.abs(x - y)
    scale = np.maximum(np.abs(x), np.abs(y))
    rel = np.where(scale > 0, absd / scale, 0.0)
    finite = np.isfinite(x) & np.isfinite(y)
    ulp = (np.abs(_ulp_order(x[finite]) - _ulp_order(y[finite])) if finite.any()
           else np.array([0], dtype=np.int64))
    out.update({"max_abs": float(absd.max()), "max_rel": float(rel.max()),
                "max_ulp": int(ulp.max()), "mean_abs_over_differing": float(absd.mean()),
                "n_non_finite": int((~finite).sum())})
    return out


# A graph small enough to build in seconds, for the tests and for checking that the script itself
# works on a new cluster before committing an hour to the real one. SMOKE_SPEC is NOT the check:
# instruction 017 asks about the data the experiments use, which is GRN-500, and a 60-gene graph
# integrated for 20 micro-steps has far fewer chances to accumulate a floating-point difference
# than a 500-gene one integrated for 1,000. A smoke record says so in `is_smoke` and goes under a
# label of its own, so it cannot be mistaken for the answer.
SMOKE_SPEC = {"n_genes": 60, "mean_in_degree": 4, "micro_steps": 20, "n_pool": 32}


def collect(seed: int, task_name: str, workdir: Path, smoke: bool = False) -> tuple[dict, dict]:
    """Build the seed's graph and pool from scratch and digest them.

    The cache is deliberately OFF. A hit would be the fastest way to make this check pass without
    having run SERGIO at all, and the whole point is to run it.
    """
    # The task layer alone: this check never touches a method, a planner or a world model, and
    # loading base.yaml would only add keys nothing here reads.
    task = load_config(ROOT / "configs" / "tasks" / f"{task_name}.yaml")["task"]
    if smoke:
        spec = graph_spec(seed, **SMOKE_SPEC)
    else:
        spec = graph_spec(seed, n_genes=int(task["n_genes"]),
                          mean_in_degree=int(task["mean_in_degree"]),
                          micro_steps=int(task["micro_steps"]))
    graph, pool, _hit = build_graph(None, spec, use_cache=False, workdir=workdir)
    arrays = {name: np.asarray(getattr(graph, name)) for name in ARRAY_FIELDS}
    arrays["pool"] = np.asarray(pool)
    return ({name: {**digest(a), **summary(a)} for name, a in arrays.items()}, arrays)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help="the graph seed to check")
    ap.add_argument("--task", default="grn500")
    ap.add_argument("--results-root", default=str(ROOT / "results" / "_smoke"))
    ap.add_argument("--workdir", default=None, help="SERGIO scratch (default: under --results-root)")
    ap.add_argument("--reference", default=None,
                    help="a record written by this script on the OTHER cluster. Given, the two "
                         "are compared array by array and a mismatch exits 1.")
    ap.add_argument("--smoke", action="store_true",
                    help="a 60-gene graph integrated for 20 micro-steps, for checking that this "
                         "script runs on a new cluster. NOT the parity check itself: the record "
                         "is labelled `<label>-smoke` and carries is_smoke.")
    ap.add_argument("--dump-arrays", default=None, metavar="DIR",
                    help="also write every array to DIR as <name>.npy. The record stores digests "
                         "and summary statistics, which is enough to say THAT two platforms "
                         "disagree and not WHERE: seed 0 came back differing in edge_half, pool "
                         "and steady_state with every summary statistic bit-identical and no "
                         "signed zero, and no element-wise magnitude can be recovered from two "
                         "digests. Dumping both sides is the only way to put a number on it "
                         "instead of guessing one. The directory is scratch, never committed.")
    ap.add_argument("--reference-arrays", default=None, metavar="DIR",
                    help="the OTHER cluster's --dump-arrays directory. Given together with "
                         "--reference, every array is compared element by element and the counts "
                         "and maximum gaps go INTO the record, which is the only form in which "
                         "they can be quoted (VERIFY report 032 note 2: the magnitudes in BUILD "
                         "report 028 were measured by hand from two dumps and are not traceable "
                         "to any committed record). Without it the record still says which arrays "
                         "differ, but says nothing about by how much.")
    ap.add_argument("--label", default=None,
                    help="how this platform is named in the record's path (default: the node's "
                         "hostname family, e.g. `lumi` or `fir`)")
    args = ap.parse_args()

    label = args.label or ("lumi" if platform.node().startswith("nid") or "uan" in platform.node()
                           else platform.node().split(".")[0].split("-")[0] or "unknown")
    if args.smoke:
        label = f"{label}-smoke"
    workdir = Path(args.workdir or Path(args.results_root) / "sergio_parity_scratch" / f"seed{args.seed}")
    workdir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    digests, arrays = collect(args.seed, args.task, workdir, smoke=args.smoke)
    elapsed = time.time() - started

    if args.dump_arrays:
        dump = Path(args.dump_arrays)
        dump.mkdir(parents=True, exist_ok=True)
        for name, a in arrays.items():
            np.save(dump / f"{name}.npy", a)
        print(f"[parity] dumped {len(arrays)} arrays to {anonymise_path(str(dump))}")

    # The versions are the point of the check: a mismatch is only interpretable next to them.
    import scipy
    import torch
    env = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "torch": torch.__version__,
           "platform": platform.platform(), "sergio_dir": anonymise_path(str(sergio_dir()))}

    verdict, comparison = "no_reference", None
    if args.reference:
        ref = json.loads(Path(args.reference).read_text())
        ref_digests = ref["extra"]["digests"]
        if ref["seed"] != args.seed:
            print(f"[parity] the reference is seed {ref['seed']}, not {args.seed}", file=sys.stderr)
            return 2
        differing = [k for k in digests
                     if k not in ref_digests or digests[k]["sha256"] != ref_digests[k]["sha256"]]
        verdict = "identical" if not differing else "differs"
        comparison = {"reference": anonymise_path(args.reference),
                      "reference_env": ref["extra"]["env"],
                      "differing_arrays": sorted(differing)}
        if differing:
            # How far apart, array by array, from the two records alone. This is what separates
            # "the two clusters sampled different graphs" -- integer edge arrays differing, which
            # no tolerance can excuse -- from "the integration drifted in the last digits", which
            # is a tolerance question. The answer goes in the record; it is not decided here.
            comparison["gaps"] = {k: gaps(digests[k], ref_digests.get(k, {}))
                                  for k in sorted(differing)}
            comparison["structural"] = sorted(
                k for k in differing if k in ("edge_target", "edge_reg", "is_mr"))
            # Signed zero only? Then every value agrees and the two platforms differ in how one of
            # them is written, which is a different finding from drift and calls for a different
            # answer. Recorded as a field rather than folded into the verdict, because the verdict
            # answers instruction 017's question ("identical outputs?") and the answer to that is
            # still no.
            comparison["only_signed_zero"] = bool(differing) and all(
                comparison["gaps"][k].get("equal_once_signed_zero_is_normalised") is True
                for k in differing)
        # Element-wise, against the other side's actual arrays. Run for EVERY array and not only
        # the differing ones: "these nine are bit-identical" is the other half of the finding, and
        # a record that only describes the mismatches cannot support it.
        if args.reference_arrays:
            refdir = Path(args.reference_arrays)
            missing = sorted(n for n in arrays if not (refdir / f"{n}.npy").is_file())
            if missing:
                print(f"[parity] --reference-arrays {anonymise_path(str(refdir))} has no "
                      f"{', '.join(missing)}: dump the reference side with --dump-arrays at the "
                      f"same commit, or drop the flag.", file=sys.stderr)
                return 2
            comparison["elementwise"] = {
                name: elementwise(arrays[name], np.load(refdir / f"{name}.npy"))
                for name in sorted(arrays)}
            comparison["reference_arrays"] = anonymise_path(str(refdir))
            comparison["n_bit_identical_arrays"] = sum(
                1 for v in comparison["elementwise"].values() if v.get("exact"))
            # A cross-check the record can be read against: the arrays the digests called
            # differing must be exactly the arrays the elements call differing. If these two ever
            # disagree, one of the two comparisons is reading something other than what was
            # digested, and neither number should be quoted.
            by_element = sorted(n for n, v in comparison["elementwise"].items()
                                if not v.get("exact"))
            comparison["digest_and_elementwise_agree"] = (by_element
                                                          == sorted(differing))

    metrics = {"n_arrays": float(len(digests)),
               "n_genes": float(arrays["basal"].size),
               "n_pool_cells": float(arrays["pool"].shape[0]),
               "identical_to_reference": (1.0 if verdict == "identical"
                                          else 0.0 if verdict == "differs" else float("nan"))}
    path = save_result(args.results_root, EXPERIMENT, args.task, label, args.seed,
                       metrics, {"task": args.task, "seed": args.seed}, "cpu", elapsed,
                       extra={"digests": digests, "env": env, "verdict": verdict,
                              "comparison": comparison, "is_platform_check": True,
                              "is_smoke": bool(args.smoke),
                              "spec": SMOKE_SPEC if args.smoke else None})
    print(f"[parity] {label}: {len(digests)} arrays digested in {elapsed:.1f} s -> "
          f"{anonymise_path(path)}")
    for name in sorted(digests):
        print(f"[parity]   {name:14s} {digests[name]['sha256'][:16]} {digests[name]['dtype']:>8} "
              f"{tuple(digests[name]['shape'])}")
    if verdict == "identical":
        print("[parity] IDENTICAL to the reference: every array's bytes agree."
              + (" (SMOKE -- this is not the GRN-500 check)" if args.smoke else ""))
        return 0
    if verdict == "differs":
        print(f"[parity] DIFFERS from the reference in: {', '.join(comparison['differing_arrays'])}",
              file=sys.stderr)
        for name in comparison["differing_arrays"]:
            g = comparison["gaps"][name]
            # Labelled `summary` on purpose. These are differences between the two records'
            # min/max/mean/sum, and for the real mismatch every one of them was 0.0 while a third
            # of the elements differed -- so an unlabelled `max|d|=0.000e+00` next to the word
            # DIFFERS read as a contradiction, and was quoted as agreement (VERIFY 032 note 2).
            print(f"[parity]   {name:14s} summary max|d|="
                  f"{g.get('max', {}).get('abs', 0.0):.3e} "
                  f"summary mean|d|={g.get('mean', {}).get('abs', 0.0):.3e} "
                  f"-0.0 count {g.get('n_neg_zero')} "
                  f"equal once signed zero is normalised: "
                  f"{g.get('equal_once_signed_zero_is_normalised')}", file=sys.stderr)
        if "elementwise" in comparison:
            print("[parity] element by element, against the reference's dumped arrays:",
                  file=sys.stderr)
            for name in sorted(comparison["elementwise"]):
                e = comparison["elementwise"][name]
                if not e.get("comparable"):
                    print(f"[parity]   {name:14s} NOT COMPARABLE ({e.get('reason')})",
                          file=sys.stderr)
                elif e.get("exact"):
                    print(f"[parity]   {name:14s} bit-identical ({e['n']} elements)",
                          file=sys.stderr)
                else:
                    print(f"[parity]   {name:14s} {e['n_differing']}/{e['n']} differ  "
                          f"max|d|={e['max_abs']:.3e}  max rel={e.get('max_rel', 0.0):.3e}  "
                          f"max ulp={e.get('max_ulp', 0)}", file=sys.stderr)
            print(f"[parity] {comparison['n_bit_identical_arrays']}/"
                  f"{len(comparison['elementwise'])} arrays bit-identical; digests and elements "
                  f"agree on which differ: {comparison['digest_and_elementwise_agree']}",
                  file=sys.stderr)
        else:
            print("[parity] no --reference-arrays given, so the record says WHICH arrays differ "
                  "and not by how much. Dump both sides and pass it before quoting a magnitude.",
                  file=sys.stderr)
        if comparison.get("only_signed_zero"):
            print("[parity] EVERY differing array is equal once -0.0 is normalised to 0.0: the two "
                  "clusters agree on every value and spell zero two ways. That is a different "
                  "finding from drift; it still is not 'identical outputs'.", file=sys.stderr)
        print("[parity] LUMI-generated data must not be used until this is resolved "
              "(instruction 017 section 2). Raise it, do not pick a tolerance here.", file=sys.stderr)
        return 1
    print("[parity] no reference given: run this on the other cluster and pass its record.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

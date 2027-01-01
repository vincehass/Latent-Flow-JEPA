"""Is a GRN-500 shard on this machine the corpus that was prepared elsewhere?

**Why this exists, and why `check_graph_identity.py` cannot do it on LUMI.** That gate answers the
question by REBUILDING the graph and comparing nine fields. On LUMI the three SIMULATED fields
(`steady_state_sha256`, `pool_sha256`, `x_star_sha256`) differ by construction -- SERGIO there
reproduces structure bit for bit and simulated output only to ~5 ULP, 4.441e-15 absolute in
`steady_state` and 4.877e-13 relative in the pool (ESC-012, D-50, D-51, `slurm/lumi_gpu.sbatch:78`).
So the gate FAILS on a perfectly good corpus there, and run as a blocking check it stops every
campaign. Measured on the real cluster 1 Jan 2027: six structural fields OK, exactly those three
DIFF.

This asks a different question that LUMI can answer: **not "can this machine rebuild the graph" but
"do the bytes already on this machine match the ones the preparing machine wrote".** It reads the
shard and never integrates anything, so the cluster's own arithmetic never enters.

**Why shard 0 of seed 0 and no other.** `gen_grn_data.py:431` is
`idx = args.shard * args.n_plans + i`, so shard 0 owns plan indices `0 .. n_plans-1` **whatever
`--n-plans` is**. A reference built with `--n-plans 8` therefore holds the same first eight plans as
the production shard built with `--n-plans 1750`, and the comparison is paired on plan index. For
any shard above 0 the slice depends on `--n-plans` and a small reference would be comparing
different plans; the script refuses those rather than appearing to check them. Shard 0 also sits
below the `--split-file` threshold of 20 (`slurm/roihu_gen_array.sbatch:87`), so no split is
involved.

`o_0` and `o_T` are SERGIO's simulated output, which is precisely what differs across clusters, so a
match on them is the evidence wanted: it says the bytes were produced where the reference was, not
re-simulated here.

The reference is regenerated with `--emit-reference` after building a shard with
`--mode data --graph-seed 0 --shard 0 --n-plans 8 --n-shards 24 --record-steps`, on a machine that
passes `check_graph_identity.py`. It is not a magic constant.
"""
from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np

ROWS = 8

# Produced 1 Jan 2027 in a container that passes `check_graph_identity.py --seed 0` on all nine
# fields, the three simulated ones included -- so it is numerically the preparing machine, which is
# what makes it a reference at all.
REFERENCE = {
    "plans": "322777d0618ff735",
    "o_0": "e875dcc97adf6f5b",
    "o_T": "0cf77de8dfec4cf2",
}


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def digests(path: str) -> tuple[dict[str, str], list[int]]:
    with np.load(path) as d:
        missing = [k for k in (*REFERENCE, "plan_index") if k not in d.files]
        if missing:
            raise SystemExit(f"FAIL: the shard is missing {missing}; it is not a GRN-500 data shard")
        n = len(d["plan_index"])
        if n < ROWS:
            raise SystemExit(f"FAIL: the shard holds {n} plans, fewer than the {ROWS} compared")
        return ({k: digest(d[k][:ROWS]) for k in REFERENCE},
                [int(v) for v in d["plan_index"][:ROWS]])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard", required=True,
                    help="path to seed_0/shard_0.npz. NOT echoed: a path is not put in output that "
                         "may be pasted back (it carries the account and the user).")
    ap.add_argument("--emit-reference", action="store_true",
                    help="print the REFERENCE block for this shard instead of checking it")
    args = ap.parse_args()

    got, index = digests(args.shard)

    if args.emit_reference:
        for k in REFERENCE:
            print(f'    "{k}": "{got[k]}",')
        return 0

    # A positive control in the same output: the plan indices must be 0..7, or the file is not
    # shard 0 and every digest below would disagree for a reason that has nothing to do with
    # provenance. Without this line a wrong file reads exactly like a corrupt corpus.
    if index != list(range(ROWS)):
        print(f"FAIL: plan_index is {index}, not {list(range(ROWS))} -- this is not seed 0 shard 0, "
              "so the digests below would differ whatever machine wrote it")
        return 1

    print(f"OK   plan_index: {index[0]}..{index[-1]} (this is shard 0)")
    bad = []
    for k in REFERENCE:
        if got[k] == REFERENCE[k]:
            print(f"OK   {k}: {got[k]}")
        else:
            print(f"DIFF {k}: {REFERENCE[k]} -> {got[k]}")
            bad.append(k)

    if bad:
        print(f"\nFAIL: {len(bad)} of {len(REFERENCE)} differ ({', '.join(bad)}). These bytes were "
              "not written by the machine that produced the reference. If `plans` matches and only "
              "`o_0`/`o_T` differ, the plans are right and the SIMULATION was run somewhere else -- "
              "which on LUMI means the corpus was built here rather than copied (D-51).")
        return 1

    print("\nSHARD-PROVENANCE-OK: the simulated bytes match the preparing machine, so this corpus "
          "was copied and not rebuilt here (D-51). Checked on shard 0 of seed 0 only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

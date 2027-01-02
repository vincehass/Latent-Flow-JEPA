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
from pathlib import Path

import numpy as np

ROWS = 8

# Produced 1 Jan 2027 in a container that passes `check_graph_identity.py --seed 0` on all nine
# fields, the three simulated ones included -- so it is numerically the preparing machine, which is
# what makes it a reference at all.
FIELDS = ("plans", "o_0", "o_T")

# Shard 0 of each of the ten graph seeds. All thirty digests are distinct across seeds, which is
# itself the check that generation honours its seed: if two seeds agreed, the reference would be
# describing one graph ten times.
REFERENCE = {
    0: {"plans": "322777d0618ff735", "o_0": "e875dcc97adf6f5b", "o_T": "0cf77de8dfec4cf2"},
    1: {"plans": "ffb76c9c16067dd6", "o_0": "26a95f89f0281bd5", "o_T": "d3e780e4995590a3"},
    2: {"plans": "843762dcc830883a", "o_0": "2af602d5613c9a75", "o_T": "57aefbbddd9392f6"},
    3: {"plans": "dde575d98aa76e21", "o_0": "d1e0a7b6ee92b0e9", "o_T": "4423e945fcb0eff6"},
    4: {"plans": "7d4b38a2929ec5e9", "o_0": "abd54cc60275edc6", "o_T": "91007eccda8cde30"},
    5: {"plans": "38edd815d940470c", "o_0": "b0296798ac47eb40", "o_T": "057fda172f34e44d"},
    6: {"plans": "44d3f89c941c9e43", "o_0": "7a784e0826ae9777", "o_T": "728623cd133960b1"},
    7: {"plans": "db5c65db006dc641", "o_0": "59ffa3f626d803a0", "o_T": "42192220de94ea1d"},
    8: {"plans": "105fb300d8d4b299", "o_0": "683624897fbb0f25", "o_T": "36562e5a68bc8a74"},
    9: {"plans": "fe41fe0cdbc4fc8f", "o_0": "df454b0ce04f64e7", "o_T": "bc21a629ac7bfb62"},
}


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def digests(path: str) -> tuple[dict[str, str], list[int]]:
    with np.load(path) as d:
        missing = [k for k in (*FIELDS, "plan_index") if k not in d.files]
        if missing:
            raise SystemExit(f"FAIL: the shard is missing {missing}; it is not a GRN-500 data shard")
        n = len(d["plan_index"])
        if n < ROWS:
            raise SystemExit(f"FAIL: the shard holds {n} plans, fewer than the {ROWS} compared")
        return ({k: digest(d[k][:ROWS]) for k in FIELDS},
                [int(v) for v in d["plan_index"][:ROWS]])


def check_one(path: str, seed: int) -> tuple[bool, list[str]]:
    """Verdict lines for one seed's shard 0, and whether it matched."""
    got, index = digests(path)
    lines, ok = [], True

    # A positive control in the same output: the plan indices must be 0..7, or the file is not
    # shard 0 and every digest below would disagree for a reason that has nothing to do with
    # provenance. Without this line a wrong file reads exactly like a corrupt corpus -- which is
    # the mistake this whole script exists to stop repeating.
    if index != list(range(ROWS)):
        return False, [f"FAIL seed {seed}: plan_index is {index}, not {list(range(ROWS))} -- this "
                       f"is not shard 0, so the digests would differ whatever machine wrote it"]

    ref = REFERENCE[seed]
    for k in FIELDS:
        if got[k] == ref[k]:
            lines.append(f"  OK   seed {seed} {k}: {got[k]}")
        else:
            lines.append(f"  DIFF seed {seed} {k}: {ref[k]} -> {got[k]}")
            ok = False
    return ok, lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard",
                    help="one seed_<k>/shard_0.npz. NOT echoed: a path is not put in output that "
                         "may be pasted back, because it carries the account and the user.")
    ap.add_argument("--data-root",
                    help="the corpus root; checks shard 0 of EVERY seed present under it. This is "
                         "the form to use, because one seed says nothing about the other nine and "
                         "training reads them all.")
    ap.add_argument("--seed", type=int, help="with --shard: which seed's reference to compare to")
    ap.add_argument("--emit-reference", action="store_true",
                    help="print the REFERENCE entry for this shard instead of checking it")
    args = ap.parse_args()

    if args.emit_reference:
        got, _ = digests(args.shard)
        print(", ".join(f'"{k}": "{got[k]}"' for k in FIELDS))
        return 0

    if args.shard:
        if args.seed is None:
            raise SystemExit("--shard needs --seed: the reference is per seed, and comparing a "
                             "shard against another seed's digests fails for the wrong reason")
        targets = [(int(args.seed), args.shard)]
    elif args.data_root:
        root = Path(args.data_root)
        targets = []
        for seed in sorted(REFERENCE):
            f = root / f"seed_{seed}" / "shard_0.npz"
            if f.exists():
                targets.append((seed, str(f)))
        if not targets:
            raise SystemExit("no seed_<k>/shard_0.npz found under that root; nothing was checked, "
                             "which is not the same as nothing being wrong")
    else:
        raise SystemExit("give --data-root (preferred) or --shard with --seed")

    bad, all_lines = [], []
    for seed, path in targets:
        ok, lines = check_one(path, seed)
        all_lines.extend(lines)
        if not ok:
            bad.append(seed)
    print("\n".join(all_lines))

    checked = [s for s, _ in targets]
    absent = [s for s in sorted(REFERENCE) if s not in checked]

    if bad:
        print(f"\nFAIL: seeds {bad} do not match the preparing machine. If `plans` matches and only "
              f"`o_0`/`o_T` differ, the plans are right and the SIMULATION ran somewhere else -- "
              f"which on LUMI means that seed was built here rather than copied (D-51).")
        return 1

    print(f"\nSHARD-PROVENANCE-OK: seeds {checked} match the preparing machine, so those were "
          f"copied and not rebuilt here (D-51).")
    print("Scope: shard 0 of each seed above. Other shards of the same seed are not checked.")
    if absent:
        # EXIT 2, NOT 0. Everything present matched, but a caller that reads only the status would
        # otherwise treat an incomplete corpus as a verified one -- and training reads every seed it
        # finds, so the seeds nobody checked are exactly the ones that could be wrong. Three states,
        # because "all ten matched" and "the two that were there matched" are not the same answer.
        print(f"INCOMPLETE: seeds {absent} have no shard_0.npz under that root. A seed nobody "
              f"checked is not a seed that passed. Exiting 2, not 0.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

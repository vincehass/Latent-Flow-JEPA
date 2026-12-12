#!/usr/bin/env python
"""Write the committed GRN-500 compositional split and report its single-gene marginals (M1.1).

    python scripts/make_grn_split.py

Writes `data/splits/grn500_compositional.npz` and `data/splits/grn500_compositional.json`. Both
are committed: the split is shared by all 10 seeds, so it has to be a file in the repository and
not something a run re-draws. Re-running is a no-op up to file timestamps -- the split is
deterministic given `--seed`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from latentflow.envs.grn_split import (
    N_GENES,
    N_HELD_OUT_PAIRS,
    SPLIT_PATH,
    make_compositional_split,
    n_pairs,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-genes", type=int, default=N_GENES)
    ap.add_argument("--n-held-out", type=int, default=N_HELD_OUT_PAIRS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=SPLIT_PATH)
    args = ap.parse_args()

    split = make_compositional_split(args.n_genes, args.n_held_out, args.seed)
    path = split.save(args.out)
    summary = {
        "n_genes": split.n_genes,
        "n_pairs_total": n_pairs(split.n_genes),
        "n_held_out_pairs": split.n_held_out,
        "seed": args.seed,
        **split.marginals(),
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {path}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

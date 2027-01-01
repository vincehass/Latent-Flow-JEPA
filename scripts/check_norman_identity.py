#!/usr/bin/env python
"""Gate a Norman rebuild: re-run the preprocessing and refuse any field that moved.

    python scripts/check_norman_identity.py --raw data/raw/norman2019

Exit 0 prints `NORMAN-IDENTITY-OK`, anything else prints every field that disagrees and exits 1.
Chain it ahead of a submission. A corpus is gated on what it *contains*, never on whether a file
exists: the graph corpus learned that the expensive way, and on 1 January a launcher skipped
generation on a file count and submitted five trainings against bytes nothing had checked on that
machine.

**What it compares against.** The committed preprocessing record,
`results/_smoke/norman-preprocess/Perturb-seq/preprocess/seed_0.json`, which was written on a
different machine under a different scanpy. Every *measured* field must come back identical:
the raw and post-filter cell counts, the control count, the condition and gene censuses, the
perturbed-gene count, the action-space size, and the four source digests. The five fields that are
properties of the run rather than of the data -- `created`, `host`, `git_sha`, `wall_time_s` and
the scanpy version -- are excluded by name, and the exclusion list is spelled out here rather than
inferred, so a new provenance field is compared by default and a rebuild cannot pass by adding one.

**Why it re-runs rather than hashing the .npz.** `np.savez_compressed` is not byte-reproducible
across zlib builds (D-75), so a digest of the processed file would fail on every machine for a
reason that has nothing to do with the data. The counts are what the splits and the metrics are
defined on, and they are what must agree.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "results/_smoke/norman-preprocess/Perturb-seq/preprocess/seed_0.json"

# Properties of the run, not of the data. Everything else in the provenance is compared.
RUN_FIELDS = frozenset({"created", "host", "git_sha", "git_dirty", "wall_time_s", "scanpy",
                        "raw_dir", "slurm_job_id", "device", "peak_rss_mb"})


def committed_provenance(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"no committed record at {path}; there is nothing to gate against")
    record = json.loads(path.read_text())
    prov = record.get("extra", {}).get("provenance")
    if not isinstance(prov, dict):
        raise SystemExit(f"{path} carries no extra.provenance block")
    return prov


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/norman2019")
    ap.add_argument("--reference", default=str(COMMITTED))
    ap.add_argument("--keep", default=None,
                    help="where to leave the rebuilt .npz. Default: a temporary file, deleted.")
    args = ap.parse_args()

    reference = committed_provenance(Path(args.reference))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(args.keep) if args.keep else Path(tmp) / "norman2019.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ROOT / "scripts/preprocess_norman.py"),
               "--raw", args.raw, "--out", str(out), "--no-record"]
        print(f"[gate] rebuilding: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            print("[gate] the rebuild itself failed; nothing was compared")
            return 1
        import numpy as np
        with np.load(out, allow_pickle=False) as z:
            rebuilt = json.loads(str(z["provenance"]))

    keys = (set(reference) | set(rebuilt)) - RUN_FIELDS
    bad = []
    for k in sorted(keys):
        if k not in reference:
            bad.append(f"  {k}: absent from the committed record, rebuilt gives {rebuilt[k]!r}")
        elif k not in rebuilt:
            bad.append(f"  {k}: committed {reference[k]!r}, absent from the rebuild")
        elif reference[k] != rebuilt[k]:
            bad.append(f"  {k}: committed {reference[k]!r}, rebuilt {rebuilt[k]!r}")
    if bad:
        print(f"\n[gate] {len(bad)} field(s) disagree with {args.reference}:")
        print("\n".join(bad))
        print("[gate] NORMAN-IDENTITY-FAILED: do NOT submit against these bytes")
        return 1
    print(f"\n[gate] {len(keys)} fields agree with the committed record, digests included")
    print("NORMAN-IDENTITY-OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

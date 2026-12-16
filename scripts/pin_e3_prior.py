#!/usr/bin/env python
"""Pin E3's prior to one Hugging Face commit and write it into the spec (D-3).

D-3: *"`Qwen/Qwen3-8B`, **revision pinned on first download**"*, and the paper states the exact
version. `configs/priors/e3_llm_prior.yaml` ships with `<PIN_COMMIT_SHA>` and
`latentflow/priors/llm.load_spec` **refuses to run against it**, so this is the one step between
the spec and an E3 run.

    python scripts/pin_e3_prior.py                 # show what would be written
    python scripts/pin_e3_prior.py --write         # write it

It resolves the repository's current commit through the Hub API -- a metadata read of a public,
ungated, Apache-2.0 repository; **it does not download the weights**, which belong on the GPU
machine that runs E3. Pinning and fetching are deliberately separate: the pin is a fact about the
paper and has to be recorded in the repository, and the 16 GB belongs in a cache on a cluster.

Once written the value is not to be changed: D-3 says the spec is fixed before any E3 run. Re-running
this with `--write` against an already-pinned spec is refused unless `--repin` is given, and a repin
is a protocol deviation if any E3 result already exists under the old pin.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.priors.llm import PLACEHOLDER, SPEC_PATH, load_spec


def resolve_revision(model: str) -> str:
    """The repository's current commit sha, from the Hub API. No weights are fetched."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "pinning needs huggingface_hub. Install the optional group: "
            "`pip install -e '.[prior]'`.") from exc
    info = HfApi().model_info(model)
    sha = getattr(info, "sha", None)
    if not sha:
        raise SystemExit(f"the Hub returned no commit sha for {model!r}")
    return str(sha)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default=str(SPEC_PATH))
    ap.add_argument("--revision", default=None,
                    help="pin this sha instead of asking the Hub (for an offline machine that "
                         "already has the model cached)")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--repin", action="store_true",
                    help="overwrite a revision that is already pinned; a protocol deviation if any "
                         "E3 result exists under the old one")
    args = ap.parse_args()

    path = Path(args.spec)
    spec = load_spec(path, require_pin=False)
    pinned = spec.revision != PLACEHOLDER and bool(spec.revision.strip())
    if pinned and not args.repin:
        print(f"{path} is already pinned to {spec.revision}")
        print("D-3 fixes the spec before any E3 run. Pass --repin only if no E3 result exists "
              "under this pin, and record it in docs/DEVIATIONS.md if one does.")
        return 0

    revision = args.revision or resolve_revision(spec.model)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise SystemExit(f"{revision!r} is not a 40-character commit sha; a branch name or a tag "
                         f"can move and would not pin anything")
    print(f"model    {spec.model}")
    print(f"revision {revision}")
    if not args.write:
        print("\n(dry run; pass --write to put it in the spec)")
        return 0

    text = path.read_text()
    old = spec.revision if pinned else PLACEHOLDER
    if text.count(old) != 1:
        raise SystemExit(f"{old!r} appears {text.count(old)} times in {path}; refusing to guess "
                         f"which one is the revision")
    path.write_text(text.replace(old, revision))
    check = load_spec(path)
    print(f"wrote {path}: revision {check.revision}")
    print("Commit it. The paper states this sha, and every cached prior is keyed on it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Classify every record's `git_sha` by whether it resolves from the default branch.

Reproduces docs/FINDINGS.md F-30. Needs FULL git history and the remote branches:

    git fetch --prune origin '+refs/heads/*:refs/remotes/origin/*'

`--prune` is required, not tidiness. A branch deleted on the server leaves its
remote-tracking ref behind, `git branch -r --contains` still names it, and a sha
whose only branch is gone then reads as held by a branch that no longer exists --
the exact question this script asks, answered backwards and in the reassuring
direction. Measured: on an unpruned clone 0 of 12 shas read as depending on a
single branch, against 11 of 12 pruned.

Deliberately NOT a CI test: the workflow's checkout is shallow (`tests.yml` sets no
`fetch-depth`), which would make every sha read as unreachable.

Prints, for each experiment root, how many records cite a sha reachable from
origin/main and how many do not, plus the surviving branches that still contain
each unreachable sha. A root at 100% unreachable loses its provenance entirely if
those branches are deleted.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import subprocess
import sys


def _sha(record: dict) -> str | None:
    extra = record.get("extra") or {}
    return (
        extra.get("git_sha")
        or record.get("git_sha")
        or (extra.get("provenance") or {}).get("git_sha")
    )


def collect(results_root: str = "results") -> list[tuple[str, str]]:
    """Return (experiment_root, git_sha) per record.

    Excludes roots beginning `_` (smoke corpora) and deduplicates by realpath, so
    a symlinked results tree is not counted twice -- both exclusions change the
    headline figure and so belong in the function, not in the caller.
    """
    seen: set[str] = set()
    rows: list[tuple[str, str]] = []
    for path in sorted(glob.glob(os.path.join(results_root, "**", "*.json"), recursive=True)):
        parts = path.split(os.sep)
        if len(parts) < 2 or parts[1].startswith("_"):
            continue
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        try:
            with open(path) as handle:
                record = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        sha = _sha(record)
        if sha:
            rows.append((parts[1], sha))
    return rows


def classify(sha: str, ref: str = "origin/main") -> str:
    if subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True).returncode:
        return "missing"
    reachable = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, ref], capture_output=True
    ).returncode
    return "on-main" if reachable == 0 else "off-main"


def containing_branches(sha: str) -> list[str]:
    out = subprocess.run(
        ["git", "branch", "-r", "--contains", sha], capture_output=True, text=True
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip() and "->" not in line]


def stale_ref_warning() -> str | None:
    """Warn when remote-tracking refs outnumber the remote's heads.

    A deleted branch's tracking ref survives a fetch without --prune and makes
    `branch -r --contains` name it, so provenance reads as safer than it is. This
    compares the two counts rather than trusting the clone.
    """
    local = subprocess.run(
        ["git", "for-each-ref", "refs/remotes/origin", "--format=%(refname)"],
        capture_output=True, text=True,
    ).stdout.split()
    remote = subprocess.run(["git", "ls-remote", "--heads", "origin"], capture_output=True, text=True)
    if remote.returncode:
        return "could not reach the remote, so stale tracking refs cannot be ruled out"
    heads = len(remote.stdout.splitlines())
    # one extra local ref is origin/HEAD, which is a symref and not a branch
    if len(local) > heads + 1:
        return (
            f"{len(local)} remote-tracking refs against {heads} remote heads: "
            f"{len(local) - heads - 1} are stale. Re-run after "
            f"`git fetch --prune origin '+refs/heads/*:refs/remotes/origin/*'` -- "
            f"until then every branch count below is too high."
        )
    return None


def main() -> int:
    warning = stale_ref_warning()
    if warning:
        print(f"WARNING: {warning}\n")
    rows = collect()
    if not rows:
        print("no records carry a git_sha -- wrong directory, or results/ is absent")
        return 1
    state = {sha: classify(sha) for _, sha in {(r, s) for r, s in rows}}
    totals = collections.Counter(state[sha] for _, sha in rows)
    print(f"{len(rows)} records, {len(state)} distinct shas")
    print(
        f"  on main {totals['on-main']}, NOT on main {totals['off-main']}, "
        f"missing from clone {totals['missing']}"
    )

    per: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for root, sha in rows:
        per[root][state[sha]] += 1
    print("\nper experiment root, worst first:")
    for root, counts in sorted(per.items(), key=lambda kv: -kv[1]["off-main"]):
        total = sum(counts.values())
        print(
            f"  {root:<28} {total:>5} records   off-main {counts['off-main']:>5}"
            f" ({100 * counts['off-main'] / total:>3.0f}%)"
        )

    print("\nunreachable shas and the branches that still hold them:")
    for sha in sorted({s for _, s in rows if state[s] == "off-main"}):
        branches = containing_branches(sha)
        where = ", ".join(branches) if branches else "*** NO surviving branch ***"
        print(f"  {sha[:7]}  {where}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

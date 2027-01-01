#!/usr/bin/env python3
"""Classify every record's `git_sha` by whether it resolves from the default branch.

Reproduces docs/FINDINGS.md F-30. Needs FULL git history and the remote branches:

    git fetch --prune origin '+refs/heads/*:refs/remotes/origin/*'

`--prune` is required, not tidiness. A branch deleted on the server leaves its
remote-tracking ref behind, `git branch -r --contains` still names it, and a sha
whose only branch is gone then reads as held by a branch that no longer exists --
the exact question this script asks, answered backwards and in the reassuring
direction.

How wrong it goes is a property of the clone, not a fixed figure: a clone 189 refs
stale read 0 of 12 shas as depending on a single branch, one 7 refs stale read 8,
and both read 11 once pruned. So an unpruned clone reads anywhere up to the true
count, and no single unpruned number is *the* unpruned result.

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


def surplus_ref_warning() -> str | None:
    """Warn when remote-tracking refs outnumber the remote's heads.

    Any surplus ref inflates `branch -r --contains`, so provenance reads as safer
    than it is. Staleness is one cause and not the only one: a review alias
    deliberately fetched under another name (`origin/p142`) counts the same, and
    pruning removes it only until the next review re-creates it. The condition is
    the surplus; the cause is for the reader to tell apart, so this reports the
    count and names both possibilities rather than asserting a diagnosis.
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
        surplus = len(local) - heads - 1
        return (
            f"{len(local)} remote-tracking refs against {heads} remote heads: "
            f"{surplus} surplus. Every branch count below is too high by up to that "
            f"much. A surplus ref is either stale (a branch deleted on the server, "
            f"cleared by `git fetch --prune origin "
            f"'+refs/heads/*:refs/remotes/origin/*'`) or an alias fetched under "
            f"another name, which is legitimate and will come back -- check which "
            f"before concluding the clone is wrong."
        )
    return None


def main() -> int:
    warning = surplus_ref_warning()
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

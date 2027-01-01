"""No tracked file may carry an unresolved merge-conflict marker.

Why this exists, and it is not hypothetical. On 2026-12-30 a merge left `<<<<<<<`,
`=======` and `>>>>>>>` in `docs/DECISIONS.md`, and **the register's numbering-integrity
check passed on that file**: both rows were present and in order, and that check reads row
headings, which a marker is not. So the one defect a merged register most needs caught was
invisible to the check written to guard it (ORCHESTRATOR, PR #135's body). The reviewing
session's first independent check of the same question was broken in the sibling way --
`git grep ... | head; echo "exit $?"` reports **head's** status, not grep's, so it printed
success whether or not anything matched (VERIFY, report 148's addendum). Two checks that
could not fail, on one question, within an hour.

The guard is therefore deliberately dumb: it **counts occurrences** in every tracked file
rather than reading any exit code, and it is repository-wide rather than register-wide,
because nothing about the fault is specific to a register.

**What the first version of this guard did on its first run, which is why the predicate is
narrow.** Written as `line.startswith("=======")`, it flagged
`reports/build/2026-12-18_054_...md:109` -- pytest's `=========================== short
test summary` inside a fenced code block, a *record of a test run*. A tracked report that
quotes tool output is the obvious thing a repository-wide grep will trip over, and the
obvious thing nobody thinks of. So a marker now has to be **exactly seven** of its
character, and a bare `=======` counts only in a file that also carries a `<<<<<<<` or a
`>>>>>>>`, because a real conflict never produces the middle line alone -- while seven
equals signs on their own are also a markdown heading underline.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Written split so that this file does not itself contain a marker at the start of a line,
# which would make the guard fail on its own source.
OPEN, MID, CLOSE = "<" * 7, "=" * 7, ">" * 7
MARKERS = (OPEN, MID, CLOSE)


def _is_marker(line: str, marker: str) -> bool:
    """Exactly seven of the character, then end of line or a space.

    `startswith` alone matches pytest's separator rules and markdown underlines; see the
    module docstring for the report this fired on.
    """
    line = line.rstrip()
    if not line.startswith(marker):
        return False
    rest = line[len(marker):]
    return rest == "" or rest.startswith(" ")

# This file documents the markers it looks for, so it is the one exemption, by exact path.
EXEMPT = {"tests/test_no_conflict_markers.py"}


def _tracked_text_files() -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"],
        capture_output=True, text=True, check=True,
    ).stdout.split("\n")
    return [p for p in out if p and p not in EXEMPT]


def test_the_listing_is_not_empty():
    """The guard must know what it covers: an empty file list passes vacuously."""
    files = _tracked_text_files()
    assert len(files) > 100, f"expected the whole tree, got {len(files)} paths"
    assert "docs/DECISIONS.md" in files
    assert "PROTOCOL.md" in files


def test_no_tracked_file_carries_a_conflict_marker():
    offenders: list[str] = []
    for rel in _tracked_text_files():
        p = ROOT / rel
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue                      # binary or unreadable: not our business
        lines = text.split("\n")
        # A real conflict always carries an opening or closing marker. A bare middle line
        # is a markdown heading underline far more often than it is a conflict.
        flank = any(_is_marker(l, OPEN) or _is_marker(l, CLOSE) for l in lines)
        wanted = MARKERS if flank else (OPEN, CLOSE)
        for n, line in enumerate(lines, start=1):
            if any(_is_marker(line, m) for m in wanted):
                offenders.append(f"{rel}:{n}")
    assert offenders == [], "unresolved merge-conflict markers: " + ", ".join(offenders)


@pytest.mark.parametrize("marker", MARKERS)
def test_the_check_can_fail(tmp_path, marker):
    """Non-vacuity, per PROTOCOL item 28: show the predicate rejecting a planted marker.

    The real test walks tracked files, so this exercises the same predicate on a line that
    is known to be bad. Without this, a typo in MARKERS would make the guard silent rather
    than wrong.
    """
    assert _is_marker(marker + " HEAD", marker)
    assert _is_marker(marker, marker)                      # bare, no branch name
    clean = "| D-94 | Which world-model baselines the main tables carry |"
    assert not any(_is_marker(clean, m) for m in MARKERS)
    # The two shapes that made the first version of this guard wrong.
    assert not _is_marker("=" * 27 + " short test summary", MID)
    assert not _is_marker("<" * 9 + " not a marker", OPEN)

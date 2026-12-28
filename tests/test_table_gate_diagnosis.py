"""Why a table prints nothing, said out loud (report 086).

All seven tables are gated \\TBD and have been since the gate was written. The reason is not that
the work is unverified: it is that **no VERIFY report declares the item string any table names**,
so the gate cannot be satisfied by any report, present or future. `passing_commits` returning `[]`
is the same value for "not checked yet" and "unsatisfiable as spelled", and the pipeline printed the
same `\\TBD` for both.

The fix is a diagnosis, not a looser match. Three passing reports *contain* `M2.2` inside a longer
item string and one of them is `M2.2 VERIFY 020 notes` -- a report that checked notes, not a table.
Matching on a substring would print cells on the strength of that.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from make_tables import (
    TABLES,
    TBD,
    build,
    declared_items,
    gate_diagnosis,
    passing_commits,
    verify_ledger,
)

from tests.test_make_tables import one_cell_table, write_summary, write_verify

VERIFY_DIR = Path(__file__).resolve().parents[1] / "reports" / "verify"


# --------------------------------------------------------------------------------------------
# the state of the real repository
# --------------------------------------------------------------------------------------------


# `tab:grn` and `tab:collapse` both declare `M2.2`, which TWO reports declare and BOTH FAIL. The
# other five declare items no report has ever declared. These are different situations and the
# point of the diagnosis is that they stop printing the same thing.
TABLES_WITH_A_VERDICT = {"tab:grn", "tab:collapse"}


@pytest.mark.parametrize("label", sorted(TABLES))
def test_every_real_table_says_which_of_the_three_situations_it_is_in(tmp_path, label):
    """The finding itself, asserted against the repository's own reports.

    If someone reconciles the item strings this goes red, which is the correct outcome: the message
    would then be wrong. It is not pinning the defect in place, it is pinning that the defect is
    *announced* for as long as it exists.
    """
    ledger, declared = verify_ledger(VERIFY_DIR), declared_items(VERIFY_DIR)
    table = TABLES[label]
    assert passing_commits(ledger, table.item) == []
    _, stats = build(table, tmp_path, ledger, False, declared=declared)
    assert stats["verified_commits"] == []
    wanted = ("none of them passing" if label in TABLES_WITH_A_VERDICT
              else "cannot be satisfied by any report")
    assert any(wanted in d for d in stats["diagnostics"]), (
        f"{label} declares item {table.item!r}; diagnostics were {stats['diagnostics']}")


def test_five_tables_name_an_item_no_report_has_ever_declared(tmp_path):
    """Both halves, because either alone has an innocent explanation.

    An empty ledger would explain an empty intersection without any item-string problem, and a
    ledger with no overlap but no entries at all would mean the reports are not being parsed.
    """
    declared = declared_items(VERIFY_DIR)
    assert len(declared) > 10, "no VERIFY reports parsed -- the finding would be about the parser"
    unsatisfiable = {label for label, t in TABLES.items() if t.item not in declared}
    assert unsatisfiable == set(TABLES) - TABLES_WITH_A_VERDICT
    assert not ({t.item for t in TABLES.values()} & set(verify_ledger(VERIFY_DIR)))


def test_loosening_the_match_would_overturn_two_failing_verdicts(tmp_path):
    """Why the match must stay exact, measured rather than argued.

    The name undersells what this checks, and is kept because the behaviour is what matters.

    `M2.2` is declared by two reports and both FAIL -- but a substring match would never see them,
    because `passing_commits` reads the PASSING ledger and `verify_ledger` drops a FAIL before any
    match happens (VERIFY report 111 correcting my §2). What a loosening really does is worse:
    three *passing* reports carry `M2.2` inside a longer string and each names a usable sha, and the
    same holds for `M4.1` and `M4.2`. **Four tables would fill with numbers stamped VERIFY-passed on
    the strength of genuine passing reports with genuine commits** -- which is the version that
    survives review, where printing over a visible FAIL would be caught on the first read.
    """
    declared = declared_items(VERIFY_DIR)
    ledger = verify_ledger(VERIFY_DIR)
    assert "M2.2" in declared and "M2.2" not in ledger      # declared, and not by a passing report
    containing = sorted(k for k in ledger if "M2.2" in k and k != "M2.2")
    assert len(containing) == 3, containing
    assert any("notes" in k for k in containing)


# --------------------------------------------------------------------------------------------
# the gate still works in the other direction
# --------------------------------------------------------------------------------------------


def test_an_exactly_matching_passing_report_still_prints_the_cell(tmp_path):
    """The positive control. Without it this file only proves nothing ever prints."""
    root, vdir = tmp_path / "results", tmp_path / "verify"
    write_summary(root, "synth", "SynthTask", "lf_gfn", "success_rate")
    write_verify(vdir, "M9.9")
    ledger, declared = verify_ledger(vdir), declared_items(vdir)
    assert passing_commits(ledger, "M9.9") != []
    _, stats = build(one_cell_table(), root, ledger, False, declared=declared)
    assert stats["n_values"] == 1 and stats["n_tbd"] == 0
    assert stats["diagnostics"] == []


def test_an_item_that_merely_contains_the_code_does_not_satisfy_the_gate(tmp_path):
    """The loosening that must never be made, pinned as behaviour rather than as a comment."""
    root, vdir = tmp_path / "results", tmp_path / "verify"
    write_summary(root, "synth", "SynthTask", "lf_gfn", "success_rate")
    write_verify(vdir, "M9.9 notes on the shared world model")
    ledger, declared = verify_ledger(vdir), declared_items(vdir)
    text, stats = build(one_cell_table(), root, ledger, False, declared=declared)
    assert stats["n_values"] == 0 and TBD in text
    assert any("must not be made to do" in d for d in stats["diagnostics"])
    assert any("M9.9 notes on the shared world model" in d for d in stats["diagnostics"])


def test_the_substring_hint_reaches_the_case_that_returns_early(tmp_path):
    """VERIFY report 111 fix 2, and it is the case where the hint matters most.

    `near` used to be computed only in the final branch. An item that IS declared -- by a FAIL --
    returns before it, so the hint was absent from exactly the two real tables whose substring
    parents are PASSING reports carrying usable shas. Here: the code itself fails, a longer string
    containing it passes, and the diagnosis must still name the loosening it is refusing.
    """
    vdir = tmp_path / "verify"
    write_verify(vdir, "M9.9", verdict="FAIL", name="a.md")
    write_verify(vdir, "M9.9 shared world model (DEV-008)", verdict="PASS", name="b.md")
    msg = gate_diagnosis("M9.9", verify_ledger(vdir), declared_items(vdir))
    assert "none of them passing" in msg          # still the right case
    assert "M9.9 shared world model (DEV-008)" in msg
    assert "must not be made to do" in msg


def test_the_hint_names_the_passing_parent_not_every_parent(tmp_path):
    """A substring match consults the PASSING ledger, so a failing parent cannot satisfy it."""
    vdir = tmp_path / "verify"
    write_verify(vdir, "M9.9 that passed", verdict="PASS", name="a.md")
    write_verify(vdir, "M9.9 that failed", verdict="FAIL", name="b.md")
    msg = gate_diagnosis("M9.9", verify_ledger(vdir), declared_items(vdir))
    assert "M9.9 that passed" in msg and "M9.9 that failed" not in msg


def test_the_two_populations_are_reported_under_their_own_names(tmp_path):
    """Fix 3. The count of items declared by SOME report is not the passing ledger's count."""
    vdir = tmp_path / "verify"
    write_verify(vdir, "A1", verdict="PASS", name="a.md")
    write_verify(vdir, "A2", verdict="FAIL", name="b.md")
    msg = gate_diagnosis("ZZ", verify_ledger(vdir), declared_items(vdir))
    assert "2 distinct items are declared by some report and 1 by a passing one" in msg


# --------------------------------------------------------------------------------------------
# the three situations are told apart
# --------------------------------------------------------------------------------------------


def test_an_item_declared_only_by_failing_reports_says_so(tmp_path):
    vdir = tmp_path / "verify"
    write_verify(vdir, "M9.9", verdict="FAIL")
    ledger, declared = verify_ledger(vdir), declared_items(vdir)
    msg = gate_diagnosis("M9.9", ledger, declared)
    assert "none of them passing" in msg and "2026-12-20_099_x.md" in msg
    assert "cannot be satisfied" not in msg


def test_a_passing_report_with_a_placeholder_sha_is_its_own_case(tmp_path):
    """`abc1234` is valid hex and is the template's placeholder, so it reaches the ledger and is
    then rejected as a commit. That is a third situation and it is not an unsatisfiable gate."""
    vdir = tmp_path / "verify"
    write_verify(vdir, "M9.9", commit="")
    ledger, declared = verify_ledger(vdir), declared_items(vdir)
    assert "M9.9" in ledger and passing_commits(ledger, "M9.9") == []
    msg = gate_diagnosis("M9.9", ledger, declared)
    assert "none names a usable commit sha" in msg
    assert "cannot be satisfied" not in msg


def test_declared_items_keeps_every_verdict_where_the_ledger_keeps_one(tmp_path):
    """The two populations differ by exactly the non-passing reports, which is the whole point."""
    vdir = tmp_path / "verify"
    write_verify(vdir, "M1.1", verdict="PASS", name="a.md")
    write_verify(vdir, "M1.2", verdict="FAIL", name="b.md")
    write_verify(vdir, "M1.3", verdict="PASS-WITH-NOTES", name="c.md")
    assert set(verify_ledger(vdir)) == {"M1.1", "M1.3"}
    assert set(declared_items(vdir)) == {"M1.1", "M1.2", "M1.3"}

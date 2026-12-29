"""The requester's first name stays where it already is, and goes into nothing new.

He ruled on this himself on 2026-12-28, on a decision card offering a scrub of the public
repository: **"Stop adding it, leave what is there."** So this is not a privacy scrub -- nothing is
rewritten, and `docs/DEVIATIONS.md`'s approval lines keep the name because naming who approved a
departure from the pre-registration is that register's whole point. What the ruling forbids is
*growth*: a hundred and forty-two files hold it today, and report prose written from now on says
"the requester".

The baseline is a committed list rather than a number, because a count cannot say which files are
allowed and would pass for any swap of one file for another.

**This file must not contain the name itself** -- it would be the hundred and forty-third, and a
guard that violates the rule it enforces is the shape this loop keeps finding. So the name is read
out of `docs/DEVIATIONS.md`'s `Approved by:` schema, which is the one place it is carried on
purpose. That has a second effect worth having: if those lines are ever rewritten, this guard fails
loudly instead of silently grepping for nothing.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("name_baseline.txt")


def _git(*args: str) -> str:
    return subprocess.run(
        ("git", *args), cwd=REPO, capture_output=True, text=True, check=True
    ).stdout


def _the_name() -> str:
    """Read the first name out of the register that carries it deliberately."""
    text = (REPO / "docs" / "DEVIATIONS.md").read_text()
    names = re.findall(r"^- Approved by: ([A-Z][a-z]+) \(\d{4}-", text, re.MULTILINE)
    assert names, (
        "docs/DEVIATIONS.md carries no `- Approved by: <Name> (<date>` line. Either the register's "
        "schema changed, in which case this guard needs rewriting rather than deleting, or the name "
        "has been scrubbed after all -- which would be a reversal of the 2026-12-28 ruling and is "
        "not something a test should paper over."
    )
    # VERIFY report 131: this file's own failure mode, arriving through the one input it does not
    # check. The regex finds one distinct name and three occurrences today, so `names[0]` is right.
    # But a future DEVIATIONS entry approved by someone else, landing earlier in the file, would
    # make the guard grep for THAT name -- and then it passes while enforcing nothing. It cannot
    # fire until a second approver exists, which is why it is an assertion rather than a rewrite.
    assert len(set(names)) == 1, (
        "docs/DEVIATIONS.md carries more than one `Approved by:` name "
        f"({sorted(set(names))}), so this guard can no longer infer whose name the rule is "
        "about. Name the requester explicitly here rather than reading the first match, or "
        "the guard greps for the wrong name and passes while enforcing nothing."
    )
    return names[0]


@pytest.fixture(scope="module")
def carriers() -> set[str]:
    name = _the_name()
    # `--untracked` is load-bearing: without it a brand-new report file is invisible to the
    # guard until the moment it is committed, which is exactly when nobody is looking at it.
    # Measured, not assumed -- the first sabotage against this test wrote an uncommitted file
    # carrying the name and the suite stayed green. Ignored paths stay excluded, so the data
    # and results trees are not walked.
    out = _git("grep", "-lI", "--untracked", name, "--", ".")
    return {line for line in out.splitlines() if line}


def test_the_name_is_in_no_file_that_did_not_already_carry_it(carriers: set[str]) -> None:
    allowed = {line.strip() for line in BASELINE.read_text().splitlines() if line.strip()}
    added = sorted(carriers - allowed)
    assert not added, (
        "These tracked files carry the requester's first name and were not among the 142 that "
        "carried it when he ruled 'stop adding it, leave what is there' on 2026-12-28:\n  "
        + "\n  ".join(added)
        + "\nWrite 'the requester' in new report prose. If a file genuinely must carry the name -- "
        "a new DEVIATIONS approval line is the one case -- add it to tests/name_baseline.txt in the "
        "same commit, so the addition is reviewed rather than absorbed."
    )


def test_the_baseline_is_not_quietly_growing(carriers: set[str]) -> None:
    """A baseline that is edited whenever it fails enforces nothing.

    142 is the number he was shown on the card, so it is the number this guard holds to. Removing
    the name from a file is allowed and shrinks the set; the assertion is one-sided for that reason.
    """
    allowed = {line.strip() for line in BASELINE.read_text().splitlines() if line.strip()}
    assert len(allowed) <= 142, (
        f"tests/name_baseline.txt lists {len(allowed)} files against the 142 the ruling was made "
        "on. The list is an exception register, not a record of what happens to be true."
    )
    assert carriers <= allowed


def test_the_register_that_carries_the_name_on_purpose_still_does(carriers: set[str]) -> None:
    """The ruling's other half: nothing is rewritten.

    A scrub would pass the test above -- an empty set is a subset of anything -- so the guard would
    agree with the outcome he declined. `docs/DEVIATIONS.md` is where the name is load-bearing.
    """
    assert "docs/DEVIATIONS.md" in carriers, (
        "docs/DEVIATIONS.md no longer carries the name in an approval line. He chose to leave what "
        "is there; removing it is a different decision and is his to make, not a cleanup."
    )


def test_every_named_approval_carries_the_route_it_was_given_by():
    """A name and a date are a form; the route is the evidence the approval happened.

    `docs/DEVIATIONS.md`'s template offered `<Name> (date)` as a filled-in alternative, and
    `_the_name()` above asserts that exactly this shape exists -- so a fabricated approval line is
    not something the guard would have caught, it is **the shape the guard asks for**. On
    2026-12-29 an entry was drafted ending `Approved by: <the requester's name> (2026-12-29)` for a
    deviation the
    requester had never seen; it was stopped before it reached the file, and no reading of the prose
    would have found it.

    The repair is not a check on the name. It is that **a real approval with no route is
    indistinguishable from an invented one**, so every named approval must say HOW it was given: the
    requester's own words quoted, the decision card and the option taken, or the instruction that
    carried it. Nine of the register's eleven name-carrying lines already did; the two that did not
    (DEV-027 and DEV-028) were genuine approvals, which is exactly the point.
    """
    text = (REPO / "docs" / "DEVIATIONS.md").read_text()
    lines = [ln for ln in text.splitlines()
             if re.match(r"^- Approved by: [A-Z][a-z]+ \(\d{4}-", ln)]
    assert lines, "the register's named-approval shape has changed; rewrite this guard, do not delete it"
    routeless = [ln for ln in lines
                 if '"' not in ln and "card" not in ln.lower() and "instruction" not in ln.lower()]
    assert not routeless, (
        "a named approval line carries no route, so it cannot be told apart from a filled-in "
        "template. Add the quoted words, the decision card and the option taken, or the "
        "instruction that carried it:\n  " + "\n  ".join(routeless))

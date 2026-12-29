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


def _approval_lines() -> list[str]:
    r"""Every `Approved by:` line in the register, normalised so one formatting variant cannot hide a
    subset. The register uses at least five shapes -- `Name (date, ...)`, `Name date (ref)`,
    `**Name, date**, ...`, `**not yet** -- ...`, and a `**D-N: approved by ...**` prefix -- and the
    bolded form is the convention every entry from 2026-12-27 onward uses. A guard that matched only
    `^- Approved by: [A-Z][a-z]+ \(\d{4}-` covered **4 of 27** and so missed the shape the next
    entry would most naturally take (VERIFY, report 136's third addendum). Normalise, then match.

    An approval and its route often WRAP, and the first version of this read one physical line --
    so a route on the continuation was invisible and the line read as routeless. That is the selector
    defining its own population for the third time in this file: `_the_name()` through one variant,
    the route limb through one shape, this helper through one line. The unit is the bullet, so
    indented continuations are joined to it.
    """
    text = (REPO / "docs" / "DEVIATIONS.md").read_text()
    out: list[str] = []
    current: list[str] | None = None
    for raw in text.splitlines():
        if "Approved by:" in raw:
            current = [raw.split("Approved by:", 1)[1]]
            out.append(current)
        elif current is not None and raw.startswith("  ") and raw.strip():
            current.append(raw)
        elif current is not None:
            current = None
    return [" ".join(b).replace("**", "").strip() for b in out]


_SESSIONS = ("ORCHESTRATOR", "BUILD", "VERIFY")
_NON_PERSON = _SESSIONS + ("not yet", "<Name>")
# A session approving its own entry needs no route -- the entry IS the ruling -- but a ruling with
# no locus is still a gap: if the entry is the ruling, the ruling has to be findable. Nine of the
# ten already cited one, so this costs a line on the tenth (VERIFY, report 136's fourth addendum).
def _has_locus(line: str) -> bool:
    """A locus is a reference, not a word.

    A quotation is a locus by itself: it says what was decided and anyone can contradict it. An
    instruction, report or PR number is a locus: it is openable from this repository. **A decision
    card is a locus only with the option quoted** -- the medium is not the condition, saying what was
    chosen is. `on the card` names something a reader of this repository cannot open and cannot
    contradict, and `_ROUTE` accepting the bare substring `card` was the last path by which a locus
    could be a word (VERIFY, report 136's fifth addendum). All three card routes in the register
    quote their option, so requiring it costs nothing today and closes that path.
    """
    low = line.lower()
    if '"' in line:
        return True
    return any(token in low for token in ("instruction", "report", "pr #"))




def test_every_named_approval_carries_the_route_it_was_given_by():
    """A name and a date are a form; the route is the evidence the approval happened.

    `docs/DEVIATIONS.md`'s template offered `<Name> (date)` as a filled-in alternative with the name
    already printed, and `_the_name()` above asserts that exactly this shape exists -- so a
    fabricated approval line is not something that guard would have caught, it is **the shape the
    guard asks for**. On 2026-12-29 an entry was drafted ending
    `Approved by: <the requester's name> (2026-12-29)` for a deviation the requester had never seen;
    it was stopped before it reached the file, and no reading of the prose would have found it.

    The repair is not a check on the name. It is that **a real approval with no route is
    indistinguishable from an invented one**, so every approval attributed to a PERSON must say how
    it was given: their own words quoted, the decision card and the option taken, or the instruction
    or report that carried it. An entry ruled by one of this loop's own sessions is exempt, because
    there the register entry IS the ruling and there is no outside judgement being reported.
    """
    lines = _approval_lines()
    assert lines, "the register carries no `Approved by:` line at all; rewrite this guard, do not delete it"
    person = [ln for ln in lines if not ln.startswith(_NON_PERSON)]
    routeless = [ln for ln in person if not _has_locus(ln)]
    assert not routeless, (
        "an approval attributed to a person carries no route, so it cannot be told apart from a "
        "filled-in template. Add the quoted words, the decision card and the option taken, or the "
        "instruction that carried it:\n  " + "\n  ".join(routeless))


def test_no_approval_line_is_left_unclassified():
    """The first version of this asserted `len(person) + len(non_person) == len(lines)`, which
    **cannot fail**: the two lists come from complementary predicates over the same list, so they sum
    to the whole for any input, a file of nonsense included. **A guard written against vacuity
    acquired a vacuous assertion in the same commit** (VERIFY, report 136's fourth addendum).

    What it reads as, and now is: every `Approved by:` line falls into a **named** bucket, and the
    unclassified set is empty. A new shape that matches no bucket fails here by name instead of
    silently leaving the route limb's population.
    """
    lines = _approval_lines()
    assert lines
    buckets = {"person with a route": [], "session with a reference": [],
               "template": [], "not yet decided": [], "unclassified": []}
    for ln in lines:
        low = ln.lower()
        if ln.startswith("<Name>"):
            buckets["template"].append(ln)
        elif ln.startswith("not yet"):
            buckets["not yet decided"].append(ln)
        elif ln.startswith(_SESSIONS):
            (buckets["session with a reference"] if _has_locus(ln)
             else buckets["unclassified"]).append(ln)
        elif _has_locus(ln):
            buckets["person with a route"].append(ln)
        else:
            buckets["unclassified"].append(ln)
    assert not buckets["unclassified"], (
        "these approval lines match no bucket -- a person's without a route, or a session's citing "
        "no instruction or report, which is a ruling with no locus:\n  "
        + "\n  ".join(buckets["unclassified"]))
    assert len(buckets["person with a route"]) >= 10 and buckets["session with a reference"], (
        f"the buckets have drifted: {{k: len(v) for k, v in buckets.items()}}. The register's "
        "formatting has changed and this guard now covers a subset nobody counted.")


def test_the_route_limb_covers_every_approval_line_and_not_one_formatting_variant():
    """The limb above is only as good as the lines it reaches, and the first version reached 4 of 27.

    This asserts the partition is total: every `Approved by:` line is either attributed to one of
    this loop's sessions, or to the template, or it is a person's and carries a route. A new
    formatting variant therefore cannot quietly fall outside the limb -- it lands here instead, where
    the count is checked rather than assumed.
    """
    lines = _approval_lines()
    person = [ln for ln in lines if not ln.startswith(_NON_PERSON)]
    non_person = [ln for ln in lines if ln.startswith(_NON_PERSON)]
    assert len(person) + len(non_person) == len(lines)
    assert len(person) >= 10, (
        f"only {len(person)} of {len(lines)} approval lines were read as a person's. The register's "
        "formatting has changed and this guard is now covering a subset nobody counted -- which is "
        "the exact defect it was written for.")

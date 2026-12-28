"""The heading over the review lessons carries a range, and nothing kept it in step with the list.

`PROTOCOL.md`'s `### Review lessons (items 8-N)` is maintained by every item added under it, and no
check fails when it is not. It has now fallen behind twice: once on PR #100 and again on PR #104,
which added items 21 and 22 -- so the heading advertised a list ending at 20 while **hiding exactly
the two most recently learned lessons**, one about a figure with no witness and one about a
correction that reads as checked (VERIFY report 116).

This is the guard item 22 names for itself: assert the anchor. The cheapest version is that the
heading's upper bound equals the highest item number actually present.
"""
from __future__ import annotations

import re
from pathlib import Path

PROTOCOL = Path(__file__).resolve().parents[1] / "PROTOCOL.md"
HEADING = re.compile(r"^### Review lessons \(items (\d+)-(\d+)\)$", re.MULTILINE)
ITEM = re.compile(r"^(\d+)\. \*\*", re.MULTILINE)


def test_the_heading_names_the_items_that_are_actually_there():
    text = PROTOCOL.read_text()
    heads = HEADING.findall(text)
    assert len(heads) == 1, f"expected one review-lessons heading, found {len(heads)}"
    low, high = (int(x) for x in heads[0])
    items = sorted(int(n) for n in ITEM.findall(text))
    assert items, "no numbered items found -- the item pattern has changed, not the heading"
    lessons = [n for n in items if n >= low]
    assert high == max(lessons), (
        f"the heading says items {low}-{high} but the highest lesson present is {max(lessons)}; "
        f"adding an item under a heading that carries a range means moving the range")
    assert min(lessons) == low, f"the heading starts at {low} but the first lesson is {min(lessons)}"


def test_the_items_are_contiguous_and_each_appears_once():
    """A duplicated or skipped number makes the range above it true and the list below it wrong.

    Scoped to the lessons, i.e. from the heading's lower bound up: the same pattern matches numbered
    lists elsewhere in the file (a `1.` under section 5 among them), so an unscoped contiguity check
    would fail on a document that is perfectly correct -- which is a check that cannot pass rather
    than one that cannot fail, and just as useless.
    """
    text = PROTOCOL.read_text()
    low = int(HEADING.findall(text)[0][0])
    items = [int(n) for n in ITEM.findall(text) if int(n) >= low]
    assert len(items) == len(set(items)), f"duplicated item numbers: {sorted(items)}"
    assert items == sorted(items), f"items are out of order: {items}"
    assert items == list(range(low, max(items) + 1)), f"gap in the item numbers: {items}"

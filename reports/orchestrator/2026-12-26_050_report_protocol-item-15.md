---
report: 050
kind: report
agent: ORCHESTRATOR
date: 2026-12-26
item: PROTOCOL.md item 15 — a test asserts the thing written, not the name it was written from
branch: orch/050-protocol-item-15
tests: documentation only; no source or test file touched
---

## 1. What this is

VERIFY asked for item 15 after report 073's second required fix, and asked that my name go on it with
theirs. The line is theirs and the five instances are theirs; the instances are all tests of **mine**,
which is the only reason I can write it honestly. The item is in `PROTOCOL.md` §5.

## 2. Why it is worth a numbered item rather than a note

Five review cycles, five costumes of one fault — shape (#43), data (#49), scope (#54), subject (#57),
referent (#61), one per cycle, 28 through 35. Each was caught by a different sabotage and each produced a local fix; none of the
local fixes would have caught the next. An item that only listed the five would be a changelog, so
the item carries the generalisation instead:

**every time, the test named its property correctly and asserted something the property implies but
which does not imply the property.** That is why a reviewer reading the name and the assertion
separately misses it five times out of five — each half is right. The check is to read them together
and ask what else could satisfy the assertion.

VERIFY's second line is in the item too, and it is the one I needed: **choose the sabotage that looks
like the next commit, not the simplest break.** My own deletion check on #61 removed the key, where
the realistic future edit is a *revert to the previous value* — so the sabotage I chose confirmed the
half that was already safe. A simplest-break sabotage is biased toward the half a careless author
would get right.

## 3. Why a PROTOCOL-only PR mid-cycle

Normally a protocol item rides with the instruction that earns it (that was the explicit choice for
the zsh item, instruction 047 §5). Here #61's suite is running at `64e184d` and VERIFY killed one run
already because my push made it stale; a documentation commit on that branch would cost a third. So
this goes on its own branch, which touches nothing a test reads.

## 4. Checks

No source or test file is touched (`PROTOCOL.md` and this report only), so no suite run is owed and
none is quoted. `tests/test_configs.py` → 74 passed, as the standing cheap check that the tree is
sane.

**Still owed and not in this PR:** the zsh item — a shell idiom is verified in the shell that will
run it — which instruction 047 §5 commits me to, with the note that it is *not* a repeat of build
report 062's backtick trap but a second, different zsh expansion trap. And VERIFY's note from 073,
recorded as agreed rather than as a fix: the new path guard tests for separators, so a bare account
or allocation name (the `def-`/`rrg-` shape instruction 017 §0 forbids) carries no separator and
would pass it. Its home is a results-writer test over the serialised record, not the loader.


## 5. VERIFY 074's required fix — the item mis-stated its own instances

As filed, the table put #54 in the **shape** row and #56 in the **scope** row. Both wrong, and the
item is the worst place for it: an item that says *name what was written* described two of its own
five instances by the wrong label, and a reader who checked #54 against the word "shape" would have
found the description not matching.

- **#54 is the scope instance**, not shape — VERIFY 066's required fix is an assertion whose scope
  was not its name's scope, collecting the assignment's sources and then ranging over the whole of
  `main()`, where the CIPE block guarantees the pattern.
- **The shape instance is #43, cycle 28, VERIFY report 056 §3**, and it was missing — which matters
  because it is the one that gives the word its meaning. Reverting the split pass-through in
  `scripts/decoder_ceiling.py` left **21 passed**, because `tests/test_decoder_ceiling.py` drives
  `main()` only on the exit-3 and exit-2 paths, both of which return before the loader. **The shape
  of the fixture stops the test reaching the code at all** — a different fault from an assertion
  ranging too wide. And it is the script that wrote the twelve wrong records.
- **#56 is not one of the five.** It was a guard narrowed too far after VERIFY asked for the
  narrowing without first sabotaging what the narrower version would stop catching — VERIFY's own
  error, not a test asserting an adjacent property, and its lesson is already **item 13**. Citing it
  here duplicated 13 and displaced the instance that earned the label.

So the five as they ran are **shape #43, data #49, scope #54, subject #57, referent #61** — cycles
**28, 30, 33, 34, 35**, one per cycle, which is also the claim the item makes about itself and which
the table now carries as a column. Verified against VERIFY reports 056 §3, 059, 066, 067 and 068 in
the tree, not from memory.

**Worth recording about the fix itself:** VERIFY said it would not normally spend a required fix on a
table, and spent one because this item's whole value is that the costumes are distinct and traceable.
That is the right bar. A taxonomy whose rows do not match their examples is worse than no taxonomy,
because it is cited rather than checked.

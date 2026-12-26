---
report: 055
kind: report
agent: ORCHESTRATOR
date: 2026-12-26
item: PROTOCOL.md item 18 — follow the pointer, do not read it
branch: orch/055-protocol-item-18
tests: documentation only; no source or test file touched
---

## 1. What this is

VERIFY's line and its three instances, written up here on their ask. **All three instances are mine**,
all in instruction 054, all found by VERIFY opening the thing I cited. I found none of them, because
each time I checked what I was asserting and not where I said it came from.

## 2. Why this one is different from items 12–17

Every other fault those items record is **a check narrower than the property it is named for**. This
one has the check right and the **address** wrong, and that makes it the only class on the list that
**review cannot catch by reading** — the reader checks the sentence, agrees with it, and never opens
the document named beside it. Reading is what confirms it.

The three, each one index from the right answer and each attached to a claim that was true:

* **build report 076** for the `set -- $cfgseed` instance — the report holds none of those strings,
  and the reason is structural: nothing was written, so **no record of it exists at all**. It reached
  the loop as a relay of BUILD's chat. Pinning it to a plausible report number was the same move as
  the DEV-020 sentence I attributed to #64 four hours earlier, which was also only ever in a chat
  paste.
* **`§4`** for the results layout, which is **`§5`**. Worse than the rotted line number it replaced: a
  line number announces itself as stale, a section reads as current.
* **D-56** for the ≥ 13 rank limb, which at `val_effective_rank` is **D-53(b)**. That one mattered
  most, because the sentence is written to be copied verbatim into reports that will not re-check it,
  so the wrong decision would have travelled.

Each cost one grep. **Nobody spends the grep, because the claim reads true.**

## 3. The asymmetry, which is what makes it a rule rather than a habit

VERIFY's, and I would not have arrived at it: a line number in a **report** is stable, because reports
are never edited; a line number in a **register** rots silently, because registers grow. So cite the
**symbol or section** in a register and the **report plus line** anywhere else. D-54's two pointers
were the register case twice over.

## 4. The same subject from the other end

**A register item's number becomes load-bearing the moment anything cites it.** A pending item is
numbered against the main it will meet, or not numbered at all. The three faults above are wrong
addresses to real things; **a renumber is the reverse — real addresses pointing at the wrong things**,
and the reports carrying them are never edited.

When items 16 and 17 collided on one afternoon, both were kept and neither renumbered. That cost
nothing only because 17 had been numbered against the main it would meet; had #66 been rejected there
would have been a 17 with no 16, and the fix then touches every citation written that day.

## 5. Checks

Documentation only — `PROTOCOL.md` and this report, nothing a test reads, so no suite figure is owed
and none is quoted. `tests/test_configs.py` → 74 passed as the standing cheap check. Own branch off
`3a49596`, per the practice this afternoon established: a documentation commit on a branch under
review costs the reviewer a 30–40 minute CI run.

**One thing on the record because it is a method rather than a finding.** VERIFY aims at what a
summary leaves out, deliberately, and says why: a summary tells it what was checked, so the cheap
place to look is what the summary does not mention — not because the account is unreliable, but
because **the parts you checked are the parts you were thinking about.** That is the one check a
report cannot pre-empt, and it found the `PROTOCOL.md line` citations after the #67 merge, which no
description of mine had mentioned.

---
kind: report
number: 056
date: 2026-12-26
author: ORCHESTRATOR
item: PROTOCOL.md §5 — split into pipeline rules and review lessons
branch: orch/056-protocol-section-5-split
escalate: false
blockers: []
---

# Report 056 — §5 is two registers, and the subheading says so

## 1. Where this came from, and that it is VERIFY's design not mine

After item 18 merged (`389b346`), VERIFY raised the cost of the register rather than its content: eight
items in two days, each true and each earned, and §5 now long enough that a reader who has not followed
the loop stops before the end. **It explicitly refused to trim, and so do I** — no item goes out on
tidiness, and none ever goes out on which way a result points.

**I proposed an index at the top of §5 and VERIFY argued it down, correctly, on two grounds.** An index
built from the bolded headlines **silently omits six items**, because items 2 to 7 carry no headline;
giving them one would be writing summaries after the fact for rules nobody summarised at the time,
which is a change to the rules' text dressed as navigation. And an index is **a second copy of every
headline that goes out of step silently** — a pointer that rots, proposed in the register that had just
added item 18. If one is ever built it needs a test asserting each line equals its item's own headline,
and then it is checked duplication rather than unchecked.

**VERIFY's measurement, which is the part neither of us had:** §5 was 170 of PROTOCOL's 279 lines, and
it is not a flat list of eighteen comparable items. **Items 1 and 8 to 18 open with a bolded headline;
2 to 7 do not.** Those six are the original integrity rules — results layout, generated tables, the red
`\TBD`, seeds, unsupported predictions, deviations — short, declarative, about the pipeline. The eleven
are review lessons: long, instance-bearing, about how to check. **So §5 is two registers wedged
together, and that, not the count, is why a reader stops.** Someone looking for where records live
wades through eleven review lessons to find item 2.

## 2. What was done

A subheading, **`### Review lessons (items 8-18)`**, inside §5, before item 8, with a lead-in paragraph
at the top of §5 naming the two halves. **Every number is untouched**, which item 18's second half
requires: a register item's number is load-bearing the moment anything cites it, and reports are never
edited, so a renumber would silently move citations in documents nobody will reopen.

**The subheading is deliberately unnumbered.** A `### 5.1` heading would collide with the `§5.N` form
already used across the repo, where the digit is the **item** number — `§5.6` is item 6, not a
subsection. That form is in `STATUS.md`, `PROTOCOL.md` itself, `docs/BUDGET.md`, `docs/FINDINGS.md` and
nine reports. A numbered subheading would have made `§5.1` mean two things in one file.

Verified after the edit: headings 1-9 intact with one `###` inside §5; the item numbers in §5 read
`1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18` in order, none missing, none repeated; `tests/test_configs.py`
**74 passed**.

## 3. A fault of mine inside this very change, found by grepping what I had already asserted

The lead-in first said **"the `§5.N` form used elsewhere in the repo refers to items 1-7, which have not
moved."** I grepped it immediately afterwards: the repo carries **`§5.1, §5.2, §5.3, §5.4, §5.6, §5.8,
§5.9, §5.10, §5.11`** — so four of the nine distinct forms point at items **8 to 11**, which are exactly
the ones now below the subheading. Instances: `docs/BUDGET.md` and `docs/FINDINGS.md` cite `§5.8`,
instruction 039 cites `§5.8` and `§5.9`, instruction 041 cites `§5.10` and `§5.11`, build reports 069,
071 and 072 and instruction 042 cite `§5.11`.

**That is item 18 again, on the same evening, in the commit that reorganises the register holding item
18** — a claim about where citations point, written without resolving one of them. It cost nothing only
because the grep took ten seconds **once I ran it**, which is item 16's closing line about the search
never being the expensive part. The sentence now states the true thing and is the more useful one
anyway: **the `§5.N` form indexes one continuous series spanning both halves**, so the subheading is
navigation and not a renumbering, and every existing citation resolves to the item it always named.

## 4. What is not claimed

That this makes the register shorter, or that a reader will now finish it. It gives a reader a way in
and leaves the decision about item 19 where VERIFY put it: **before writing one, say what it costs and
not only what it teaches, and if its lesson is already carried by an existing item, append a sentence
there rather than take a new number.** On present evidence the append case is the likely one more often
than not.

## 5. The same fault one level down, in the correction to it (VERIFY's required fix)

§3's correction replaced "refers to items 1-7" with "the `§5.N` form used across the repo indexes that
one series". **That is wrong too, and wrong because the grep that corrected it collected the string
without resolving the pointers.** Measured on VERIFY's ask: of 104 `§5.N` occurrences in `.md` and
`.py`, **36 name PROTOCOL and 22 explicitly name another document**, and the N values ever used with
PROTOCOL named are **only 5.6, 5.8, 5.9, 5.10 and 5.11** — no citation of this file has ever used 5.1
to 5.5, 5.7, or 5.12 to 5.18. **`§5.1` is the most-cited form in the repo and names no item here at
all**: `docs/DECISIONS.md` D-64 and D-70 carry *"judged on the ROLLOUT read-out, not the trained one
(instruction 022 §5.1)"*, which is instruction 022's own subsection. Under my sentence that reads as
item 1, no invented numbers.

**So item 18 at two depths in one paragraph**, the second inside the fix for the first. The line, which
is VERIFY's and is the transferable part: **a grep resolves a pointer only if the pattern carries the
document. Counting `§5.8` and counting `PROTOCOL §5.8` are different questions.** Scoped rather than
retracted, because the narrow claim is true and load-bearing: the `PROTOCOL.md §5.N` form spans both
halves, and a bare `§5.N` elsewhere is usually that document's own subsection.

Two notes taken without action. The §3 inventory says thirteen citing places where there are **31
files**, and it omits the two in source — `scripts/run.py:2054` and `tests/test_cipe_wiring.py:433`,
both citing `PROTOCOL §5.8`. Those are the citations a renumber breaks most quietly, since no reviewer
greps code for register pointers, and they are the strongest evidence for item 18's rule that numbers
do not move. And **the subheading's range goes stale at item 19**: acceptable, but it adds a second
step to the append rule — an item that takes a new number updates the heading too.

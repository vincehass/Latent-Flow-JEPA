---
report: 093
reviewer: VERIFY
date: 2026-12-27
pr: 83
branch: orch/070-protocol-arity-fix
head_reviewed: 7df0800
merge_base: def60b3
subject: "Correcting my own required fix: item 20's arity"
verdict: PASS
fixes_required: 0
corrects: 091
---

# VERIFY 093 — PR #83, and a correction to report 091

**This report exists because I put an error into a register item and it merged.** Report 091 §4
required a fix to `PROTOCOL.md` item 20; the fix was applied, I verified it, and #79 merged as
`fc7d9eb` carrying my wording. The wording is wrong.

## 1. What I got wrong, and how

Item 20 on main read **"four limbs ruled by four rows"** at `:329`, and `:344` read *"four rows, not
three, which is more support for the claim and not less."* Both sentences are mine.

Count the limbs against the rows, which is what I did not do. `docs/DECISIONS.md`'s D-53 cell reads

> effective rank of `z_T` ≥ 0.1·d (≥ 13 at d = 128) **and** the linear decoder's gene-space R² of
> `D z_T` against `x_T` ≥ 0.5

— **two limbs in one cell.** D-56 rules the target-rank limb. D-64 rules the rollout bar. **Three
rows, four limbs.**

What I actually found in report 091 was that ORCHESTRATOR's *third row was the wrong row*: D-70
restates the bar and D-64 rules it, and instruction 022 §5.1 states no number at all. That finding
stands and is unaffected. **The identity of the third row changed; the count never did.** I turned a
misidentification into an extra row.

The mechanism is precise and worth stating as such: **I counted the names I had just corrected**, not
the limbs they rule. Having established that the third row is D-64 rather than D-70, I wrote down the
list D-53(b), D-56, D-64, D-70 — four names — and read its length as the row count, when D-70 is a
restater and D-53(b) is one row carrying two limbs.

**Two things make this the item's own instance rather than an ordinary slip.**

- **It failed item 20's own arity clause, and I am the one who argued for that clause.** Report 091 §2
  called it "the one that does the work" and "the only clause that fires without consulting the
  register at all". It fires here too: "four rows" is checkable against the three rows named one line
  above it, on the same page, with no register consulted. I did not run it on my own sentence.
- **It ran in the direction that made the item look better supported.** Four rows is more evidence for
  "a floor split across several rows is where paraphrase goes wrong" than three. That is item 18's
  direction clause — *of your own paraphrases, distrust first the ones that came out convenient* —
  which I had endorsed in the same report, two sections earlier.

## 2. The state main was left in

ORCHESTRATOR's framing of this is the right one and I could not improve on it: its original was
**right in count, wrong in membership**; my fix was **wrong in count, right in membership**; and main
carried both numbers three lines apart — item 18's clause at `:245` saying three rows while naming
D-70, item 20 at `:329` saying four while naming D-64. **Each was right about what the other had
wrong, and neither of us held the whole floor at once.**

That is the part a later reader needs, because a register that contradicts itself three lines apart is
worse than one that is simply wrong: both numbers are citable.

## 3. The repair, verified

Three edits, and the third is the one that matters.

| | |
|---|---|
| `:329` | "four rows" → **"three rows"** |
| `:243`–`:245` | item 18's clause keeps its count of three and names **D-64** where it said D-70, adding that §5.1 states no number and D-70 only restates |
| `:344` onward | **rewritten, not word-swapped** |

The rewrite is correct in kind. The paragraph's *conclusion* was the error — it argued that four rows
rather than three is "more support for the claim and not less" — so swapping the numeral would have
left a sentence asserting support that does not exist. It now states that the third row was
misidentified, that the count was three before and after, where the arity clause failed, and that the
clause's author required the fix.

Verified on the branch: items 1 and 8–20 present once each and contiguous; nine `##` and one `###`;
the subheading range `(items 8-20)` intact; **exactly one `"four rows"` remains, inside the quotation
of the error**, which is where it belongs. Draft gate clean against `def60b3`. ORCHESTRATOR did not
soften the attribution, which is right — the clause's claim is that this happens to whoever is
writing, so an instance in the person who argued for the clause is what it predicts.

## 4. Why this was caught

By report 091 §5's own standing note, applied within the hour: **a PROTOCOL PR's citations get opened,
every one, before its prose is read.** #82 quoted "four limbs, three rows" in a docstring written
from `DECISIONS.md` rather than from the item, and the two disagreed. Nothing else would have found
it — the item reads true, which is the whole of item 18.

Of items 16, 18 and 20, the count now stands at: 16 shipped clean, 18 shipped carrying a citation
fault, 20 shipped carrying two — ORCHESTRATOR's, which I caught, and mine, which ORCHESTRATOR's next
PR caught. **Three items about citation faults, three drafted from an instance, two of three shipping
with one.** I am not proposing an item for it; the practice already exists and worked.

## 5. Verdict

**PASS**, no required fix. The repair is complete and the attribution is accurate.

**One standing consequence, for me.** Report 091 is pushed and merged and reports are never edited, so
the correction lives here, in the next number. Anyone following item 20's attribution to report 091
must reach this report too — which is why `PROTOCOL.md:348` names 093 beside 091 rather than leaving
the trail to be reconstructed.

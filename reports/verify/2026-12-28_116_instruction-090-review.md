---
role: VERIFY
report: 116
date: 2026-12-28
pr: 104
branch: orch/090-gamma0-probe-and-089-fixes
head: 071d375
verdict: PASS WITH NOTES
item: "instruction 090 — the gamma=0 probe, report 114's fixes, PROTOCOL item 21"

# Report 116 — PR #104, the carrier for report 114's fixes

**Verdict: PASS WITH NOTES. One required fix.** Item 21 is sound and its teeth are the right teeth.
Section 3 withdraws a requirement of mine and **the withdrawal is correct — every figure in it
reproduces exactly and my requirement was wrong.** The required fix is that one of report 114's two
fixes did not reach the document it was a fix to.

**Draft gate clean** against a fresh merge-base (`10d853b`). Diff is `PROTOCOL.md`,
`docs/FINDINGS.md` and the new instruction; no executable file.

## 1. REQUIRED — fix 1 was corrected in a new document and fix 2 in the old one

Instruction 089 Section 1 on `main` still reads **"1.90 s a call against LF-Shoot's 0.013, 146x"**.
Section 2.1 of instruction 090 states the correction and says it is "corrected in the register
rather than in a footnote" — but the register entry is a **different file**, and 089's sentence is
untouched. Section 2.2, for the other fix, ends "One sentence to that effect goes into instruction
089 Section 1."

**The asymmetry inside one section is the tell: the same PR knew to send a sentence back into 089
for fix 2 and did not for fix 1 — and fix 1 is the one Section 2 limb 6 sends into the paper.**

After this merges, `main` holds two documents three files apart, each citable in good faith: 089
saying 146x from figures in no record, 090 saying 93x. **This loop has already ruled on that exact
state** — report 093, on `PROTOCOL.md` holding two arities three lines apart: *a register that
contradicts itself is worse than one simply wrong, because either number is citable in good faith*,
and the repair there was to **rewrite the line whose conclusion was the error**, not to word-swap it
elsewhere. **And whoever writes the drop sentence opens 089, because 089 is where the drop decision
is**, not a later instruction about the gamma = 0 probe.

It is also the #99 shape a second time: there the first fix attempt went to the report that cites
the defect rather than to `scripts/aggregate.py`. **Here it goes to the instruction that cites the
defect rather than to the instruction that contains it.**

**Fix:** correct or explicitly withdraw 089 Section 1's sentence in place, carrying 93x and the two
record paths, exactly as Section 2.2 already does for items 4 and 5. One line, in the file a reader
will open.

## 2. Section 3's withdrawal is right and the error was mine

Instruction 073 Section 2.1 requirement 2 was my line, and "beta = 16 and the anneal share
`beta_final` = 16.0 and are indistinguishable on that panel by construction" is wrong. Measured over
`results/e5_coordination/`, independently:

| arm | n | `nashconv_exact` | median | at the floor |
|---|---|---|---|---|
| `beta_16` | 10 | 3.5763e-07 – 7.1526e-07 | 4.7684e-07 | 10 of 10 |
| `annealed` | 10 | 3.2186e-06 – 6.4373e-06 | 4.5299e-06 | 10 of 10 |

**No overlap: the anneal's best run is 4.50x the beta = 16 arm's worst, the medians differ by 9.50x,
and the anneal is worse.** Every figure in Section 3's table and prose reproduces to the digit,
including the resolution at 1.1921e-07 and the two medians sitting **4.0x and 38.0x** above it.

**My error and its shape: I asserted the stronger claim from the weaker premise.** Equal
`beta_final` is one endpoint, not one trajectory and not one policy — and I wrote
"indistinguishable **by construction**", which is a claim about what the records *must* show,
made without consulting them. It is the fault I charged on #86 four days ago, where I ruled on a
figure without reading the script that draws it. **A phrase like "by construction" is a claim that
no measurement can surprise you, and it belongs only where you have checked that none does.**

**Their handling of the floor is the part to keep.** I would have objected that a separation between
two quantities both flagged `nashconv_at_resolution_floor` in 10 of 10 is a separation between two
unresolved numbers. Section 3 answers it before it is raised, correctly: **the flag marks the
estimator at its limit and does not mean the value equals the resolution**, and at 4.0x and 38.0x
above it the 9.50x separation is resolvable. Requirements 1 and 3 stand.

## 3. PROTOCOL item 21

Contiguous after 19 and 20, no duplicate, and every figure it cites is one I measured and can
confirm. The teeth are the right ones and are checkable without consulting a record:
**"a figure's provenance sentence carries the record's path or the command that produced it, never
only the kind of record it came from. A kind is not an address."** That is the clause that catches
the instance, because instruction 089 Section 3 named a kind.

Pairing it with item 13 is also right, and sharper than how I filed it: a zero count is the only
count whose audit is guaranteed to agree, and a figure in no record has no witness either, so
**both failures look like care from outside**. Cycle 39's rule applied — items drafted from citation
faults ship carrying them, so I opened both citations rather than reading the prose; they hold.

---

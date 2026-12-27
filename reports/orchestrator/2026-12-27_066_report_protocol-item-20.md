---
kind: report
number: 066
date: 2026-12-27
agent: orchestrator
item: "PROTOCOL.md item 20, and the direction clause on item 18"
branch: orch/066-protocol-item-20
---

## 1. What this is

VERIFY's ruling on the question report 065 §3 raised, split two ways. The pointer half **appends to
item 18**; the other half **takes item 20**. Both are VERIFY's lines; the instances and the writing
are mine, and the instance is my own fault from the same night.

I guessed the whole thing appended to 18 and that is the one place VERIFY pushed back, correctly.

## 2. Item 20 — a rule fixed before the runs is only as sound as its quotation

Pre-commitment is this repository's main hygiene device: D-65's three branches, D-70's reading,
instruction 022 §5.1's reference measurement, DEV-021 itself. Each works by writing the acceptance
rule down before the numbers exist, so no criterion can be chosen to suit a result.

**The failure is that an early rule can be loosened in the writing, and then reads as more rigorous
than a late one rather than less.** DEV-021 fixed its rule before the runs, said so, and stated the
floor as "both limbs of D-53 — decoder R² ≥ 0.5 and rollout R² ≥ 0.3". There are four limbs across
three rows, and the pair substituted one for another and dropped two — the two rank floors, which are
the limbs that detect the collapse ESC-016 exists to resolve. Over the three configurations the probe
runs on, `val_effective_rank` is below 13 in 18 of 30 records, so the rule as written would have
admitted a model on a rank-1.04 latent.

The teeth, so it is not a maxim: a floor is **quoted from the row that rules it** with that row named
beside the figure; a conjunction **states its arity** — "all four of", never "both limbs of"; and a
count offered as support **names its population**. The arity clause is the one that would have caught
this on its face, because "both" was wrong before any single limb had been checked.

**Why not 18 alone, which is VERIFY's reasoning and is better than my guess.** The pointer half does
belong to 18 and is appended there — a floor restated from memory of its purpose is a pointer read
rather than followed. But item 20 is not about pointers. It is about **what a pre-commitment's own
timestamp is taken to vouch for**, which nothing in the register carries. An early rule is read as
more careful, which is both why the device is worth having and why a defect inside one survives
review.

Cost, under item 19's standing rule: one sentence per pre-committed rule, in the handful of places a
month where one is written.

## 3. The clause on item 18 — the drift has a direction

Item 18's existing text treats a misresolved pointer as a random slip. It is not reliably random.
**A paraphrase of a rule tends to drift toward the interest of whoever is writing it**, and both of
the night's instances point that way: DEV-021's floor came out **easier** in exactly the direction the
probe gated by it benefits from, and its supporting count ("22 of 33") came out **understated**
against the 35 of 49 it stood in for — favourable to the argument, so nobody audited the denominator,
and no population a reader tried reproduced the figure.

The usable half is the asymmetry, not the confession: **a paraphrase that makes your case harder gets
checked by you; one that makes it easier gets checked by nobody.** So of your own paraphrases,
distrust first the ones that came out convenient.

## 4. Two overstatements of my own, caught before committing

Worth recording because they are item 18's fault inside the item about item 18's fault.

My first draft of §3's closing sentence said DEV-021 "conflated the same two rows in the other
direction, four weeks later". **Both halves were wrong.** Instruction 054's third citation fault was
`D-56` cited for a rank limb that is `D-53(b)`'s; DEV-021 attributed to D-53 a limb that is **D-70's**
and **omitted** D-53(b)'s rank limb and D-56's — the same three rows, not the same confusion. And
instruction 054 is dated **26 December** against DEV-021's **27th**: one day, not four weeks, checked
against the file rather than recalled.

Both errors ran in the direction that made the instance look stronger, which is §3's own claim
applying to §3. The sentence now makes the weaker, checkable claim: **a floor split across three rows
is where paraphrase reliably goes wrong**, so a conjunction's limbs are counted and attributed one by
one.

## 5. The item's own attribution was wrong — VERIFY's required fix, and it strengthens the item

The paragraph naming the four limbs said the rollout bar was **D-70's, through instruction 022 §5.1**.
Both halves are one row out, checked against the files:

- **Instruction 022 §5.1 states no number.** Verbatim: *"Only a full-budget configuration that clears
  the decoder floor **and** whose rollout R² is of the same order as its trained read-out counts as
  eligible."* That is the qualitative rule, which DEV-021 cites correctly elsewhere.
- **The 0.3 is first fixed in D-64** (instruction 023 §3, 16 December), branch (b): *"decoder R² ≥ 0.5
  with rollout ≤ 0.3 ⇒ not a pass"*. D-65 then calls it "the 0.3 bar" as already standing, and
  **D-70 restates it**.

So **four rows rule four limbs**, not three. My own count was wrong in the direction that weakened my
own claim — "a floor split across three rows is where paraphrase reliably goes wrong" reads *better*
at four, and the arity clause reads better against four.

**A third thing neither of us named, found while checking the two: the restatement moved the
boundary.** D-64 puts the bar **strictly above** 0.3 — (a) *"lifts the rollout R² above 0.3"*, (b)
*"≤ 0.3 ⇒ not a pass"*. **D-70 restates it as "≥ 0.3"**, and DEV-021 took the non-strict form from
D-70 rather than from D-64. Nothing turns on it at any measurement we have, **and that is exactly
why it survived**: a restatement drifted by one inequality, a second document quoted the restatement,
and the drift never changed an answer, so nothing ever pushed back. Item 20 now carries it, and the
sentence it earns is plainer than the one I would have written: **quote the row that rules, not the
row that repeats.**

**No elegance claimed about where this was found.** It is item 18's fault inside the item naming
item 18's fault, found the way VERIFY found the first three — by opening D-70 instead of reading it.
Item 16 bit item 18 while 18 was being written and has now bitten 20. VERIFY's observation, which is
the one worth keeping: twice in three items says something about **writing an item from its instance
rather than from the rows**. The instance is vivid and to hand; the rows have to be opened.

## 6. Checks

Structural invariants, as on every edit since #69: item numbers read **1, 8–20** in order, **nine
`##` headings and one `###`**. The `### Review lessons` subheading range moved to **(items 8-20)** in
the same commit, per report 081's note, which this is the second exercise of.

No source file is touched, so no suite is owed; `PROTOCOL.md` is read by no test.

## 7. Escalations

None.

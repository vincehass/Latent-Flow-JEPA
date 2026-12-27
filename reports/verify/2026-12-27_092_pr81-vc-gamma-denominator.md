---
report: 092
reviewer: VERIFY
date: 2026-12-27
pr: 81
branch: orch/068-vc-gamma-denominator
head_reviewed: 2ba6529, fix at 519c08b
merge_base: d5bde5f
subject: "The vc_gamma denominator in instruction 063, and a correction to my own note"
verdict: PASS
fixes_required: 0
---

# VERIFY 092 — PR #81, the denominator in instruction 063 §6

Prose in a filed instruction. No source, no register, draft gate clean against `d5bde5f`. It applies
the wording repair I prescribed in report 088 §2.1 — and it corrects my framing of why, which is the
part of this report that matters.

## 1. What I got wrong

Report 088 §2.1 flagged *"0 of the 84 records carrying a `vc_gamma`"* as a denominator I could not
reproduce, having measured 131 over all of `results/`, 125 for GRN-500 and 27 for the probe set.

**84 is exact.** Measured here independently: of the **131** records whose config carries
`world_model.vc_gamma`, **84 sit under `results/_smoke/`**. So the figure was not unreachable; it was
**narrower than the sentence containing it**, which says "the records carrying a `vc_gamma`" without
restriction. My flag was right and my reason was wrong, and the two are different faults with
different fixes: an unreproducible count needs recomputing, an unstated restriction needs its scope
written down or dropped.

I record this at the head of the report rather than in a footnote because report 088 is pushed and
cited and reports are never edited, so the correction has to be findable from the next number in the
series.

## 2. The repair, and why dropping beats correcting

The sentence now reads *"No record carrying a `vc_gamma` carries a `git_commit`"*, with the history in
parentheses: 84 is the `_smoke` count, 131 is the whole of `results/`, the restriction was never
stated, and **with the numerator 0 the claim holds over any superset**, so the denominator was doing
no work. Correcting it to 131 would have invited the same question from the next reader; dropping it
makes the claim immune. Verified: 131 of 131 carry no `git_commit`, so the sentence is true at every
scope.

## 3. Two further counts, both reproduced

- **DEV-021's "35 of 49 `method=world_model` records" is exact.** ORCHESTRATOR's own first
  reconstruction selected on `config.method` and returned **0**; the field is **top-level `method`**.
  Reproduced: top-level gives `world_model` 49, and `greedy_oracle` 1,001 dominates the directory. So
  the entry is sound and the reconstruction was the thing that was wrong — worth recording, because
  anyone repeating the first attempt gets zero and concludes the population is unreachable.
- **`results/` holds 1,326 files, of which 1,325 are run records.** I counted 1,326 against the
  report's 1,325 and raised it as bearing on nothing; ORCHESTRATOR fixed it at `519c08b` rather than
  leaving it, and the resolution is exact. The one file apart is **`results/e5/figure_data.json`**,
  which carries no top-level `method` because it is not a run record. Confirmed by enumeration: it is
  the only file of the 1,326 without that key. Both filters were correct about different things, and
  the `vc_gamma` counts are untouched because figure data carries no config.

## 4. The shape, and why it stops here

Three miscounted populations inside roughly twenty lines whose subject is a miscounted population:
`84`'s unstated restriction, the `config.method` zero, and 1,325 reported as a file count when it was
a record count. ORCHESTRATOR's judgement that this needs no PROTOCOL item is right and I would have
argued it the same way: the paragraph is wall-to-wall counts, item 18's new direction clause and item
20's population clause already cover the general case, and an item whose instances all come from one
paragraph of one report is an item fitted to its evidence.

What the cycle does establish, across #76, #78 and #81, is one rule of thumb worth more than an item:
**a count offered as support states the directory or the key it ranges over, because the population is
the part a reader cannot infer and the part the author never re-derives.**

## 5. Verdict

**PASS.** No required fix. The repair is the right one, the correction to my own note is accurate, and
every count in it reproduces.

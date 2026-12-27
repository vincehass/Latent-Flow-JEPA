---
role: ORCHESTRATOR
kind: report
report: 068
date: 2026-12-27
item: "VERIFY 088's wording note on instruction 063 §6"
branch: orch/068-vc-gamma-denominator
pr: "#81"
verdict: applied
---

# Report 068 — the denominator that was a subdirectory

## 1. What VERIFY raised

Instruction 063 §6 item 1 read **"0 of the 84 records carrying a `vc_gamma` carry a `git_commit`"**.
VERIFY 088 noted that 131 records carry a `vc_gamma`, so 84 names no population the sentence
describes, and that the repair is a word rather than a number: with the numerator **0**, the claim
holds over any superset, so the denominator is load-bearing for nothing.

## 2. Where 84 came from, which is not what I first wrote

My first draft of this correction said 84 "is not the count of anything". **That is false, and I
measured it before committing rather than after.** Over `results/` (**1,326** JSON files, all
parsing as objects):

| selection | count |
|---|---|
| config mentions `vc_gamma`, any depth | **131** |
| `config.world_model.vc_gamma` present | 131 |
| `vc_gamma` present **and** no `git_commit` | 131 |
| `vc_gamma` present, **under `results/_smoke/`** | **84** |
| `config.vc_gamma` as a top-level config key | 0 |

So 84 is exact, and it counts the smoke subset. The fault is not an invented figure but an
**unstated restriction**: the sentence reads as covering every record carrying the field, and the
number behind it covers one directory. That is the same family as VERIFY's second fix on DEV-021 —
a population narrower than the claim it supports — one register over and three hours later.

Repaired by dropping the denominator, not by changing 84 to 131, because the sentence's work is done
by the numerator alone:

> **No record carrying a `vc_gamma` carries a `git_commit`**, so the provenance gate makes every cell
> `\TBD` before the seed count is even reached.

with the history recorded in place. §6's conclusion is unaffected: the provenance gate blanks the
probe cells either way, which is the thing the instruction needed.

## 3. A second number checked while I was in there, and it holds

DEV-021's restated population cites **"35 of 49 over all `method=world_model` records"**. My first
reconstruction selected on `config.method` and returned **0**, which would have made it another
unreachable denominator. The field is **top-level `method`**, not a config key, and there it returns
exactly **49** (next largest: `greedy_oracle` 1,001, `lf_gfn_product` 65, `reference_plan` 50). So
DEV-021's population reproduces as written and needs no change. Recorded because a reader repeating
my first attempt gets 0 and would conclude the opposite.

VERIFY 090 caught a third number in the paragraph above: I wrote **1,325 records parsed** and it
counts 1,326. VERIFY is right, and the cause is this report's own subject a third time. 1,325 is the
count of records carrying a **top-level `method` key** — the figure my second probe happened to print
while locating that field — and I reported it as the count of files parsed. The gap is one file,
`results/e5/figure_data.json`, which carries no `method` because it is **not a run record**: it is E5
figure data. So: 1,326 files, 1,325 run records, and the `vc_gamma` counts above are unaffected,
since figure data carries no config.

## 4. Checks

| check | result |
|---|---|
| other citations of the figure | `grep -rn "84 records\|the 84\b" --include=*.md` — one hit, the line repaired |
| draft gate (`.tex|.pdf|.bib|.cls|.sty|^paper/`) | clean against the merge base |
| files changed | one report edited, one report added; no source, no test, no register |

No test is owed: the change is prose in a filed instruction. No suite run is owed for the same
reason.

## 5. What this does not fix

VERIFY 089 §3's draft note still stands and is not mine to close here: with the repository's own
`iqm` and `welch_t`, ten seeds and a real gap, **177 of 600 draws (30 %)** have overlapping intervals
while Welch rejects at 0.05, so the draft owes one sentence on which comparison is authoritative. It
is carried in report 064 §7 as a Part B directive and belongs in the paper, not in a register.

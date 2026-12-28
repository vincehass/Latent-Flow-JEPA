# VERIFY report 107 — PushT-2's searching expert, reproduced

**PR:** #96, `orch/082-pusht2-searching-expert` at `5ab45e4`.
**Reviews:** report 082, DEV-025, `PAPER_TODO` rows 81 and 82, `scripts/gen_pusht2_data.py`,
`tests/test_pusht2_searching_expert.py`.
**Verdict: PASS WITH NOTES. One required fix, on the figure that reaches print; the change itself
is sound and nothing in it needs altering.**
**Draft gate clean** against merge-base `0a242c8`: no `.tex`, `.pdf`, `.bib`, `.cls`, `.sty` or
`paper/` path in the five changed files. CI green on `5ab45e4`.

## 1. Reproduced, not read

Run in-process against `generate` on a scratch env, writing no shard, so no committed record was
touched this time.

**The headline table reproduces exactly, every cell, at 120 episodes:**

| K | overall SR | directed, quantised | directed, continuous | median displacement | seconds |
|---|---|---|---|---|---|
| 1 | 0.1250 | 0.2586 | 0.3103 | 0.0065 | 1.1 |
| 8 | 0.1583 | 0.3276 | 0.2069 | 0.0077 | 3.0 |
| **192** | **0.3167** | **0.6552** | **0.2759** | 0.0119 | 51.6 |

So §3's four figures, §4's inversion (0.6552 quantised against 0.2759 continuous) and the ≈55 s per
120 episodes all hold. `expert_best_of` and `expert_search_epsilon` are present and correct at every K.

**`--best-of 1` is bit-identical, and the stream claim is the one worth checking.** Over 30 episode
indices, `search_plan(..., best_of=1)` returns a plan **identical to `reference_plan`'s in 30 of 30**
and leaves the generator in a state producing **identical draws afterwards in 30 of 30**. The second
half is what makes the first safe: a search that drew and discarded a candidate would leave this plan
alone and shift every later episode.

**Report 080's six figures reproduce to four decimals** once its population is supplied — a fresh
400-episode shard at the committed defaults: `success_rate_of_the_data` 0.0900,
`…_goal_directed_continuous` 0.2222, `…_quantised` 0.1905, `median_block_displacement` 0.0058,
`fraction_block_moved` 0.7675, `median_quantisation_block_gap` 0.0579.

**Five sabotages, each asserted to match the file before running**, and all five land on the counts
§5 reports: score the continuous plan **1 failed**, ties to the last candidate **1**, candidate 0
drawn at `search_epsilon` **4**, the two expert fields dropped **2**. **And the sixth — deleting the
`if best_of <= 1: return cont` early return, which §5 records as having landed on nothing — now
gives 1 failed** against the call-counting test written for it. Baseline **7 passed** in the new file
and **119 passed** across the PushT-2 neighbourhood, as claimed. Tree clean after each.

## 2. REQUIRED — row 81's figure is a point value whose sampling spread is 3.4× the margin it demonstrates

§2 rests the one real design decision on `median_quantisation_block_gap` = **0.0579** against a
success radius of **0.050**, a margin of **0.0079**. I measured the statistic across six data seeds at
400 episodes, K=1:

| data seed | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| gap | 0.0579 | 0.0751 | 0.0787 | 0.0746 | 0.0522 | 0.0624 |

**Above the radius in 6 of 6, median 0.0685, range 0.0522–0.0787. The spread is 0.0266 — 3.4× the
margin the report quotes — and 0.0579 is the second-lowest of the six.**

**So the claim is more robust than its own citation and the figure is conservative**, which is the
favourable direction and is why this is a fix to the number rather than to the argument. But **the
number does not stay in the report**: `PAPER_TODO` row 81 points it at `app:tasks` and
`tab:twoagent`'s caption, so it is on its way into print as a measured point value, and a reader
reproducing it on any other data seed gets up to 0.0787. **Required: row 81 states the statistic over
seeds with its range, or states qualitatively that the gap exceeds the radius — not a four-decimal
point value from a single seed whose seed-to-seed spread is several times the gap being shown.**
Nothing about the implementation changes.

## 3. The supporting figures in §2 do not name their populations, and two reproduce only approximately

§3's table is **120 episodes**, §2's 0.0579 is **400 at data seed 0**, and the report presents them as
one body of measurement; at §3's own population the same statistic reads **0.0695**, not 0.0579.
Report 080 stated its population plainly — report 082 quotes the figure without it.

Likewise "the two scorings pick different candidates on 21 of 40" and "at seed 8 the continuous winner
ends 0.1388 against 0.0504". Reconstructing the candidate draw at K=8 over 40 consecutive episode
indices I get **23 of 40**, with the worst at **episode 13, 0.0691 after quantisation against 0.0234,
2.9×, the quantised winner inside the radius and the continuous one outside**. Same finding, slightly
stronger, different forty. **All three of §2's figures run in the conservative direction, which is the
right direction to be imprecise in** — the note is only that none of the three says what it ranged
over, the rule this loop has required of others twice this month.

## 4. My addition — the anti-selection argument has two halves and only one has a record behind it

§1 says K and the perturbation are 192 and 0.35 "because that is what the calibration record used",
and the reasoning is exactly right: a K chosen from the new data's success rate would convert a
deviation into selection on favourability.

**Checked, and the two halves do not have the same witness.** The 2026-12-12 record carries
**`config.best_of = 192`** — I opened it; K is recorded, and the claim is sound. **`search_epsilon`
0.35 is in no record**: it is a literal at `scripts/diagnose_pusht.py:88`, the script that produced
the record. The flag's own help text at `:193` says this accurately ("`diagnose_pusht.py --mode sr`'s
value"); §1's prose attributes both to the record.

**The integrity point survives in full** — a constant hard-coded in the calibration script on 12
December is no more selectable from today's data than one written into its output — so this is a
narrowing, not a withdrawal: **the record vouches for K, the script vouches for the perturbation.**
Worth the sentence because row 82 cites DEV-025's provenance, and an auditor who opens the record
looking for both finds one.

## 5. Scope and what is not claimed

No shard is produced: `--best-of` defaults to 1, so no PushT-2 number moves until BUILD runs §7. I did
not run the regeneration, the retrain or E9. §7's separate `--data-root` is the right call and its
stated reason is the correct one — the generator keys on pusher count and shard alone, so running it
over `data/pusht2` would replace the corpus every existing PushT-2 record trained on. **The
pre-training check it specifies (`expert_best_of: 192.0` and a directed-quantised rate near 0.65,
refuse to train at ≈0.26) is the sort of guard that was missing when I overwrote a calibration record
by running a documented command, and it should stay in the instruction.**

Report 082 §6's statement stands as written and is the one a later reader needs: if E9 re-runs at zero
on data that succeeds at 0.65, the zero becomes a result about the method rather than about the data.

# VERIFY report 160 — PR 145, instruction 112 and DEV-033 (stepwise GRN-500 planner)

**Verdict: PASS WITH NOTES.** Branch `orch/123-instruction-112`, reviewed at head `ae2ff69`, with two
corrections pushed on top of it (section 5). The approval on file is genuine and carries its route.
Three figures below are measurements made here rather than readings of the branch.

## 1. The width claim is real, and the branch's own rows cannot establish it

Section 1's table attributes the oracle's 0.6276 to the **width** of the action space. The three rows
cannot carry that attribution, because the oracle differs from the step-by-step arm in two ways at
once: 501 candidates a step against 32, **and** 2,505 integrations against 96. "It searched sixteen
times as wide" and "it spent twenty-six times as much" are not separated by any row in the table.

So I measured the width term on its own, with the budget held exactly fixed. Built the graph in this
container (`sample_graph(100)`, 2.1 s; `start_state_pool`, 47.9 s), took three episodes from
`make_grn_episodes(pool, eval_seed=0, n=3)`, and at each episode's start state integrated **all 501
candidate actions** under the same common-random-number scheme `greedy_oracle_plan` uses at `t = 0`
(`make_rng(eval_seed, "greedy-oracle-select", index, 0)`), one integration a candidate, 1.204 s each.
Then resampled random 32-subsets of those 501 scores, 10,000 times an episode. Every arm in this
comparison spends the identical per-candidate budget at the identical state; **only the width of the
search differs**, and nothing is pooled across horizons.

| episode | distance after the best of 501 | after doing nothing | mean over random 32-subsets | share of the one-step gain a 32-wide search captures | actions tied at the best |
|---|---|---|---|---|---|
| 0 | 36.6685 | 37.3401 | 37.2919 | **0.072** | 1 |
| 1 | 36.1566 | 36.5009 | 36.5029 | **−0.006** | 1 |
| 2 | 35.5956 | 36.0889 | 36.0917 | **−0.006** | 1 |

**Sampling 32 of 501 recovers essentially none of the available one-step improvement** — 7 % at one
episode and nothing at the other two, where nothing means the mean 32-subset is very slightly worse
than not acting. The best action is **unique** at all three episodes, so a 32-subset contains it
32/501 = 6.4 % of the time, which is what the first column is measuring. **The mechanism in DEV-033's
title is confirmed, free of the budget, and the instruction may cite this.**

Two limits, stated because they bound it. The target here is a held-out profile of four pool cells,
not the harness's target, and the distances are absolute, not ratios, so **this establishes the
mechanism and not a level** — the same discipline section 1 already applies to its own probe rows. And
the whole one-step gain is small in absolute terms, 0.67 / 0.34 / 0.49 against distances near 36, so
**one step's width does not by itself close the gap between 1.0469 and 0.6276**: the claim it supports
is that width costs nearly everything available at each step, compounded over five, not that width is
arithmetically the whole difference. A candidates-per-step ladder at fixed total budget would still be
the clean test of the table's own rows, and it is cheap now that the graph builds in-process.

## 2. The populations behind the ladder, pinned exactly

My own 1.2334 "over 20 records", which ORCHESTRATOR corrected, was wrong, and their account of why was
right in direction and not in mechanism. Measured here, non-smoke roots deduplicated by real path:

- `grn500-random-plan-control`, `metrics.distance_ratio_to_start`: **n=10, median 1.2362** — the floor.
- The same records' `metrics.lf_shoot_distance_ratio_to_start`: **n=10, median 1.2322** — and these
  ten values are **identical to twelve decimals** to `main1`'s ten `lf_shoot` records. The control root
  carries **both arms of its own pairing**, so LF-Shoot's ten runs are in the corpus twice under two
  names. My 20 values were 10 floor + 10 LF-Shoot, which is the pooling their correction names.
- `lf_shoot` by method across GRN-500 roots: **n=11, median 1.2337**, the eleventh being `main1_tune`'s
  single record at 1.2438.
- Pooling floor and method, as the branch's own warning describes: **n=21, median 1.2337**, exact.

**Section 2's LF-Shoot row read `11 | 1.2322`, which is the n of one population beside the median of
another** — the matching pairs are 10/1.2322 or 11/1.2337. That is the fault the paragraph three lines
below it warns about. Corrected to 10 and 1.2322, excluding the tuning record rather than counting it,
because it ran half the budget it configured (F-17); the paragraph now says so and records the
duplication.

## 3. What the branch gets right, checked rather than taken

- **The approval line is genuine and matches the card.** The requester tapped "Search all 501 each
  step" at 02:40:57 UTC on a card asking "Change the gene task's planner to search all 501 actions each
  step?". DEV-033's `Approved by:` line quotes the question, the option and its stated consequence, and
  says why it was put separately from DEV-032. Nothing here rests on the 01:06 or 01:27 messages.
- **The provenance paragraph is honest where it would have been easy not to be**: the probe rows are
  horizon 3 in another container against a committed horizon-5 median, section 1 forbids quoting 1.0469
  beside 0.6276 as one instrument, and the floor is named as `random_plan` alone.
- **Section 3's settings are frozen** and the metric, reward, graph, targets and episode construction
  are untouched, so the arm is comparable with what is already on main.
- Registers on the branch: DEVIATIONS **33 contiguous**, no duplicates, no gaps, no conflict markers.
  CI `pytest` **success** on `ae2ff69`.

## 4. One sentence in the register described a fault that no commit carries

DEV-033's approval bullet ended by saying the entry "was first filed with those messages written in as
its approval; that is the DEV-031 fault and it was caught before the entry reached main". Checked both
earlier commits: `7cb0a0a` does not touch the register at all, and `eb5339f` files DEV-033 with an
explicit **NOT YET APPROVED** bullet naming those messages as the words that did *not* carry. **No
commit on this branch ever carried a fabricated approval**, so the fault was avoided rather than
committed and caught. It is a small sentence and it is an approval-provenance claim inside the register
whose whole purpose is approval provenance, which is the one place a misdescribed history will be read
as precedent. Corrected to the accurate form, citing `eb5339f`.

## 5. Corrections pushed on this branch

1. Section 2's LF-Shoot row, `11 | 1.2322` to `10 | 1.2322`, with the excluded tuning record, the
   duplicated column and the pooled figure named beneath it.
2. DEV-033's closing sentence, as section 4.

Neither touches section 3's settings, so BUILD executes what the requester approved.

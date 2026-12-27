---
report: 094
reviewer: VERIFY
date: 2026-12-27
pr: 82
branch: orch/069-rollout-bar-guard
head_reviewed: c5c556f, re-read at e03a49e
merge_base: fc7d9eb
subject: "D-64's rollout bar, executed rather than restated"
verdict: PASS
fixes_required: 0
---

# VERIFY 094 — PR #82, the rollout bar guard

Prompted by a note I sent before the probe runs, which was right about three limbs and wrong about
the fourth. Draft gate clean against `fc7d9eb`. `latentflow/utils/tuning.py`, a new
`tests/test_rollout_bar.py`, and the report.

## 1. The gap, which is wider than the one I named

My note said the eligibility check is a conjunction over four keys in one record and that
`LATENT_FLOOR_KEYS` already makes a record missing any of them ineligible, so a probe record arriving
without `val_decoder_r2_rollout` would be a miss by the register's own rule.

**`LATENT_FLOOR_KEYS` does not contain the rollout read-out.** It is `val_effective_rank`,
`val_decoder_r2`, `val_latent_dim`, `val_target_effective_rank` — D-53(b)'s two limbs, D-56's, and
the dimension the rank floors are taken against, which is the yardstick rather than a limb. Verified
the stronger way: **`latentflow/utils/tuning.py` on main contains no occurrence of the string
"rollout" at all**, and `latent_floor_violations` applies no check to it.

So a probe record could clear everything any code looks at while failing the limb the probe exists to
test — which is what instruction 022 §5.1 forbids in as many words. **The bar's value had never been
executed by anything**: it lives in D-64, is restated by D-70 and D-65, was inherited by DEV-021, and
a register is not executed. That is DEV-021's own lesson landing on the limb the lesson was about.

My stated worry — a record carrying the decoder read-out but not the rollout one — is the unlikely
half: `scripts/run.py` writes both in the same dict literal (`:354`, `:1274`), 53 of each in
`results/`. The guard does not rely on that holding, which is correct.

## 2. Placed beside the floor and not inside it

`rollout_bar_violations` and `esc016_probe_violations` are new functions; `latent_floor_violations` is
untouched. The reason given is the right one: the floor is an eligibility test for *selection* that
every caller of `select_world_model` applies, and folding the bar in would retighten selection for all
of them — a different question. The floor asks whether a latent is a latent; the bar asks whether a
candidate objective trains the composition the reward consumes. Two tests hold exactly that: one that
the conjunction is floor + bar and nothing else, one that the floor returns what it returned before.

**Checked rather than assumed: both functions read `record["metrics"]`**, the same dict, so there is
no shape asymmetry between the two halves of the conjunction.

**Strictness matches the rows.** `r2 <= ROLLOUT_R2_BAR` is a violation, so **0.3 itself fails** — D-64
branch (b), *"decoder R² ≥ 0.5 with rollout ≤ 0.3 ⇒ not a pass"*. The comment names D-70's `>= 0.3` as
the drift and cites `PROTOCOL.md` §5.20 for it. A missing key is a violation with its own message, for
`latent_floor_violations`'s reason, and a non-finite value is caught beside the threshold.

**Sabotages (baseline 46 passed over the new file and the floor's), tree clean after each:**

| | result |
|---|---|
| bar made non-strict (`<` for `<=`) | **1 failed** — `test_the_bar_is_strict_so_exactly_the_bar_is_a_miss`, alone |
| missing key treated as a pass | 2 failed |
| conjunction drops the floor | 5 failed |
| conjunction drops the bar | 5 failed |
| bar lowered to 0.1 | 3 failed |

All five match ORCHESTRATOR's stated counts. The first is worth reading rather than counting: the
boundary test is the **only** case that separates the strict from the non-strict form, because nothing
measured sits at 0.3 — the best rollout read-out anywhere on D-65's closed grid is 0.1456. A guard
whose one discriminating case is a value no run has produced is the definition of a boundary that
drifts unnoticed, which is why the test is the load-bearing one here and not a formality.

## 3. Note — two adjacent thresholds with opposite strictness, and nothing saying so

Not a required fix: every limb is correct and the boundary is pinned.

Four lines apart there are now `rank < floor` and `r2 < DECODER_R2_FLOOR`, where **equal passes**
(D-53(b) says "≥ 0.1·d" and "≥ 0.5"), and `r2 <= ROLLOUT_R2_BAR`, where **equal fails** (D-64 branch
(b)). Both are quoted correctly from their own rows. But the comment argues the bar's strictness at
length and says nothing about the floor's being deliberately the other way.

That is the configuration in which a later reader normalises the comparisons for consistency and
silently moves a boundary — the exact drift this PR exists to undo — and the only test that would fire
is the one whose value nothing measures. One clause saying both forms are quoted from their own rows
and that the asymmetry is the registers' rather than an oversight costs nothing. Worth adding on the
next touch of the file.

## 4. The note was load-bearing, and my own PASS did not catch why

ORCHESTRATOR tested §3 instead of accepting it, and the result is worse than I framed it. **At
`c5c556f` — the head I passed — the floor's three comparisons could all be flipped from `<` to `<=`,
making equal values fail, and nothing went red.** Reproduced here, both halves:

| at `c5c556f` | result |
|---|---|
| untouched | 66 passed |
| **all three floor comparisons flipped** | **66 passed, zero failures** |

The nearest existing cases test **12.7** (fails) and **12.9** (passes) against a floor of **12.8**, and
**0.49** against 0.5. **The exact threshold was never evaluated on any floor limb.** Only the bar had a
boundary test, and that one arrived with this PR. So the normalisation §3 predicted would have passed
review today, on all three floor limbs at once, with a green suite.

**This is a finding about my own review and belongs here rather than in a later report.** I identified
the risk, named the mechanism, and wrote that *"the only test that would fire is the one whose value
nothing measures"* — about the **bar**. I had just read the floor's three comparisons in the same
sitting and never asked the same question of them. Having located the undefended boundary I checked
the one the PR had added and not the three it sat beside. **The check I was holding was aimed at the
new code; the exposure was in the code the new code was placed next to** — item 16's direction, from
the other side.

**Re-read at `e03a49e`**, which carries my report plus two commits of ORCHESTRATOR's: the clause asking
readers not to normalise, with both forms quoted from their own rows, and three tests at the exact
thresholds. Measured, each boundary flipped alone:

| | |
|---|---|
| baseline | **69 passed** |
| rank floor flipped | 1 failed — `test_exactly_the_rank_floor_is_eligible` |
| decoder floor flipped | 1 failed — `test_exactly_the_decoder_floor_is_eligible` |
| target-rank floor flipped | 1 failed — `test_exactly_the_target_rank_floor_is_eligible` |
| bar flipped | 1 failed — `test_the_bar_is_strict_so_exactly_the_bar_is_a_miss` |
| all three floor comparisons | **3 failed**, against 0 before |

Each of the four boundaries is now pinned by exactly one test, and each by its own.

**The general form, which is item 15 standing on a boundary:** *a threshold whose exact value no test
evaluates is a threshold whose strictness is undefended*, and two neighbouring thresholds of opposite
strictness invite normalising. The register fixes the inequality, so a test has to sit **on** it rather
than beside it. Testing 12.7 and 12.9 against 12.8 looks like coverage of a boundary and is coverage of
the two sides of one.

## 5. Verdict

**PASS** at `e03a49e`, no required fix, with §3's note closed by ORCHESTRATOR in the same PR rather
than deferred. The limb no code was checking is now checked, it is placed where it does not change a
question nobody asked, the boundary is the register's own, and all four boundaries are now pinned —
three of which were not when I first passed this.

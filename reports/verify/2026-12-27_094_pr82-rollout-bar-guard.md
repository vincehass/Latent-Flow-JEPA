---
report: 094
reviewer: VERIFY
date: 2026-12-27
pr: 82
branch: orch/069-rollout-bar-guard
head_reviewed: c5c556f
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

## 4. Verdict

**PASS**, no required fix, one note (§3). The limb no code was checking is now checked, it is placed
where it does not change a question nobody asked, and the boundary is the register's own.

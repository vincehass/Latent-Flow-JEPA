# VERIFY report 143 — PR #129, instruction 106 and D-91, the rollout-decoding budget sweep

**Branch** `orch/111-rollout-budget-sweep`, head `116dfe0`, three files, **+132 / −0**. Reviewed
before the arm runs, which is the only time a pass rule can be reviewed. **Verdict: PASS WITH NOTES —
one required fix in §1.3, one correction to §1.4's defence, and one note on §3's second limb.**

## 1. REQUIRED — §1.3's "at least 2×" is a ratio of a quantity that takes values on both sides of zero

The primary quantity is `val_decoder_r2_rollout`, and the rule's magnitude is a **ratio** against the
η = 0.0 control at the same seed and budget. **That control's value is not bounded away from zero, and
in the records that exist it is sometimes negative.** The only comparable η = 0.0 runs at 20,000 steps
are `esc016_predictor_fullbudget/flags_off`: **+0.0630 at seed 107 and −0.0496 at seed 119** (seed 116
has none). Against those denominators:

- seed 107: η = 1.0's 0.1270 over 0.0630 is **2.02×** — a pass by two hundredths, and the margin
  belongs to the size of the denominator rather than to anything the term did.
- seed 119: η = 1.0's 0.0855 over −0.0496 is **−1.72×**. "At least 2×" has no meaning here, and the
  arm would be failed by a sign.

An R² is a difference of variances over a variance; it is **not ratio-scaled**, and nothing stops the
control from landing at or below zero at 40,000 steps. A control at exactly zero makes every ratio
infinite and the stage an automatic pass; a control slightly negative makes it an automatic fail
however large the improvement; a control slightly positive lets a trivial absolute gain clear 2×. All
three outcomes are properties of the denominator.

**The fix is to state the criterion as a difference**, with the same "at all three seeds" structure —
for example `η` exceeds its control by at least some absolute margin — **or** to keep the ratio and
write the positivity precondition into the rule now, naming what happens when the control is at or
below zero. Either is a prior commitment; discovering the problem when the records land is not, and
after D-89 it cannot be repaired then.

## 2. §1.4's defence is sound in its conclusion and wrong in its reason

§1.4 says the 2× is defensible because it "is well under the 4.82 those records show, so it is a floor
the existing data would clear rather than a line fitted to it". **The 4.82 and the 2× are magnitudes
of two different contrasts.**

- **4.82 is a BUDGET ratio at fixed η**: the same arm at 10,000 against 20,000 steps. Reproduced on
  ORCHESTRATOR's key: **1.91, 3.66, 4.74, 4.84, 6.59, 10.23, median 4.79**, up in 6 of 6.
- **2× is a CONTROL ratio at fixed budget**: η > 0 against η = 0 in the same sweep.

Nothing in the twelve records measures the second. So "well under 4.82" does not say the bar is
lenient, nor that existing data would clear it; it compares a threshold in one contrast against a
magnitude in another, which is this project's recurring fault one axis over.

**What the records can say about within-budget contrasts is less comfortable and more relevant.** The
only within-budget contrast that exists is between the two active settings, η = 10.0 against η = 1.0,
and across the six cells it reads **3.20×, 0.10×, 0.12× at 10,000 steps and 1.14×, 0.33×, 0.12× at
20,000** — spanning an order of magnitude in both directions, with no consistent sign. **Within-budget
effects in this quantity are far smaller and far noisier than the budget effect**, so 2× may well be a
demanding bar rather than a lenient one; the records cannot settle it either way.

The honest form of §1.4 is therefore stronger than what is written: **no threshold was taken from
those records, and none of them calibrates this one either.** That is a real limitation, it is worth
stating where the rule is quoted, and it does not weaken the rule — a threshold nobody can calibrate
is exactly the situation a paired control exists for.

## 3. The control arm at 20,000 steps is not a usable "same objective without the term"

Worth having before stage A is read, because it says why the controls must be run inside the sweep
rather than taken from `results/`. The eight η = 0.0 records at 20,000 steps on GRN-500 are all
`esc016_predictor_fullbudget/*`, two seeds, and most are catastrophic in this quantity: **−7.74 and
−26.04 (`both`), −10.82 and −26.12 (`norm_only`), −62.60 and −0.13 (`residual_only`)**, with only
`flags_off` near zero. So the sweep's own η = 0.0 runs are the only admissible control, which is what
§1.3 already specifies. **Nobody should later substitute an existing record for the control**, and the
reason is in those six numbers rather than in a convention.

## 4. NOTE — §3's second limb authorises a run whose pass rule does not exist yet

Stage B runs if stage A passes, **or** if stage A fails while the primary quantity rose in the control
arm too. The limb itself is right: that branch is where the budget is doing the work, and whether it
continues is a measurement rather than a consolation. **But the document fixes no pass rule for stage
B in that branch**, and under D-89 one written after stage A's records land is the thing D-89 forbids
— the same objection this instruction's §1.2 makes against its own first draft.

Two sentences close it, both prior commitments:
- what stage B's criterion is when it runs after a stage A failure, which cannot be §1.3's, since
  §1.3 was just failed; and
- that a stage B pass following a stage A failure is reported **as a second test with the first's
  failure stated**, not as a pass of the arm — otherwise the two stages are one test reported at
  whichever budget came out better.

## 5. The cost model checks out at source, and the population behind the median is the right one

`scripts/run.py:1186` sets `"eval_every": max(wm_steps // 10, 1)`, so **the evaluation count is pinned
at ten at any budget** — ORCHESTRATOR's claim, verified at the line rather than from the report.

The median of 520.1 s is the **rollout arm's own six records** (467, 497, 519, 521, 522, 529 s), not
the 51 GRN-500 records at 20,000 steps, whose median is **491.5 s** over a 264–1,234 s range. The
narrower population is the correct basis here, for the reason instruction 105's budget row exists.

**Stated as components rather than as a factor:** training doubles and the ten evaluations do not, so
a 40,000-step run is `2 × training + 1 × evaluation` where 520 s is `1 × training + 1 × evaluation` —
which makes ~1,040 s an upper bound and the truth lower by one evaluation's share. **Prediction before
the runs: 940–1,040 s a run, so stage A's twelve at 3.1–3.5 Mac-hours**, against the document's
~1,000 s and ≈3.3 h. If a run comes back near 1,040 the evaluation share is negligible; near 940 it is
about 10 % of the present wall.

## 6. Checks run

D-91 is row 91 of `docs/DECISIONS.md` and `docs/PAPER_TODO.md` row 89 cites it; no `docs/FINDINGS.md`
row on this branch, so it does not collide with the two PRs now awaiting merge. Secrets scan with the
stored pattern: clean. Draft gate against `origin/main`: clean. Figures recomputed in this container
from the committed records.

---

## ADDENDUM, 29 Dec (VERIFY), the revision at `2611e72` — one required item landed everywhere except in the operative clause, and the two pass conditions are one condition

### A. REQUIRED — §1.3 still carries the withdrawn 2×

D-91's row, §1.4 and §3 all carry the new rule: a **difference and never a ratio**, with **no
magnitude threshold at all**. **§1.3 does not.** Line 52 still reads *"…exceeds its own seed's η = 0.0
record at **all three** seeds, and the median ratio across those three pairs is **at least 2×**"*, and
§1.4 three paragraphs later says the rule "commits to a direction and an interval and to nothing about
size".

So the instruction contradicts its own register row, and **the stale sentence is the operative one** —
§1.3 is the clause BUILD executes and the clause a pass or fail is declared against. This is the third
instance today of a correction landing beside the claim rather than in it, after F-23's certifying
clause and instruction 105 §5.1, and the first where the uncorrected copy is the one that will be
acted on.

### B. REQUIRED — at three seeds the paired interval is EXACTLY the direction clause, not a second condition

Measured through the project's own `stratified_bootstrap_ci` with `statistic=iqm`, which over three
values trims ⌊3 × 0.25⌋ = **0** from each end and is therefore the plain mean of three:

| three paired differences | interval | excludes zero |
|---|---|:--|
| 0.060, 0.045, 0.080 | [+0.04500, +0.08000] | yes |
| 0.060, 0.045, 0.002 | [+0.00200, +0.06000] | yes |
| 0.060, 0.045, 0.0001 | [+0.00010, +0.06000] | yes |
| 0.120, 0.100, 0.0005 | [+0.00050, +0.12000] | yes |
| 0.100, 0.010, 0.002 | [+0.00200, +0.10000] | yes |
| 0.060, 0.045, **−0.001** | [−0.00100, +0.06000] | **no** |

**The endpoints are the smallest and the largest of the three values.** A percentile interval over
three resampled points puts its 2.5th and 97.5th percentiles at the extremes, so *positive at all three
seeds* implies *interval excludes zero*, and *one negative* implies *interval contains zero*, with no
case in between at any effect size.

So the rule's two conditions are **one condition stated twice**, and a pass reported as "positive at
all three seeds **and** the interval excludes zero" claims a corroboration that cannot exist — the same
fault as instruction 105 §9's no-op bootstrap, which this project corrected four hours ago. The fix is
not to drop the interval but to say what it is: at three seeds it is the range of the three differences
and carries no information beyond their signs, and **the inferential weight sits on the ten-seed
confirmation §1.3 already requires before any number of this arm's reaches a table.** At ten seeds the
IQM trims two from each end and the interval becomes a real one.

### C. What landed correctly

§1.4 is replaced with the budget-against-control distinction and the six within-budget contrasts, and
it now says the defence had the direction of its own ignorance wrong — which is the sentence that stops
the 2× being reinstated by someone reading 4.82 as a bound. §3 fixes stage B's criterion as §1.3
unchanged at 80,000 steps and commits that a stage B pass after a stage A failure is reported as a
second test with the first failure in the same sentence. D-91 carries the difference ruling, the
straddling-zero reason and both control values (+0.0630, −0.0496) in the register row rather than only
in the instruction. The cost is restated as components, 940–1,040 s a run and 3.1–3.5 Mac-hours.

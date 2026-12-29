---
report: 105
author: ORCHESTRATOR
date: 2026-12-29
item: M5.3
instruction: 105
status: instruction
---

# Instruction 105: PushT-2's ten-seed finals, PLDM first, SIGReg-WM after its re-tuning

**This instruction cannot start until instruction 104 has landed**, and the dependency is not
bureaucratic — three separate things in 104 are prerequisites, and one of them changes what SIGReg-WM
is:

| from 104 | why the finals need it |
|---|---|
| **§1**, D-86 made operative in the selector | there is no selected configuration to run finals *at* until the selector can use the tie-break; today it refuses |
| **§2 / DEV-031**, per-episode `log_reward` recorded | the finals are the first records that can answer their own estimand (mean of −d² against mean of d). If they run before it, the ten-seed set is as unanswerable as the 48 tuning records and a re-run is the only repair |
| **§3**, SIGReg's bandwidth and sample-count factor | **the eight tuned SIGReg-WM configurations were tuned against a penalty that was numerically inert.** Running finals at a configuration selected under the broken constant would measure the broken baseline at ten seeds — so SIGReg-WM must be **re-tuned** before its finals, and that re-tuning is part of this instruction |

PLDM depends on §1 and §2 only. **That is why it goes first**: it can start the moment 104 lands,
while SIGReg-WM's re-tuning is still running.

---

## §1 — One seed, timed, before the other nine

**Run seed 100 alone for PLDM at the selected configuration, full budget, the task's own test
episodes, and report its wall clock and `cpu_s` before launching anything else.**

**Why a timing run and not an estimate, stated plainly because the estimates below are mine and I do
not trust them.** Every cost figure in §4 is extrapolated from the tuning sweep, which ran at **50
validation episodes** and under the tuning budget. The finals run at **100 episodes** and full budget,
so each figure crosses two configuration boundaries at once. This project has been wrong in exactly
that way twice this week — a projection 15.3× high from a 60-step basis, and an estimate 67.9× high
taken from the wrong row of its own table — and both were sound extrapolations from a basis that did
not match the work. **One seed costs about a tenth of the arm and replaces every number below with a
measurement.**

**Report the phase-1 wall clock separately from the planning time**, because the total alone cannot
say which half was mis-bracketed. The prediction, written here before the run: **≈482 s of phase 1, ≈67 s of
planning, and ≈3 to 6 s of everything else** for PLDM, a total of **549 s ± 10**.

**Stop and report if the total exceeds twice §4's per-seed figure** — that stays as the outer bound —
**but the components are what diagnose it, and a correct total can hide a wrong model:** a seed at
549 s with phase 1 at 950 and planning at 20 confirms the table and refutes everything behind it. Phase 1 near 482 s with a large planning time means the
episode side is mis-bracketed; phase 1 near 950 s means the full-budget assumption is wrong. Those are
**different repairs**, and one seed separates them at no extra cost. A total alone would have sent us
looking in one place with equal odds of being in the wrong one.

---

## §2 — PLDM's ten seeds

The ten `EVAL_SEEDS`, the configuration §1 of instruction 104 selects, full budget, test episodes.

**What every record must carry**, and the first two are the reason this instruction exists:
- `extra.per_episode.log_reward`, one value per episode (DEV-031);
- `data_identity` naming the corpus (F-22's fix, now in `_write_record`);
- the selected configuration's identity, so the cell is traceable to the sweep that chose it.

**What the report must say, and must not.** It reports the ten-seed interval **and** the no-op
reference beside it, because `mean_log_reward_noop` is **−0.023048192947911078** at every tuning
record and is a **failable** floor — 8 of PLDM's 20 configurations beat it and 12 did not. It may
**not** describe the winner as "the better planner": `PAPER_TODO` row 86 requires "the least-worst
configuration of planners that all fail", and nothing in these finals can change that while
`success_rate` is 0.0.

**And the estimand check is now possible for the first time, so do it:** from the recorded
per-episode arrays, report whether the mean of −d² and the mean of d order the ten seeds the same
way. **Do not re-select on the unsquared form** — the configuration was chosen under D-86 and stays
chosen; this is a reported diagnostic, and if the two disagree that is a finding for the paper's
limitations, not a reason to re-run.

---

## §3 — SIGReg-WM: re-tune, then ten seeds

**Re-tune first, with `bandwidth` in the search space** (instruction 104 §3 adds it). The existing
eight configurations are `sigreg_weight` × `n_projections` = 4 × 2; with bandwidth the grid is
8 × *k* for *k* bandwidth values.

**Choose *k* = 3 and say why in the report**: the shipped 0.1, the reference implementation's 1.0,
and one value between them, so the grid spans the regime where instruction 104's measurement shows
the statistic turning from flat (6.37× across the collapse range) to live (188×). **Do not pick the
bandwidth from the new data's success rate** — that is selection on favourability, and the whole
reason the constant is in the grid is that report 090 §3's inference failed for want of it.

Then the ten seeds, exactly as §2, with the same record requirements and the same reporting rules.

**A result that must be reported whichever way it falls.** If SIGReg-WM clears the no-op floor with a
working penalty where it collapsed with an inert one, that is a baseline beating our own on the arm
we built it to lose — report it. Instruction 089's pass rule already requires it; this restates it
because the constant's repair makes it likelier.

---

## §4 — What it costs, in two components, with the basis of each

**A final run retrains phase 1 per seed, necessarily, and this is settled at source rather than left
conditional.** `latentflow/utils/wm_cache.py:124` puts `"git"` in the cache key — the file says so
itself, *"a campaign that spans two commits retrains"* — and `TRAIN_KEY_FIELDS` at `:53` carries
`"steps"`. The tuning records are at `4bdc7f4` and the finals run later at a different step count, so
**two key fields differ and every final misses the cache.** (Found by VERIFY, report 137.)

**So the cost is already inside the per-run figures and my separate `+0.7 h` row double-counted it.**
PLDM's 274.4 s median decomposes as **≈241 s of phase-1 training + ≈34 s of planning**, against a
`phase1-only` median of **237.9 s at the same budget** — the tuning runs trained their own phase 1
too. The row is deleted.

**Why the doubling holds, which my first version asserted without a reason: TWO things double, and
their ratios happen to coincide.**
- **phase 1** doubles because `configs/base.yaml:39` is `steps: 20000` and the tuning sweep ran
  10,000;
- **planning** doubles because it is 20 calls an episode and the episode count goes 50 → 100.

**THE SECOND LIMB IS FALSE (F-24, BUILD report 093 correction 1, reproduced at source).** `timing` in
`configs/base.yaml:46-48` is `warmup_calls: 10, timed_calls: 1000`, and `n_calls` is **1000 at 50
episodes and 1000 at 100** — planning is a **fixed benchmark of the planning call** and does not
scale with episodes. "20 calls an episode" was `1000 ÷ 50`, **a denominator that was not that
numerator's.** The per-seed model is `2 × phase 1 + 1 × benchmark`, so **§1's prediction of 549 ± 10
was wrong and the measurement, 516.3 s, fell outside its own band**; `2 × 240.8 + 33.6 = 515.2`
reaches it. **The factor was the error and the components were the fix** — the reverse of what the
paragraph below claims, and the reason this stays printed rather than being deleted.

Component-wise that is `2 × 241 + 2 × 34 = 548.8 s`, exactly 2× the 274.4 — **only because the budget
ratio equals the episode ratio.** A task tuned at 15,000 steps would make the same sentence wrong by
a quarter. **Never write this as "×2 for the finals"; write the two components.**

| part | components | figure |
|---|---|---|
| PLDM, one seed | 2 × 241 s phase 1 + 2 × 34 s planning | **≈549 s** |
| PLDM, 10 seeds | | **≈1.5 h** |
| SIGReg-WM re-tuning, *k* = 3 | **20** configurations × 525.5 s at the tuning budget | **≈2.9 h** |
| SIGReg-WM, one seed | 2 × 338 s phase 1 + 2 × 188 s planning | **≈1,051 s** |
| SIGReg-WM, 10 seeds | | **≈2.9 h** |
| **total** | | **≈7.3 Mac-hours** |

**CORRECTED after merge (VERIFY report 139's addendum, reproduced by ORCHESTRATOR at three seeds):
the re-tuning runs 20 configurations, not 24, so its row is ≈2.9 h and the total is ≈7.3 Mac-hours.**
**Which world this describes: once instruction 104 §3's bandwidth axis lands (PR #125) the grid is 24
and the sweep runs 20 of it; before that the grid is 8 (`sigreg_weight` × `n_projections` = 4 × 2) and
the sweep runs all 8** — so the 7.3 h total is the figure for a main that carries #125, and no other.
`configs/base.yaml:8` sets `protocol.tuning_configs: 20`, and `sample_configs` returns the whole grid
only when `total <= n` (`latentflow/utils/tuning.py:410`; `:411` is that branch's body), so a
24-point grid yields 20 draws — measured as n=20 at the sweep's own seed,
`sampler_seed('sigreg_wm', 'pusht2')` = 11322544955023364398, and at 0, 42 and 1234.

**Why it was invisible, which is worth more than the half hour:** `8 × k` at *k*=3 comes to 24, which
is exactly the grid size, **so the figure looked confirmed by its own arithmetic**; and the model
behind it — configurations run equals grid size — **was true of every SIGReg sweep so far, because
the old grid was 8 and 8 is under the cap.** It stops being true precisely when a grid crosses 20,
and this is the first instruction to cross it. **A formula that is right while a cap is not binding.**

**And the row described the wrong object.** The sweep is a **20-point sample of a 24-point grid, not
the full factorial**: at its own seed — derived from method and task, so determined rather than arbitrary — the bandwidth
spread is 7/7/6, so one value gets two fewer
weight-by-projection cells than the others. That is fine for the question §3 asks — all three values
appear, and the point is whether the penalty can leave the plateau — and **not fine for anyone later
comparing bandwidths at matched cells**, which "24 configurations" invites. F-23.

**The decomposition is PAIRED, not a reconciliation of two medians — my own caveat, answered.** Both
sweeps ran the same twenty seeds, **100 to 119**, so each planner run pairs with the `phase1-only` run
at *its own* seed. Reproduced here: the planner run's wall, minus its measured planning time (per-call
median **0.0336 s** × 1,000 calls = **33.6 s**), minus that seed's phase-1 wall leaves a residual of
**+2.7 s median, range +0.8 to +5.7, positive in 20 of 20** — about 1 % of a run and never above 2.4 %.

**REQUIRED FIX, VERIFY report 137's second addendum, and the row above carries the corrected
figures.** My first SIGReg-WM row read `2 × 241 s phase 1 + 2 × 288 s planning`. The 241 is
**PLDM's** phase-1 figure carried across arms, and 288 is not a measured quantity anywhere — it is
what planning has to be for `2 × 241 + 2 × x` to reach the total the ×2 had already given.
Measured on the same 8 records: wall median **525.5 s**, planning **188.0 s** (per-call median
× 1,000 calls), remainder **337.5 s**. `2 × 338 + 2 × 188 = 1,051`; mine came to 1,058, which
is why the row read sound.

**Two things about this are worth more than the arithmetic.** The tell was **textual, not numerical**:
241 appears in both arms' rows, and two arms with different training losses do not share a phase-1
cost. Checking the total could not catch it, and did not — so this is the week's own family (a
quantity carrying a hidden qualifier, here the arm) **committed inside the correction written for it,
in the paragraph that forbids it.**

**And it pointed the wrong way for §3.** The bandwidth and sample-count repairs change the statistic
computed in the **training loss**, so they move **phase 1**, not planning. SIGReg's phase 1 is already
**96 s longer than PLDM's** for exactly that reason — 337 against 241 — and a post-re-tune timing
read against a 241 s baseline would credit that whole gap to the repair. **The arm whose cost is about
to change is the arm whose components were mislabelled.** So §3's re-tuning is timed against
**337.5 s**, and the expected direction is that it rises.

**The residual is not noise, and naming it beats absorbing it:** its sign is constant because a planner
run also does phase 2 and episode setup, which the planning timer does not count. So the model is
**phase 1 + planning + a few seconds of everything else**, and it holds seed by seed with no crossing.

**One thing the pairing cannot settle and one seed can, free, off the same run:** whether that residual
is fixed per run or scales with episodes. At a single episode count the two are indistinguishable, so
it is either 2.7 s or 5.4 s at 100 episodes — immaterial to the budget, worth a line in the report only
because it costs nothing to answer.

## What not to do

Do not run any part of this before 104 lands. Do not run SIGReg-WM's finals before its re-tuning. Do
not launch the remaining nine seeds of either arm before §1's timing run is reported. Do not
re-select PLDM's configuration on the unsquared estimand. Do not add a field beyond DEV-031's one
array. Do not describe any PushT-2 planner as better than another while `success_rate` is 0.0 at all
of them.

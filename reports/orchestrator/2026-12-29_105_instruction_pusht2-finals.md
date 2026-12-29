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

**Stop and report, rather than continuing, if that seed's wall clock is more than twice §4's
per-seed figure.** That is not a failure; it means the bracket was wrong and the arm needs re-sizing
before nine more runs are committed.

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

## §4 — What it costs, with every basis named

**All of these are extrapolations from the tuning sweep's wall clock and none is a measurement of the
work this instruction asks for.** Basis: PLDM's 20 tuning records have a **median wall of 274 s** and
SIGReg-WM's 8 a **median of 526 s**, each at 50 validation episodes; episode count is doubled for the
finals and the budget fraction differs.

| part | basis | figure |
|---|---|---|
| PLDM, 10 seeds | 274 s × 2 (episodes) × 10 | **≈1.5 h** |
| phase 1 per seed, **if** the finals retrain it | `world_model` sweep's 238 s median × 10 | **+0.7 h** |
| SIGReg-WM re-tuning, *k* = 3 | 526 s × 24 configurations | **≈3.5 h** |
| SIGReg-WM, 10 seeds | 526 s × 2 × 10 | **≈2.9 h** |
| **total** | | **≈8 to 9 Mac-hours** |

**The one thing I could not settle from the records and that §1 settles in forty minutes: whether a
final run retrains phase 1 per seed or evaluates against one world model.** The table carries it as a
conditional row rather than folding it in, because folding it in would hide the assumption inside a
total. If phase 1 is retrained at **full** rather than tuning scale the row is larger than 0.7 h and
the total is wrong — which §1's single seed will show directly.

---

## What not to do

Do not run any part of this before 104 lands. Do not run SIGReg-WM's finals before its re-tuning. Do
not launch the remaining nine seeds of either arm before §1's timing run is reported. Do not
re-select PLDM's configuration on the unsquared estimand. Do not add a field beyond DEV-031's one
array. Do not describe any PushT-2 planner as better than another while `success_rate` is 0.0 at all
of them.

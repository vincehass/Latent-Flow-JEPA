---
role: BUILD
report: 095
date: 2026-12-30
item: M5.4
status: stage-B-complete
branch: build/106-rollout-budget-stage-b
pr: ""
commit: 915ab86
instruction: reports/orchestrator/2026-12-29_106_instruction_rollout-budget-sweep.md
tests: "2519 passed, 7 skipped, 4 deselected in 823.87s (full suite, on this branch off 915ab86)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "Instruction 106 stage B: 12 runs at 80,000 steps, measured 6.3082 h (predicted about 6.6)"
results_written:
  - results/i106_rollout_80k/decode_rollout_eta{0.0,1.0,10.0}/GRN-500/world_model/seed_{107,116,119}.json
  - results/i106_rollout_80k/decode_online_eta1.0/GRN-500/world_model/seed_{107,116,119}.json
deviations: []
decisions_used: [D-53b, D-55, D-56, D-64, D-71, D-88, D-89, D-91, D-92, DEV-021]
escalate: false
blockers: []
---

# BUILD report 095 — M5.4: the rollout-decoding term at 80,000 steps, and the two arms that pass for different reasons

## 1. Outcome

**Stage B passes §1.3 on both terms, and the two passes are not the same result.**

* The **η = 1.0** arm passed at 40,000 steps (report 094 §5.1) and passes again at 80,000. That is
  one claim, tested twice, holding twice.
* The **η = 10.0 arm failed at 40,000 steps and passes at 80,000.** §3 requires that this be
  reported as a second test with the first test's failure stated in the same sentence, never as
  the arm's result, so: *at 40,000 steps the η = 10.0 arm was not positive at all three seeds —
  seed 119 read −0.029552 — and at 80,000 steps it is positive at all three.* Two tests at two
  budgets, one of which failed, is a different claim from one test that passed.

Three things that are not a pass:

* **No arm is eligible at either budget.** Every one of the twelve 80,000-step records still fails
  at least two of `esc016_probe_violations`' four limbs. `stage_a_verdict` reports
  `grants_eligibility: false` and it is right to.
* **One record clears D-64's rollout bar, and it is the only GRN-500 record that ever has.**
  `decode_rollout_eta10.0` at seed 107 reads `val_decoder_r2_rollout` **0.319175**, strictly above
  0.3. Of the **91 GRN-500 records in all of `results/` that carry the metric**, it is the one. It
  still fails two limbs — decoder gene-space R² −0.010366 and target effective rank 6.056028 — so
  it is a limb cleared, not a configuration selected.
* **The online arm's near-eligibility does not survive the doubling.** At 40,000 steps
  `decode_online_eta1.0` seed 119 failed exactly one limb of four, the closest any configuration in
  this project has come. At 80,000 it fails three. §5.4 below.

## 2. The twelve runs, as run

All twelve from a clean tree at `eace455` (stage A's head), `git_dirty` **false** on every record,
`check_record` **empty** on every record, `aggregation_violations(path, record, 80000)` **empty**
on every record. Device `mps`, host `dyn36-74`, rule S, phase 1 only.

| arm | seed | cfg | `wm_steps` | `budget_fraction` | last step | wall (s) |
|---|---|---|---|---|---|---|
| `decode_rollout_eta0.0` | 107 | 7 | 80000 | 1.0 | 79999 | 1848.5 |
| `decode_rollout_eta0.0` | 116 | 16 | 80000 | 1.0 | 79999 | 1912.1 |
| `decode_rollout_eta0.0` | 119 | 19 | 80000 | 1.0 | 79999 | 1899.7 |
| `decode_rollout_eta1.0` | 107 | 7 | 80000 | 1.0 | 79999 | 1981.1 |
| `decode_rollout_eta1.0` | 116 | 16 | 80000 | 1.0 | 79999 | 1924.9 |
| `decode_rollout_eta1.0` | 119 | 19 | 80000 | 1.0 | 79999 | 1926.2 |
| `decode_rollout_eta10.0` | 107 | 7 | 80000 | 1.0 | 79999 | 1919.7 |
| `decode_rollout_eta10.0` | 116 | 16 | 80000 | 1.0 | 79999 | 1856.9 |
| `decode_rollout_eta10.0` | 119 | 19 | 80000 | 1.0 | 79999 | 1877.6 |
| `decode_online_eta1.0` | 107 | 7 | 80000 | 1.0 | 79999 | 1862.6 |
| `decode_online_eta1.0` | 116 | 16 | 80000 | 1.0 | 79999 | 1839.2 |
| `decode_online_eta1.0` | 119 | 19 | 80000 | 1.0 | 79999 | 1861.0 |

The configuration index is **the same at each seed across all four arms** — 7, 16, 19 — which is
what makes the contrast paired within seed. `budget_fraction` 1.0 says the tuning halving did not
apply, so 80,000 is the budget the records were trained at and not a halved 160,000.

### 2.1 Cost

Walls 1839.2 – 1981.1 s, median **1888.6 s**, total **6.3082 h** against §3's "about 6.6
Mac-hours" — **95.6 % of the projection**. Stage A's twelve at 40,000 steps came to 3.255 h, so the
measured ratio across the doubling is 1.938×, slightly under two because the graph build and the
data load are the same 33 s at either budget.

Quoted with its qualifiers (PROTOCOL item 27): wall-clock on this machine's `mps` device, host
`dyn36-74`, phase 1 only, twelve runs strictly in series, no other job on the GPU.

## 3. The primary quantity

`val_decoder_r2_rollout` at 80,000 steps, per seed per arm:

| seed | η = 0.0 (control) | η = 1.0 | η = 10.0 | online η = 1.0 |
|---|---|---|---|---|
| 107 | 0.112426 | 0.220374 | **0.319175** | 0.216842 |
| 116 | 0.020147 | 0.291423 | 0.295471 | 0.210441 |
| 119 | 0.060698 | 0.247246 | 0.147123 | 0.243938 |

### 3.1 The paired contrast that decides the arms

`paired_differences`, each arm against **its own seed's** control:

| arm | seed 107 | seed 116 | seed 119 | all positive |
|---|---|---|---|---|
| η = 1.0 | +0.107948 | +0.271276 | +0.186547 | yes |
| η = 10.0 | +0.206749 | +0.275324 | +0.086425 | yes |

`stage_a_verdict(cells)` at 80,000 steps, applied **unchanged** as §1.3 and §3 both require:
`passed: true`, `passing_arms: [1.0, 10.0]`, `per_arm_all_seeds_positive: {1.0: true, 10.0: true}`,
`passed_lenient: true`, `grants_eligibility: false`.

`three_seed_range` returns `low` 0.107948 / `high` 0.271276 for η = 1.0 and 0.086425 / 0.275324 for
η = 10.0, and it returns them carrying `is_not_a_second_condition: true` in its own result. At three
seeds the trimmed mean trims ⌊3 × 0.25⌋ = 0, so the interval's endpoints **are** the smallest and
largest of the three differences: "positive at all three seeds" and "the interval excludes zero"
are one statement at any effect size. This is PROTOCOL item 30's own named instance and the range
is reported here as arithmetic, not as corroboration.

### 3.2 The ratios §4 asks for, and why none of them is a result

§4's reporting list asks for "the three paired contrasts of §1.3 with their ratios". §1.2 and §1.3
void the ratio, and `ratio_against_control` raises `NotImplementedError` rather than returning one.
Where two rows state a bar differently the row that **rules** it governs (PROTOCOL §5.20), and §1.3
rules the rule while §4 lists what to write down. So the ratios appear here once, as the arithmetic
a reader will otherwise do unaided, and are not a pass quantity:

| arm | seed 107 | seed 116 | seed 119 |
|---|---|---|---|
| η = 1.0 | 1.9602 | **14.4645** | 4.0734 |
| η = 10.0 | 2.8390 | **14.6654** | 2.4238 |

Both 14.x figures are seed 116's control reading 0.020147 and nothing else; at 40,000 steps the same
seed's control read 0.004297 and the same arithmetic produced 41.56. A quantity whose denominator
moves by 4.7× between budgets while its numerator moves by 1.6× is measuring the denominator.

## 4. The rank comparison against the control

`rank_credit` — the arm's rise in `val_effective_rank` credited only to the extent it exceeds the
control's rise at the same seed:

| arm | seed 107 | seed 116 | seed 119 |
|---|---|---|---|
| η = 1.0 | −25.9027 | +12.5443 | −7.1684 |
| η = 10.0 | +44.6108 | +19.4471 | −41.6084 |

**The rank story does not support either passing arm**, and at 80,000 steps it does not support them
in the same way it failed to at 40,000: both arms are now split two-to-one rather than mixed, and
the sign of the split differs between them. Raw `val_effective_rank`: control 43.982414 / 52.662840
/ 48.399833, η = 1.0 18.079699 / 65.207143 / 41.231482, η = 10.0 88.593195 / 72.109933 / 6.791453.
Seed 119's η = 10.0 record at 6.791453 is below the 12.8 latent floor on its own.

## 5. The floors

`esc016_probe_violations` on all twelve, with the floor read as **12.8 = 0.1 × d at d = 128** from
`LATENT_RANK_FRACTION` at `latentflow/utils/tuning.py:132`, which **D-92 now rules** is the
operative reading and which is the same number stage A applied.

| arm | seed | rank | target rank | decoder R² | rollout R² | limbs failed |
|---|---|---|---|---|---|---|
| `eta0.0` | 107 | 43.982414 | 80.512504 | 0.206556 | 0.112426 | 2 |
| `eta0.0` | 116 | 52.662840 | 91.212708 | 0.002431 | 0.020147 | 2 |
| `eta0.0` | 119 | 48.399833 | 86.706756 | 0.087824 | 0.060698 | 2 |
| `eta1.0` | 107 | 18.079699 | 26.337457 | −0.026327 | 0.220374 | 2 |
| `eta1.0` | 116 | 65.207143 | 22.939623 | 0.023955 | 0.291423 | 2 |
| `eta1.0` | 119 | 41.231482 | 29.351008 | 0.081999 | 0.247246 | 2 |
| `eta10.0` | 107 | 88.593195 | 6.056028 | −0.010366 | **0.319175** | **2** |
| `eta10.0` | 116 | 72.109933 | 5.079636 | −0.011182 | 0.295471 | 3 |
| `eta10.0` | 119 | 6.791453 | 1.977641 | 0.017679 | 0.147123 | 4 |
| `online` | 107 | 1.860337 | 2.499867 | 0.497972 | 0.216842 | 4 |
| `online` | 116 | 1.885166 | 2.535764 | 0.480299 | 0.210441 | 4 |
| `online` | 119 | 4.910932 | 8.295488 | 0.529756 | 0.243938 | 3 |

**The minimum over all twelve is two limbs.** ESC-016 moves — a record now clears the rollout limb
for the first time on this task — but does not close, and at 80,000 steps it is **further** from
closing than at 40,000, because the record that was one limb away is no longer one limb away.

### 5.1 The limb each arm cannot clear

The three rollout arms fail the decoder gene-space R² limb at all nine of their records. The online
arm is the only one that comes near it and clears it at **one seed of three**: 0.529756 at seed 119
against the floor of 0.5, against 0.497972 and 0.480299 at the other two — the first of which misses
by 0.002028. The trade report 094 §5.5 measured at 40,000 steps is the same trade at
80,000: the rollout term buys rollout decodability out of end-point decodability, and the online
variant buys the end-point read-out back by giving up rank.

### 5.2 The near-miss D-92 sharpened is gone

D-92's commit message cites stage A's online arm at seed 107 reading a target effective rank of
12.7478 — missing 12.8 by 0.05 under the rule and 12.75 by 0.25 under the superseded ">= 13" gloss.
**At 80,000 steps that same cell reads 2.499867.** Nothing in stage B lands in the window D-92
sharpened, and no verdict in this report turns on which side of 12.8 a value falls. D-92 changed
`latentflow/utils/tuning.py` by one comment line and `tests/test_wm_selection_floor.py` by a
docstring; `esc016_probe_violations` is byte-for-byte the instrument that read stage A.

## 6. What the doubling did, per arm

The rise in `val_decoder_r2_rollout` from 40,000 to 80,000 steps, same arm, same seed, same
configuration:

| arm | seed 107 | seed 116 | seed 119 |
|---|---|---|---|
| η = 0.0 (control) | +0.003072 | +0.015850 | +0.010636 |
| η = 1.0 | +0.046735 | +0.112824 | +0.080836 |
| η = 10.0 | +0.069927 | +0.085021 | +0.126613 |
| online η = 1.0 | +0.031743 | +0.021405 | +0.030483 |

**The control is close to flat and the term arms are not.** §3's cancellation clause was written for
the case where the budget rather than the term does the work; these rows are that case's negation,
measured. The clause did not fire — stage A passed, so stage B ran on §3's first limb — but the
quantity it would have fired on is reported here anyway, because a reader cannot tell a
budget-driven rise from a term-driven one without it.

What this does **not** say: that 80,000 is the right budget, or that a third doubling would
continue. Two budgets fix a direction, not a curve, and nothing here is extrapolated.

### 6.1 The online arm is not the better arm on the primary

At the same η and the same seeds, online minus rollout on `val_decoder_r2_rollout` is −0.003532,
−0.080982, −0.003308 — **negative at all three seeds.** The online variant is not an improvement on
the quantity the sweep is about; what it is better at is the decoder limb it clears and the rollout
arms do not.

## 7. Tests

No new code. `latentflow/utils/rollout_budget.py` and its ten tests landed with stage A (report 094
§7, with the two sabotages pasted there); stage B applies them unchanged at a second budget, which
is the whole point of a guard in a committed file rather than a check retyped per use (PROTOCOL item
28). The full suite was run on this branch with the working tree carrying no untracked test files, so
the count is the branch's own and not the tree's: **2519 passed, 7 skipped, 4 deselected in
823.87 s**, exit 0. That is the same count stage A reported at `7f27bac`, which is correct and worth
saying rather than leaving as a coincidence — main has taken four PRs since (#131, #132, #133, #134)
and none of them added a test. D-92 in particular changed `tests/test_wm_selection_floor.py` by a
docstring only, so the collected set did not move.

## 8. Registers, flagged not written

* **D-91's row** governs what this sweep may claim and is ORCHESTRATOR's. Stage B gives it a second
  budget to cover; its current text quotes smoke-sourced figures (median 4.82×, 6 of 6 pairs) and
  the §3.1 contrast here is not those figures.
* **ESC-016** moves on both limbs described in §5 and does not close. BUILD does not set its state.
* **`docs/BUDGET.md`** has no row for instruction 105's or 106's runs; stage B adds 6.3082 h to
  what is unrecorded there.
* **`docs/PAPER_TODO.md` row 89** is ORCHESTRATOR's, per §4.

No deviation is required: stage B ran the protocol as §1.3 and §3 fix it, at the budget §3 names.

## 9. What is not done

* **No eligibility follows.** Nothing in `results/i106_rollout_80k/` may be used to select a world
  model, and no figure or table cell is written from it.
* **Stage C does not exist** and this report does not propose one. A third doubling is 12.6 h and
  would need a pass rule fixed before it runs (D-89).
* **The 0.319175 record is one record.** It clears a limb; it is not a configuration, not a seed
  set, and not a result about η = 10.0.

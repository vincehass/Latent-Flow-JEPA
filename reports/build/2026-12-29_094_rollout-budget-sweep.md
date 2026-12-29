---
role: BUILD
report: 094
date: 2026-12-29
item: M5.4
status: stage-A-complete
branch: build/106-rollout-budget-sweep
pr: ""
commit: 7f27bac
instruction: reports/orchestrator/2026-12-29_106_instruction_rollout-budget-sweep.md
tests: "2519 passed, 7 skipped, 4 deselected in 781.40s (full suite, at 7f27bac + this branch)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "Instruction 106 stage A: 12 runs at 40,000 steps, measured 3.255 h (predicted 3.1-3.5)"
results_written:
  - results/i106_rollout_40k/decode_rollout_eta{0.0,1.0,10.0}/GRN-500/world_model/seed_{107,116,119}.json
  - results/i106_rollout_40k/decode_online_eta1.0/GRN-500/world_model/seed_{107,116,119}.json
deviations: []
decisions_used: [D-53b, D-55, D-56, D-64, D-71, D-88, D-89, D-91, DEV-021]
escalate: false
blockers: []
---

# BUILD report 094 — M5.4: the rollout-decoding term at 40,000 steps, and where its evidence lives

## 1. Outcome

**Stage A passes, on the η = 1.0 arm, and §1.3's claim is the one that may be made.** At 40,000
steps the η = 1.0 record exceeds its own seed's η = 0.0 control on `val_decoder_r2_rollout` at all
three seeds: **+0.064285, +0.174302, +0.116348**. η = 10.0 does not — it clears at two seeds and
falls **−0.029552** below its control at seed 119 — so exactly one arm passes and the rule names it.

**The control arm is what makes that a result rather than a budget effect.** This is the thing the
twelve earlier records could not supply: at matched budget the control reaches 0.109354, 0.004297
and 0.050062, and the term reaches 0.173639, 0.178599 and 0.166410. The term's values are not only
higher but far **flatter across seeds** than the control's, which span a factor of 25.

**Three things a reader must not take from that pass, all of them in the rule:**

1. **It grants no eligibility, and no arm is eligible.** Run through
   `esc016_probe_violations` — the committed conjunction, not a restatement — **not one of the
   twelve configurations clears all four limbs** of D-53(b)/D-56/D-64. §4.2 has the table.
2. **The term buys rollout decodability by spending end-point decodability**, and this is report
   080 §4.2's finding reproduced at double the budget and now against a proper control.
   `val_decoder_r2` falls monotonically in η at every seed: control 0.245/0.112/0.231, η = 1.0
   0.067/0.022/0.100, η = 10.0 −0.008/−0.148/+0.001.
3. **The rank story does not support the passing arm.** Credited only above the control's own rise
   (§1.3), η = 1.0's rank credit is **−9.16, −3.67, +24.95** — negative at two of three seeds. It is
   η = 10.0, the arm that failed, that raises rank (+43.00, +15.50, −0.44). Reported, not
   inferential.

**And the fourth arm earned its half hour.** On matched hardware and budget the **online** term
reaches `val_decoder_r2` of **0.483, 0.462 and 0.500582** — and at seed 119 that is the first time
anything in this project has cleared D-53(b)'s 0.5 decoder floor. That seed fails **one** limb, D-64's
rollout bar (0.213 ≤ 0.3), which is the closest any configuration has come to eligibility. The
trade-off is real and runs both ways: the online arm collapses rank (6.38, 6.66, 20.80) where
η = 10.0 reaches 72.00 and 54.53.

**Stage B is therefore authorised** by §3's first limb and is reported in §6, which is written after
this report is pushed — §3 forbids starting it before stage A is reported.

## 2. The pass rule is a guard, not a paragraph

Instruction 106 §1.3 fixes the rule before any of stage A runs, which is D-89 applied to the arm
D-89 was written about. A rule that then lives only in prose is applied by whoever reads it, and
**a check retyped per use can be tuned to the answer it is given** (PROTOCOL item 28). So the rule
is in `latentflow/utils/rollout_budget.py`, with `tests/test_rollout_budget_passrule.py` against it,
and this report applies that module rather than restating its contents.

Four parts of the rule are load-bearing and each is executable:

* **The primary quantity is a difference and `ratio_against_control` raises.** The function exists
  only to refuse, which is deliberate: absence would be an invitation. A ratio is the figure a
  reader reaches for, and one is already in circulation — the **median 4.82** of §1.2 — which is a
  *budget* ratio at fixed η, not a *control* ratio at fixed budget. Returning nothing would let that
  4.82 be mistaken for this rule's quantity; raising names the mistake at the call site.
* **A seed with no control is refused, not dropped.** Dropping it would quietly turn the rule's
  "all three seeds" into "all the seeds that happened to have a control".
* **The three-seed range declares in its own result that it is not a second condition.** This is
  **PROTOCOL item 30**, which landed on main naming this instruction's own first revision as one of
  its two instances: at n = 3 the trimmed-mean bootstrap trims ⌊3 × 0.25⌋ = 0, so the interval's
  endpoints *are* the smallest and largest difference, and "positive at all three seeds" and "the
  interval excludes zero" are one statement at every effect size. `three_seed_range` returns
  `is_not_a_second_condition: True` so a report cannot quote the endpoints as corroboration.
* **§1.3's "or" is ambiguous and the module does not resolve it silently.** "The η = 1.0 **or** the
  η = 10.0 record exceeds its own seed's η = 0.0 record at **all three** seeds" admits an *arm-wise*
  reading (one arm clears its control at all three seeds) and a *per-seed* reading (at each seed,
  whichever arm is better clears it). The arm-wise reading governs, by §1.4's own logic: the
  per-seed reading chooses which arm to credit after seeing the data, independently at each seed,
  which is selecting the comparison from the records. `stage_a_verdict` returns `passed` on the
  arm-wise reading and `passed_lenient` beside it, so the difference is the reader's to see rather
  than mine to decide by how I happened to read a sentence.

## 3. The twelve records the instruction reasons from are all under `results/_smoke/`

This is the finding of the preparation, and it is about evidence rather than about the term.

**Every committed `decode_rollout_eta` record sits under a path the protocol never reads.** D-88
rules that it is the PATH that excludes a record from aggregation — anything under
`results/_smoke/` is excluded whatever produced it — and `prompts/BUILD.md` rule 7 is the half that
says smoke runs are never aggregated. The twelve are:

| directory | records | `wm_steps` | `budget_fraction` | host | `git_dirty` |
|---|---:|---:|---:|---|---|
| `results/_smoke/esc016_decode_rollout/` | 6 | 10,000 | 0.5 | `MacBookPro` | false |
| `results/_smoke/esc016_decode_rollout_fullbudget/` | 6 | 20,000 | 1.0 | `MacBookPro` | false |

**They are sound runs in every respect but their location.** Clean tree, a real commit, a declared
budget, the right configurations. That is exactly the case D-88 was written for, and it is why the
guard's path limb comes first and is tested on the real twelve: a guard that checked only the budget
and the dirty flag would admit all of them. Report 080, which produced them, records the paths in
its front matter and does not flag what the path costs; nor does the instruction.

**What it does and does not block.** It blocks nothing in stage A, because §1.4 already commits to
taking no threshold from these records, and §2 already re-runs the online arm on matched hardware
rather than quoting them. What it means is narrower and should travel with the write-up: **no figure
in §1.2, §1.4 or §2 of the instruction may appear in the paper** — not the median 4.82, not the
+0.0630 and −0.0496 controls, not the online arm's 0.1429 / 0.1406 / 0.1456 and its ranks of 14.68 /
13.58 / 14.93, not the η = 10-against-η = 1 contrasts. They are motivation for the design of stage A,
and stage A's own records are what may be quoted.

This is not an escalation. PROTOCOL §7 lists "a bug BUILD can fix" as not one, and the fix is in
hand: stage A writes to `results/i106_rollout_40k/`, which is not under `_smoke/`, and the guard
refuses anything that is.

**One thing I cannot fix, and flag instead: D-91's own row quotes them.** The register entry that
answers "what the rollout-decoding budget sweep may be allowed to claim" cites
"`val_decoder_r2_rollout`, 6 of 6 pairs, median 4.82×" and the two rank/R² directions at 3 of 3,
and all of those are read off the twelve `_smoke` records. The *ruling* is unaffected — it rules
that no threshold may be taken from them, which is the opposite of relying on them — but a reader
of DECISIONS.md meets three figures with no indication that the paper may not reproduce them.
`docs/DECISIONS.md` is ORCHESTRATOR's register and BUILD does not edit it, so this is flagged, with
the suggestion that the row name the path. The same applies to instruction 106 §1.2 and §2 as
written.

### 3.1 And the twelve are not one budget

The instruction describes them as "`mps` on the requester's laptop at 20,000 world-model steps".
**Six ran at 10,000**, under `protocol.tuning_budget_fraction = 0.5` — report 080 §2's half-budget
trap, which that report found and documented. Only the six under `_fullbudget/` reached 20,000.

Nothing in the rule turns on this, because the path limb refuses both halves regardless. It matters
for wording: "the twelve records at 20,000 steps" names a population that does not exist, and the
count is the qualifier (PROTOCOL item 27, the population a count ranged over). The test asserts the
split `{10000: 6, 20000: 6}` so the sentence cannot drift back.

## 4. Stage A, as run

Twelve runs, from a clean tree at `7f27bac`, all on this machine (`dyn36-74`, `mps`, macOS
26.7.3-arm64, torch 2.15.0):

```
scripts/run.py --experiment i106_rollout_40k/<arm> --task grn500 --method world_model \
  --seed <107|116|119> --phase1-only --wm-steps 40000 --skip-if-done \
  protocol.tuning_budget_fraction=1.0 tune.config_index=<7|16|19> <arm overrides>
```

`tuning_budget_fraction=1.0` is report 080 §2's lesson carried forward: the fraction applies *after*
`--wm-steps`, so without it a 40,000-step request trains 20,000. The configuration index is
`seed - 100`, which is `tuning_seed(j)`'s inverse, so **each seed carries its own chosen
configuration and the η arms within a seed share it** — that is what makes the contrast within-seed.
The three configurations are not the same as each other, and the rule never compares across seeds.

**The machine is the same laptop as the twelve, under a different node label.** The old records say
host `MacBookPro`; this one reports `dyn36-74`, because `platform.node()` returns a network-dependent
name here. The evidence they are one machine is the device report: identical
`macOS-26.7.3-arm64-arm-64bit` and torch `2.15.0`, `mps` available, `cuda` not. Stated as evidence
rather than as identity, because the node label alone cannot settle it — and it does not need
settling, since all four arms of stage A run here and the contrast is internal to them.

**No cache hit, and none forced.** `TRAIN_KEY_FIELDS` carries `steps`, so a 40,000-step run cannot
load a 20,000-step checkpoint; the first run reported `cache key dd7ab89d9fc4` and built its graph
fresh.

### 4.1 Cost, measured against the components rather than a factor

All twelve exited 0, `check_record` returns `[]` on every one, `aggregation_violations` returns
`[]` on every one, all at `7f27bac`, all `git_dirty=false`, all at `wm_steps` 40,000 with last step
39,999 and `budget_fraction` 1.0.

| | measured |
|---|---|
| per-run wall | **951.2–1007.5 s**, median **975.8 s** |
| `/usr/bin/time` real | 953.24–1009.82 s |
| the set | **3.255 h** |
| instruction §2's prediction | 940–1,040 s a run, 3.1–3.5 Mac-hours |

The prediction held, and it held because it was built from components rather than from a factor:
phase 1 dominates and the evaluation count is pinned at ten by `eval_every = wm_steps // 10`, so
doubling the steps doubles essentially the whole run. `wm_train_seconds` on the first was 974.3 of
1007.5 s wall — 96.7 % of it. This is the same discipline instruction 105 §3.1 had to apply in the
other direction, where a quantity that looked like it should double did not.

## 5. Stage A's numbers

### 5.1 The primary quantity, and the paired contrast that decides the arm

`val_decoder_r2_rollout` at 40,000 steps, each seed at its own chosen configuration
(`config_index = seed − 100`, so 7, 16 and 19; the η arms within a seed share it, and nothing is
compared across seeds):

| seed | cfg | η = 0.0 (control) | η = 1.0 | η = 10.0 | online = 1.0 |
|---:|---:|---:|---:|---:|---:|
| 107 | 7 | +0.109354 | +0.173639 | +0.249248 | +0.185100 |
| 116 | 16 | +0.004297 | +0.178599 | +0.210450 | +0.189036 |
| 119 | 19 | +0.050062 | +0.166410 | **+0.020510** | +0.213455 |

The paired differences against each seed's own control, which is the rule's quantity:

| arm | seed 107 | seed 116 | seed 119 | all three positive |
|---|---:|---:|---:|:--|
| η = 1.0 | +0.064285 | +0.174302 | +0.116348 | **yes** |
| η = 10.0 | +0.139894 | +0.206153 | **−0.029552** | no |

**The ranges are reported as ranges and are not a second condition.** η = 1.0 spans
[+0.064285, +0.174302] and η = 10.0 spans [−0.029552, +0.206153]. At n = 3 these endpoints *are* the
smallest and largest difference, so they restate the signs and add no evidence — PROTOCOL item 30,
which names this instruction's own first revision as one of its two instances. The guard returns
them with `is_not_a_second_condition: True` so this cannot be quoted as corroboration.

**No ratio appears anywhere above, and the guard will not compute one.** `ratio_against_control`
raises. The reason is concrete: a ratio against these controls would read 1.59, **41.56** and 3.32,
and the 41.56 is an artefact of seed 116's control being 0.004297 — near zero — rather than a
property of the term. That is exactly the failure §1.3 anticipated when it withdrew the ×2 bar.

### 5.2 Which reading of §1.3's "or" was used, and what the other one says

**Arm-wise, which governs: passed = True, passing arms = [1.0].** Per-seed (lenient):
also True, because at seed 119 the η = 1.0 arm clears where η = 10.0 does not, and at the other two
both clear. The two readings agree here, so nothing turns on the ambiguity in this instance — but
the verdict reports both rather than my choosing silently, because they would have disagreed had
η = 1.0 failed at any seed where η = 10.0 succeeded.

### 5.3 The two reported-not-inferential quantities

`val_effective_rank`, with the credit §1.3 defines — the rise above the control's own rise at the
same budget:

| seed | control | η = 1.0 | η = 10.0 | credit η=1.0 | credit η=10.0 |
|---:|---:|---:|---:|---:|---:|
| 107 | 29.00 | 19.84 | 72.00 | **−9.16** | +43.00 |
| 116 | 39.03 | 35.36 | 54.53 | **−3.67** | +15.50 |
| 119 | 1.62 | 26.57 | 1.18 | +24.95 | −0.44 |

**The arm that passed the primary test lowers rank at two of three seeds.** VERIFY's objection —
that rank rises with budget on its own — is answered by the control column and then cuts the other
way: there is nothing to credit the passing arm with here. Seed 119's control at **1.62** is a
collapsed latent that the term rescues to 26.57, which is the one place the rank story and the
primary story agree.

`val_decoder_r2`, which §1.2 flagged as moving against us:

| seed | control | η = 1.0 | η = 10.0 | online = 1.0 |
|---:|---:|---:|---:|---:|
| 107 | +0.245129 | +0.066540 | −0.008344 | **+0.483104** |
| 116 | +0.111749 | +0.022276 | −0.147560 | **+0.462091** |
| 119 | +0.230789 | +0.099784 | +0.000947 | **+0.500582** |

Monotone in η at every seed, and negative at two of three for η = 10.0. **The term's gain on the
rollout read-out is paid for out of the end-point read-out**, which is report 080 §4.2 at twice the
budget and with a control it did not have.

### 5.4 The floors: no arm is eligible, and one seed came within a single limb

Through `esc016_probe_violations`, the committed conjunction of D-53(b), D-56 and D-64 — rank(z_T)
≥ 12.8, target rank ≥ 12.8, decoder R² ≥ 0.5, rollout R² > 0.3:

| arm | seed | rank | target rank | decoder R² | rollout R² | limbs failed |
|---|---:|---:|---:|---:|---:|---:|
| η = 0.0 | 107 | 29.00 | 57.90 | +0.245 | +0.109 | 2 |
| η = 0.0 | 116 | 39.03 | 66.27 | +0.112 | +0.004 | 2 |
| η = 0.0 | 119 | 1.62 | 3.39 | +0.231 | +0.050 | 4 |
| η = 1.0 | 107 | 19.84 | 18.24 | +0.067 | +0.174 | 2 |
| η = 1.0 | 116 | 35.36 | 20.76 | +0.022 | +0.179 | 2 |
| η = 1.0 | 119 | 26.57 | 17.47 | +0.100 | +0.166 | 2 |
| η = 10.0 | 107 | 72.00 | **5.00** | −0.008 | +0.249 | 3 |
| η = 10.0 | 116 | 54.53 | **1.83** | −0.148 | +0.210 | 3 |
| η = 10.0 | 119 | 1.18 | 1.04 | +0.001 | +0.021 | 4 |
| online | 107 | 6.38 | **12.75** | +0.483 | +0.185 | 4 |
| online | 116 | 6.66 | 12.45 | +0.462 | +0.189 | 4 |
| **online** | **119** | **20.80** | **40.18** | **+0.500582** | +0.213 | **1** |

**Not one configuration clears all four limbs**, so §1.3's "a pass grants no eligibility" is not a
formality here: the passing arm is ineligible for `tab:grn` and the paper must say so.

Two near-misses are worth their own sentence, because a count of failed limbs hides them:

* **The online arm at seed 119 fails exactly one limb**, D-64's rollout bar (0.213, which must
  exceed 0.3). It clears rank, target rank, **and the decoder R² floor at 0.500582** — the first
  time anything in this project has cleared that floor. It is the closest any configuration has
  come to ESC-016 eligibility.
* **The online arm at seed 107 misses the target-rank floor by 0.05**, at 12.75 against 12.8. That
  limb exists because the metric divides by the target's variance, so a decoder score above a
  collapsed target is not evidence — and a near-miss is still a miss, which is why the limb is
  executed rather than eyeballed.

### 5.5 The online arm, now measured where it can be read

§2 re-ran the online term here rather than quoting the nine `cuda` records, because those cross
machines as well as budgets. On matched hardware and budget the comparison is readable, and it does
**not** reproduce the instruction's expectation that "the online term does everything the rollout
term does and more":

| seed | online rollout R² | best rollout arm | control | online rank | best rollout-arm rank |
|---:|---:|---:|---:|---:|---:|
| 107 | +0.185 | **+0.249** (η=10) | +0.109 | 6.38 | 72.00 |
| 116 | +0.189 | **+0.210** (η=10) | +0.004 | 6.66 | 54.53 |
| 119 | **+0.213** | +0.166 (η=1) | +0.050 | 20.80 | 26.57 |

On the rollout read-out the two terms are comparable and the winner alternates by seed. On the
**end-point** read-out the online term is far ahead (§5.3). On **rank** it is far behind. So the
honest summary is a trade-off between two read-outs, not dominance — and the thirty minutes bought
a correction to the premise rather than a confirmation of it. That is what §2 said the arm was for.


## 6. Stage B

§3 gates stage B on stage A being **reported first**, and stage A passes, which authorises it under
§3's first limb. The twelve runs at 80,000 steps are launched after this report is pushed, and their
result is a separate report rather than an edit to this one — §3 is explicit that a stage B pass
following a stage A *failure* is a second test and must be reported as one. Stage A did not fail, so
that clause does not apply here; stage B at 80,000 steps tests §1.3 unchanged, at the next doubling.

Projected from the measured 975.8 s median rather than from a factor: phase 1 is 96.7 % of the run
and doubles with the budget, so **≈1,950 s a run and ≈6.5 Mac-hours for twelve**, against §3's
estimate of 6.6.

## 7. Tests, and two sabotages

Two new files, both written **before** stage A's records existed, which is what makes them a rule
rather than a description of an outcome:

* `latentflow/utils/rollout_budget.py` — §1.3 executed (§2 above).
* `tests/test_rollout_budget_passrule.py` — 10 cases.

`tests/test_rank_ceiling.py` and `latentflow/eval/rank_ceiling.py` are on this branch too but belong
to instruction 107; they are listed here only because they are in the same push. 20 cases.

Full suite: **2519 passed, 7 skipped, 4 deselected in 781.40 s**, exit 0. The 7 skips and 4
deselections are the suite's standing ones; none of the four files above skips.

**Sabotage 1 — the path limb disabled** (`if SMOKE_SEGMENT in ...` → `if False:`):

```
FAILED tests/test_rollout_budget_passrule.py::test_the_path_decides_whether_a_record_may_be_read[results/_smoke/esc016_decode_rollout_fullbudget/x/seed_107.json-_smoke]
FAILED tests/test_rollout_budget_passrule.py::test_a_smoke_record_is_refused_even_though_nothing_else_about_it_is_wrong
FAILED tests/test_rollout_budget_passrule.py::test_the_twelve_existing_records_are_all_under_the_excluded_path
3 failed, 7 passed
```

**Sabotage 2 — "all three seeds" weakened to "any seed"** (`all(...)` → `any(...)`):

```
>       assert v["passed"] is False
E       assert True is False
FAILED tests/test_rollout_budget_passrule.py::test_one_arm_clearing_all_three_seeds_passes_and_names_the_arm
FAILED tests/test_rollout_budget_passrule.py::test_the_arm_wise_and_per_seed_readings_are_reported_apart
2 failed, 8 passed
```

Both restored from copies and re-verified at 10 passed; the module's md5 after restoring matched.

**Two of my own test claims were wrong and were fixed rather than accommodated**, both in the 107
file and both found by the tests failing:

* I asserted the gap between √ρ_xx and a perfect ranker's score **widens monotonically** as the
  agreement falls. It runs 0.004, 0.009, 0.009, 0.014, 0.013 — the last point is smaller than the one
  before it. The test now asserts positivity, a bound, and that the gap is larger at low agreement
  than at high, which is what five figures support. Asserting a trend would have been reading a
  shape into five numbers.
* I passed the expected rank (n−1)/2 = 15.5 into `fraction_beaten`, which takes an integer rank
  because a record's rank is an integer, and the cast truncated it to 15, giving 0.516 rather than
  0.5. The chance line holds **in expectation over the draw**, so the test now averages
  `fraction_beaten` over all n ranks and gets exactly 0.5. That is the thing written.

## 8. Deviations, registers and escalations

- **No deviation.** Nothing was added, dropped or re-scoped: four arms, three seeds, one budget, as
  §2's table sets them out. Instruction 058 §3's "do not add a field, a flag or an arm" is intact —
  `rollout_budget.py` adds a reader, not a field, and no config key or CLI flag was introduced.
- **D-91 is ORCHESTRATOR's row and is flagged, not written** (§3's second half: the row quotes
  figures from the excluded path).
- **No escalation.** The `_smoke` finding is "a bug BUILD can fix" under PROTOCOL §7 and is fixed by
  where stage A writes.
- **ESC-016 moves but does not close.** The online arm at seed 119 fails one limb of the four
  (§5.4). That is a fact for ORCHESTRATOR's register, not a closure BUILD may write.

## 9. What is not done

- **Stage B** (§6), launched after this push.
- **Instruction 107** is next and its two files are already on this branch, tested, with nothing run.
  Two things will need flagging when it runs, both found while stage A was burning: LF-Shoot records
  store the *chosen* plan per episode and not the 32 candidates, so the candidate sets must be
  regenerated by re-planning; and the existing records carry **100 episodes a seed, not the 50** §3
  asks for and prices, so the measured episodes will be a well-defined prefix subset of the
  population the existing control was measured on rather than that population.

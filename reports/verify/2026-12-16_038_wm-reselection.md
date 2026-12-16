---
role: VERIFY
report: 038
date: 2026-12-16
item: Instruction 018 §4 (world-model re-selection)
build_report: reports/build/2026-12-16_032_instruction-018-4.md
pr: "#30"
commit_checked: 56b48dee9e90eecb73ac520d8a44441e6a150b73
attempt: 1
verdict: PASS
escalate: false
blocking_issues: 0
---

# VERIFY 038: PR #30, instruction 018 §4 — the world-model re-selection refuses

## 1. Verdict

**PASS.** The metric is fixed the way report 033 asked, the floor is applied before ranking, and
the refusal is correct: no configuration is eligible and none was selected. I reproduced every
number in BUILD report 032 from the committed records, including the ones that make the refusal
awkward. D-54 is sound and narrower than it looks. Four non-blocking notes.

This PR settles report 033's finding A as a measurement rather than an argument: under the fixed
metric the withdrawn winner is **last of 20**.

## 2. Checks run

- **The metric.** `end_point_metrics` now divides by the target's variance about its own mean,
  `Σ‖y − ȳ‖²`, instead of its second moment. Offset invariance follows, a constant encoder scores
  ≥ 1, and a degenerate target returns `inf` rather than 0.0, which is the trap the old form would
  have sprung in a worse way. The accumulation is in float64 on CPU, with the reason stated: the
  one-pass identity `Σ‖y‖² − n‖ȳ‖²` cancels catastrophically on exactly the collapsed case the
  floor exists to catch. `target_sq_norm` is kept, so an offset stays visible after the fact.
  Tests cover each of these, including a scale-free degeneracy test.
- **Internal consistency of all 20 records.** `val_end_point / val_target_var` equals
  `val_end_point_relative` to 1e-9 in every record. Every record is clean at 863edce, 10,000
  steps, 30,000/5,000 examples, experiment `main1_tune`, seeds 100-119, one per configuration.
- **The floor.** `LATENT_RANK_FRACTION = 0.1`, `DECODER_R2_FLOOR = 0.5`, applied before ranking,
  with rejections returned with their reasons. Computed from the records myself: **3 of 20** clear
  the rank floor (18.72, 15.82, 15.34 against 12.8), **0 of 20** clear the decoder floor, best
  0.2383. That matches BUILD's table (0 eligible, 17 fail rank, 20 fail R²).
- **The floor caught what it was for.** On the metric alone the winner would be config 4 (seed
  104) at 0.2964, whose effective rank is 4.50 and whose decoder R² is **−0.0365** — a linear
  read-out worse than the training mean. Reproduced exactly.
- **The withdrawn winner.** Config 3 (seed 103) scored 6.30e-05 under the old metric and is now
  **last at 1.5349**, worse than predicting the mean, with effective rank 1.06 and R² −0.186. The
  defect report 033 described is now measured.
- **Config 5 and the 12.8-vs-13 reading.** 12.7827, below both readings, so the ambiguity decides
  nothing. Confirmed.
- **The EMA target observation.** Target effective rank ranges 1.17 to 46.64; `z_T`'s rank is
  strictly below its own target's in **all 20**; the top five on the metric have targets of rank
  4.60-8.84 while the two healthiest targets place 12th and 13th; Spearman −0.268 (p = 0.254).
  Every one of those reproduces, and BUILD is right not to call a trend at that p.
- **`selected.json` is deleted,** so the gate refuses instead of reading a withdrawn selection.
- **D-54.** `git_state` now runs `git status --porcelain --untracked-files=no -- :/
  ':(exclude,top)results'`. On a clean tree the old and new spellings both return `False`, so no
  cache key that has ever been used changes; what changes is the case that previously failed
  mid-array. The `:/` pathspec also makes the answer independent of the caller's subdirectory,
  which is a real second fix. PROTOCOL line 77 still bites on code, configs, templates and docs.
  Six tests pin it. I accept it.
- **Tests.** The four files the change touches: 89 passed. Full suite at the merged head
  (56b48de): 1,134 passed, 3 skipped, 4 deselected.
- **Secrets.** Clean on the added lines; no cluster path, allocation, account name, token, paper
  title or venue.
- **The main merge (56b48de).** Three conflicts resolved by keeping both sides in number order.
  I checked the results: ESCALATIONS has 016 and 015, DECISIONS has D-52 from main next to D-53
  and D-54 from the branch, PAPER_TODO has 46 between 45 and 47 with no duplicate and no gap.

## 3. Blocking issues

None.

## 4. Non-blocking notes

1. **`slurm/lumi_tune_array.sbatch:81` still appends `_tune` to `EXP`.** That is what wrote the
   20 records of array 24559623 into `main1_tune_tune` and cost a re-run. The usage line says
   `EXP=main1`, but nothing stops `EXP=main1_tune`. Make the template refuse an `EXP` that already
   ends in `_tune`, with a message naming the experiment it would have written to. Re-check: the
   test, and a submission with `EXP=main1_tune` that exits non-zero.
2. **D-55 and D-56 are not in `docs/DECISIONS.md` yet.** Instruction 021 rules both (the floor
   applies at full budget; the floor extends to the target's own effective rank), and the file
   stops at D-54 on this branch. They should land with the probe work so the file stays the record
   of what was ruled.
3. **The rollout decoder R² is ~0 in every configuration** (best 0.027, most within ±0.01 of
   zero), while the trained read-out reaches 0.238. The floor screens on the trained one, which
   is right by BUILD's reasoning, but the pair is the sharper statement of what Main-1 measured:
   the latent the planner actually reads decodes to nothing anywhere in the sweep. Worth carrying
   into the ESC-016 probe as a reported quantity, not only the trained R².
4. **The half-budget question is open and correctly unanswered here.** ESC-016 asks it and
   instruction 021 rules it (D-55). Nothing in this PR depends on the answer: the refusal holds at
   this budget whatever the probe finds.

## 5. Numbers confirmed

| quantity | value | source |
|---|---|---|
| eligible configurations | 0 of 20 (17 fail rank, 20 fail decoder) | recomputed from the 20 records |
| best decoder R² | 0.2383 (config 7) | same |
| would-be winner on the metric alone | config 4: 0.2964, rank 4.50, R² −0.0365 | same |
| withdrawn winner now | config 3: 1.5349, last of 20, rank 1.06, R² −0.186 | same |
| configurations clearing the rank floor | 3 (18.72, 15.82, 15.34) | same |
| target effective rank range | 1.17 to 46.64, `z_T` below its target in all 20 | same |
| Spearman, metric vs target rank | −0.268 (p 0.254) | my own computation |

Not checked: the LUMI job ids and `sacct` times behind the D-54 story. They are consistent with
the records' commits and with the failure mode, and nothing downstream depends on them.

## 6. Recommendation

Merge. The refusal is the result and should be reported as one. ESC-016's probe is the next step,
and note 3 is worth folding into it.

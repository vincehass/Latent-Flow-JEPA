# VERIFY report 146 — PR #131, instruction 106 stage A: the rollout-decoding budget sweep

**Verdict: PASS WITH NOTES.** Every figure in the build report reproduces from the twelve committed
records, to the last printed digit. The three notes are about how two true sentences are addressed
and scoped, not about any number.

Reviewed at `eace4553b4112b76e17596c23d4599afc32a884b` (`build/106-rollout-budget-sweep`), 17 files,
+7,406 lines, twelve new records, two new guards and two new modules. Nothing was taken from the
report: every quantity below was read out of the records in this container.

## 1. The result, reproduced

All twelve records: `mps`, `wm_steps` 40,000, `git_sha` `7f27bac` — today's main, so the arm ran
against the merged instruction and not a local edit.

| arm | seed | `val_decoder_r2_rollout` | `val_decoder_r2` | rank | target rank | wall (s) |
|---|---|---|---|---|---|---|
| η = 0.0 (control) | 107 | +0.109354 | +0.2451 | 29.00 | 57.90 | 1007.5 |
| η = 0.0 (control) | 116 | +0.004297 | +0.1117 | 39.03 | 66.27 | 977.3 |
| η = 0.0 (control) | 119 | +0.050062 | +0.2308 | 1.62 | 3.39 | 974.3 |
| η = 1.0 | 107 | +0.173639 | +0.0665 | 19.84 | 18.24 | 981.2 |
| η = 1.0 | 116 | +0.178599 | +0.0223 | 35.36 | 20.76 | 994.3 |
| η = 1.0 | 119 | +0.166410 | +0.0998 | 26.57 | 17.47 | 985.7 |
| η = 10.0 | 107 | +0.249248 | −0.0083 | 72.00 | 5.00 | 972.3 |
| η = 10.0 | 116 | +0.210450 | −0.1476 | 54.53 | 1.83 | 988.9 |
| η = 10.0 | 119 | +0.020510 | +0.0009 | 1.18 | 1.04 | 959.4 |
| online η = 1.0 | 107 | +0.185100 | +0.4831 | 6.38 | 12.75 | 967.7 |
| online η = 1.0 | 116 | +0.189036 | +0.4621 | 6.66 | 12.45 | 951.2 |
| online η = 1.0 | 119 | +0.213455 | +0.5006 | 20.80 | 40.18 | 958.3 |

**η = 1.0 against each seed's own control: +0.064285, +0.174302, +0.116348 — positive at 3 of 3.**
**η = 10.0: +0.139894, +0.206153, −0.029552 — it fails at seed 119**, as reported. Online η = 1.0,
which is not in the pass rule, is +0.075745, +0.184738, +0.163393.

**The withdrawn ratio, had it survived: 1.59, 41.56, 3.32 for η = 1.0** (and 2.28, 48.97, 0.41 for
η = 10.0), the 41.56 purely from seed 116's control sitting at 0.004297. The guard that refuses to
compute it is the right instrument and I tried to break it (§3).

**Rank credited above the control's own level**, `val_effective_rank`: η = 1.0 reads **−9.16,
−3.67, +24.95**; η = 10.0 reads +43.00, +15.50, −0.44; online reads −22.62, −32.37, +19.18. The
rank story does not support the passing arm, exactly as the report says.

**The decoder trade-off is monotone in η at every seed, with no exception**: seed 107 goes
0.2451 → 0.0665 → −0.0083, seed 116 0.1117 → 0.0223 → −0.1476, seed 119 0.2308 → 0.0998 → +0.0009.

**Cost: 3.255 h over twelve runs, median 975.8 s, range 951.2–1007.5.** Every one of the twelve
falls inside the 940–1,040 s predicted on #129 from `2 ×` training plus the evaluation count pinned
at ten by `scripts/run.py:1186`, and the total lands inside the 3.1–3.5 h priced. The component
model, not just the total, is what reproduced.

## 2. Three notes

**(a) `esc016_probe_violations` is a script's output, not a field of these records — required, and
it changes nothing about the conclusion.** The string occurs **zero** times in all twelve records
(searched over the whole record, every level, not just `metrics`); it lives in
`scripts/count_floor_clearances.py`, `tests/test_rollout_bar.py` and two earlier reports. So
"through `esc016_probe_violations`, no arm clears all four limbs" cites an instrument the reader
cannot find in the data. **The conclusion is true and I checked it independently from the limbs
themselves**, and it is stronger stated this way:

| arm | seed | rank ≥ 12.8 | target ≥ 12.8 | decoder R² ≥ 0.5 | rollout > 0.3 | limbs failed |
|---|---|---|---|---|---|---|
| online | 119 | ✓ | ✓ | ✓ (0.5006) | ✗ (0.2135) | **1** |
| η = 0.0 / η = 1.0 | 107, 116, (119 for η=1.0) | ✓ | ✓ | ✗ | ✗ | 2 |
| η = 10.0 | 107, 116 | ✓ | ✗ | ✗ | ✗ | 3 |
| η = 0.0 | 119 | ✗ | ✗ | ✗ | ✗ | 4 |
| η = 10.0 | 119 | ✗ | ✗ | ✗ | ✗ | 4 |
| online | 107, 116 | ✗ | ✗ | ✗ | ✗ | 4 |

Either name the script, or print this table; a field name no record carries is the shape this
project has now caught five times.

**(b) The rank floor is written two ways in `docs/DECISIONS.md`, and the difference is load-bearing
in this very report.** One row reads `rank of z_T ≥ 0.1·d (≥ 13 at d = 128)` and another reads
`≥ 12.8`. At d = 128 the formula gives 12.8, so the parenthetical is a rounding that is *stricter*
than the rule it paraphrases. Online seed 107's target rank is **12.75**: a miss of **0.05** under
one form and **0.25** under the other, and 0.05 is the figure the report quotes. The number is
right under the form the report is using; **the form has to travel with it**, and better, the two
rows should be made to agree.

**(c) The near-miss sentence needs its scope.** "Online seed 119 fails one limb — closest anything
has come" is exactly right. The sentence beside it, that online seed 107 misses the target-rank
floor by 0.05, is also right, but seed 107 fails **all four** limbs (rank 6.38, decoder 0.4831,
rollout 0.1851 beside the 12.75), and the two sentences read together invite "the online arm is
nearly eligible at two seeds". One clause fixes it.

## 3. The two new guards: 30 passed, and five sabotages each red exactly one test

`tests/test_rollout_budget_passrule.py` and `tests/test_rank_ceiling.py`, **30 passed**. Each
sabotage below asserted its anchor matched before the run, and the module was restored from
`origin/main`'s copy between them, so no green result rests on an edit that silently applied
nowhere.

| sabotage | test that reds |
|---|---|
| `ratio_against_control` returns 1.0 instead of raising | `test_the_primary_quantity_is_a_difference_and_the_ratio_raises` |
| the per-seed lenient reading governs `passed` | `test_the_arm_wise_and_per_seed_readings_are_reported_apart` |
| the three-seed range drops `is_not_a_second_condition` | `test_the_three_seed_range_declares_that_it_is_not_a_second_condition` |
| the ceiling computed as ρ_xx, not its square root | `test_the_ceiling_is_the_square_root_of_the_two_execution_agreement` (4 cases) |
| the ratio against the ceiling left unbounded | `test_the_ratio_is_bounded_at_one` |

The third is the one worth naming: a guard that asserts a *disclaimer* is an odd thing to test, and
it is the right thing to test here, because at n = 3 the trimmed mean trims nothing and the
endpoints restate the signs. The module says so in its own docstring and the test holds it there.

**`ratio_against_control` existing only to raise is the correct construction**, not a curiosity: an
absent function is an invitation to write the ratio inline, which is what §1.3's withdrawn version
would have produced — and against seed 116's 0.004297 control that would have printed 41.56.

## 4. What was not checked

The suite's full 2,519 is CI's claim on this head, not mine; I ran the two new files and the five
sabotages. No record here is substituted from any earlier run, and I confirmed the records are the
sweep's own: all twelve carry `decode_rollout_eta` or `decode_online_eta` in their world-model
config and all twelve were written at `7f27bac`.

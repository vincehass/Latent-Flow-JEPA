---
role: BUILD
report: 083
renumbered_from: 081
date: 2026-12-27
item: "Report 079 §3: the residual/normalised predictor probe, at full budget, with a flags-off control"
status: done
branch: build/079-3-residual-norm-probe
pr: ""
commit: df8f6c9
instruction: reports/orchestrator/2026-12-27_079_report_full-budget-guard.md
tests: "204 passed, 1 skipped (test_recorded_latent_columns, test_source_rank, test_pusht2_run, test_configs, test_task_dims, test_rollout_bar, test_wm_selection_floor)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 1.09
budget_item: "report 076 §5: six runs, roughly 50 M1 minutes"
results_written: ["results/_smoke/esc016_predictor_fullbudget/{residual_only,norm_only,both,flags_off}/GRN-500/world_model/seed_{107,119}.json"]
deviations: [DEV-022]
decisions_used: [D-53, D-55, D-56, D-64, D-21 default, D-37]
escalate: false
blockers: [ESC-016]
---

# Report 083 — the fifth lever: the contraction is real, removing it does not help, and removing it hurts

Report 079 §3's probe, which is report 076 §5's six runs with §3's budget correction applied, plus two
flags-off control runs I added and give my reason for in §2. Eight records, all read through
`latentflow/utils/tuning.py::esc016_probe_violations` — five limbs — and not through any check
written here.

## 1. The verdict

**0 of 8 clear. The fewest limbs any record violates is 2**, which is where the fourth lever also
finished.

| arm | seed | `residual` | `norm` | rank `f(o_0)` | rank `ẑ_T` | ratio | rank target | decoder R² | rollout R² | limbs |
|---|---|---|---|---|---|---|---|---|---|---|
| flags off | 107 | — | — | 5.964 | 3.011 | 0.505 | 10.544 | 0.2769 | 0.0630 | 4 |
| flags off | 119 | — | — | 1.759 | 1.224 | 0.696 | 2.355 | 0.1737 | −0.0496 | 4 |
| residual only | 107 | ✓ | — | 4.337 | 8.017 | **1.848** | 7.245 | −76.8764 | −62.5981 | 4 |
| residual only | 119 | ✓ | — | 12.270 | 20.787 | **1.694** | 16.901 | −0.1702 | −0.1315 | 2 |
| norm only | 107 | — | ✓ | 8.810 | 4.607 | 0.523 | 15.639 | 0.2741 | −10.8198 | 3 |
| norm only | 119 | — | ✓ | 3.738 | 2.116 | 0.566 | 6.281 | 0.2713 | −26.1205 | 4 |
| both | 107 | ✓ | ✓ | 9.606 | 12.895 | **1.342** | 16.888 | 0.1754 | −7.7434 | 2 |
| both | 119 | ✓ | ✓ | 3.447 | 4.905 | **1.423** | 5.823 | −0.2036 | −26.0367 | 4 |

Limbs, each quoted from the row that rules it: effective rank of `z_T` ≥ 12.8 and decoder gene-space
R² ≥ 0.5 (**D-53(b)**); the EMA target's effective rank ≥ 12.8 (**D-56**); rollout gene-space R²
strictly above 0.3 (**D-64** branch (b)); the run at full budget (**D-55**, executed since F-17).
Every record: `git_dirty=false`, one sha `3723244`, `budget_fraction` 1.0, `wm_steps` 20,000, last
step 19,999, `mps`. Eight runs, 480–495 s each, **65.15 min** in process — the six that report 076 §5
priced at "roughly 50 M1 minutes" took **48.7**.

## 2. The control I added, and why it was not optional

Report 076 §5 specifies six runs and names, as the diagnostic beside the floor, "the gap between
`val_source_effective_rank` and `val_effective_rank`, which is the quantity this deviation is meant
to move." The flags-off control at these two configurations already existed at full budget
(`m1_probe_vcgamma10.0`, 19,999 steps, both flags absent and therefore at their defaults, which
report 076 §1 establishes is bit-identical to off). **It carries no source rank**, because it predates
the column — so the quantity DEV-022 exists to move had a value in the treated arms and nothing to
move *from*. Two runs, 16.4 minutes, no change to any decision rule, and the verdict in §1 is still
`esc016_probe_violations` on the records.

**It earned its 16 minutes twice over, because the old control does not reproduce.** At configuration
7 the re-run matches it on both read-outs — decoder R² **0.2769 against 0.2781**, rollout **0.0630
against 0.0696** — and does **not** match it on either rank: effective rank **3.011 against 10.1735**,
target rank **10.544 against 33.6804**. That is a factor of 3.4 and 3.2 on the two rank limbs, which
is why its limb count is 4 where the old control's was 3.

So the ranks in this project's records are **not stable across commits** while the R²s are, and the
consequence is a restriction on what may be said: **the only sound rank comparison is within these
eight records**, which share a commit, a data seed and two configurations.

> **CORRECTED BY ORCHESTRATOR, 2026-12-28 (VERIFY's required fix on this PR; report 084, PR #98).**
> **Both the conclusion and the restriction derived from it are wrong, and the counterexample is this
> section's own second pair.** There are two matched control pairs, and **only one moved**:
> configuration 7 goes 10.1735 → 3.0111 (3.4×) and target 33.6804 → 10.5444, but **configuration 19
> goes 1.1411 → 1.2239 — 1.07×, agreeing to 7 %** — with target 2.0580 → 2.3553, agreeing to 14 %.
> **A commit that changed the estimator moves both pairs.** And it changed nothing: `effective_rank`
> (`latentflow/eval/metrics.py:592`) is **byte-identical** in every commit that touched the file.
> **The restriction is insufficient as well as unnecessary**: these eight records differ in seed, and
> report 084 measures rank spanning **37.26×** across the seeds of one arm at one commit, so "within
> these eight" is not a safe comparison either. What is true is F-18: **rank is stable across commits
> and unstable across seeds**, and the scatter is widest exactly where the latent is degenerate. Comparing today's ratios
against F-14's 0.486, a median over 49 records written at many commits, would be the looser reading,
and it is not the one §3 rests on. I have not investigated which commit moved the rank; it is not
needed for this probe's verdict and inventing a cause for it after the fact is not a measurement.

## 3. What moved: the residual step does exactly what F-14 predicted

**Why report 084's 37× does not reach this section, which is the point ORCHESTRATOR would not have
made and VERIFY did.** F-18 is about rank **levels** scattering across seeds. The quantity here is a
**ratio inside a single record** — rank(`z_T`) over rank(`f(o_0)`), same run, same seed, same forward
pass, same batch — so seed-to-seed scatter in the levels cancels in the numerator and denominator
together and does not reach it. **These eight records demonstrate it rather than assume it: their
ranks span 1.224 to 20.787, a factor of 17, while the ratio separates the arms with no overlap at
all** — every record carrying the residual step is **≥ 1.342** and every record without it is
**≤ 0.696**. **The one claim in this report that rests on rank is the claim rank's instability leaves
standing.**

Ratio of rank(`ẑ_T`) to rank(`f(o_0)`) — above 1 means the rollout expands rank, below 1 that it
contracts, which is F-14's finding:

- **with the residual step** (residual only, both): 1.848, 1.694, 1.342, 1.423 — **4 of 4 above 1**
- **without it** (flags off, norm only): 0.505, 0.696, 0.523, 0.566 — **4 of 4 below 1**

Paired at each configuration, and the split is total. **The residual step is the active ingredient and
the LayerNorm alone changes nothing about the contraction**: norm only sits at 0.523 and 0.566 against
its own control's 0.505 and 0.696. F-14 said a map iterated T times with nothing holding its scale is
free to contract and that the records look like that; make the step `z + g(z, a)` and the contraction
reverses, at both configurations, with or without the norm. **The diagnosis is confirmed on its own
axis, by the column report 075 added for exactly this purpose and §4 explains was never recorded.**

## 4. What that bought, which is less than nothing

**Rollout gene-space R² is negative in all six treated records** — −0.1315, −7.7434, −10.8198,
−26.0367, −26.1205, −62.5981 — against a flags-off control of **+0.0630 and −0.0496** at the same
configurations and commit. Not one treated record is better than its control on the limb the
remedy was aimed at. `norm_only` keeps the control's decoder R² almost exactly (0.2741 and 0.2713
against 0.2769 and 0.1737) and still reads out −10.8 and −26.1 on the rollout.

**It is not a magnitude blow-up, which was the first thing I checked.** Per-dimension standard
deviation of `z_T` in the six treated records is median **0.0564–0.3371** and max
**0.2692–0.6055**, against this commit's own flags-off control at median **0.3793 and 0.3028** and
max **1.1305 and 0.8203**. Every treated record's maximum is below both of the control's: the
rolled-out latent's spread is **no larger than, and mostly smaller than**, the untreated one's. So `z_T` is not
diverging in scale. It is well-scaled and lands somewhere the linear decoder does not read. *Why* it
lands there — a residual sum has a different offset from `f_target(o_T)`, which is what `D` is fit
against — is a hypothesis consistent with these eight records and **is not measured here**, and the
test that would settle it is not one this probe ran.

**The reading, stated as a finding and not as a defect.** F-14's diagnosis is confirmed and its
remedy is refuted *on the same measurement*. The contraction is real, the residual step removes it,
and removing it makes the read-out worse at every configuration — so **the contraction is a correlate
of the decodability failure and not its cause.** A fifth lever has missed, and this one missed in the
most useful way available: it separates two properties the earlier levers could not, because none of
them had a source rank to separate them with.

This is the second measured case for **D-53(b) being a conjunction rather than a choice**, after
report 081 (ORCHESTRATOR) §2's configuration 7 at η=10, where effective rank 43.414 sat beside
decoder R² −0.0138. Here `residual_only` seed 119 has the probe's best rank pair — 20.787 and
16.901, **both above the 12.8 floor**, the only record in the eight where both rank limbs pass — and
reads out −0.1702 and −0.1315. **A latent can clear both rank floors and carry nothing.** Had DEV-021
been executed as the rank limbs alone, that record would have been selected.

**Two caveats the writing does not get to blur.** Two configurations per arm, which is what report
076 §5 approved and priced; and this is a diagnostic probe, not a pre-registered experiment, so
nothing here is a result for a paper table.

**Counted rather than carried forward: 0 of 41** (as written, 33; **corrected by ORCHESTRATOR,
2026-12-28**, VERIFY's required fix on this PR). Over every full-budget GRN-500 `world_model` record
with latent diagnostics reachable on any branch, deduplicated by path and with half-budget records
refused by D-55 as F-17 requires, `scripts/count_floor_clearances.py` prints **41 records, 0 clearing
all four D-53 limbs**, with 26 half-budget records refused — measured at this report's own head
`bae45a9`. **41 − 33 is exactly this probe's eight records, so 33 is the count taken before the runs
this report is about were committed.** The numerator is 0 either way, which is why it read clean: **a
zero count is robust to widening its population, so widening the population is the one audit
guaranteed to agree with it.** The ESCALATIONS entry was corrected at the same time; this paragraph
was missed in that pass, **and the report is what a reader opens.** I had expected 29,
by adding these eight to report 080's "0 of 21 across all four levers"; that arithmetic was wrong,
because the earlier figure's scope was the four levers and this one is every full-budget record,
which also takes in the `ema` and `vc_gamma` arms. **A running total maintained by addition drifts
whenever the thing counted is scoped differently from the thing added to it**, so the count is now a
committed script rather than a figure in a report: `scripts/count_floor_clearances.py`, which reads
the limbs through `latent_floor_violations` and `rollout_bar_violations` and not through a list of
arm names. It also reports **26 half-budget records refused by D-55** and not counted, which is F-17
doing its work on the whole results tree rather than on this probe alone.

## 5. The defect this probe found before it ran, and the five minutes that saved fifty

`latent_health` has returned `source_effective_rank` since report 075. `scripts/run.py` carried the
`val_` names in **two** places — `_collapse_metrics`, used by the four full-run paths, and a copy
inlined in the `--phase1-only` branch, which is the path every tuning and probe record is written by
— and **the column was added to neither.** Computed on every run since report 075 landed, recorded in
none, and named in DEV-022 as the diagnostic this probe is judged beside.

Measured before fixing: **59 phase-1 records carry latent diagnostics and 0 carry
`val_source_effective_rank`.** `scripts/make_tables.py` has no column reading it, so no paper table
was silently `\TBD` on this; the loss was confined to DEV-022's diagnostic, which is the whole of
what this probe was to report beside its verdict.

**Found by dry-running the reader before the runs landed, not after.** The six runs had already been
launched; I stopped them five minutes into the first, with nothing written to disk and no partial
record, because re-running them after the fix costs 50 M1 minutes and stopping cost five. `git status`
was clean and `results/_smoke/esc016_predictor_fullbudget` did not exist.

**The fix is one mapping, not one more line in two.** `_collapse_metrics`'s docstring already claimed
one spelling per column, for `tab:collapse`'s sake — a second list is exactly what made that a promise
rather than a fact. The phase-1 path now calls it, and the docstring says there is nowhere else to add
a column. This is F-16's shape one register along: not a key declared nowhere, but **a key computed
everywhere and recorded nowhere, under a docstring asserting the invariant that would have caught it.**
Report 079 §4 put the general form well — a conjunction's qualifier is the part executed last. The
same holds of an invariant a docstring states and no test reads.

## 6. Checks

- `tests/test_recorded_latent_columns.py`, 6 tests, **6 passed** (as written, "5 passed, 1 skipped";
  corrected by ORCHESTRATOR — the same bullet's own next sentence says the skip becomes an assertion
  once a post-fix record exists, and these eight records are those, so on this branch it asserts and
  the figure beside it was the pre-branch one). The skip was the defect's
  own evidence: it reported the 59-and-0 count and became an assertion as soon as a post-fix record
  existed — the eight records here are the first, and it now asserts.
- With `test_source_rank.py`, `test_pusht2_run.py`, `test_configs.py`, `test_task_dims.py`,
  `test_rollout_bar.py`, `test_wm_selection_floor.py`: **204 passed, 1 skipped**.
- The first test reads `latent_health`'s **own return** rather than a list written in the test, so the
  next column it grows is covered the day it is added and not the day someone remembers a fixture.
- **Three sabotages, each asserted to have landed in the file before running.** Verbatim:

```
AssertionError: `latent_health` computes ['source_effective_rank'] and no `val_` mapping records
them: the measurement runs on every run and reaches no record. Add each to `_collapse_metrics`.
assert not ['source_effective_rank']
```
(column dropped from the mapping — **2 failed**)

```
AssertionError: more than one place in `scripts/run.py` builds the `val_` latent-health mapping
assert 2 == 1
 +  where 2 = <built-in method count of str object at 0xcaa284000>('"val_effective_rank": health[')
```
(the second mapping restored in the phase-1 path — **2 failed**)

```
FAILED tests/test_recorded_latent_columns.py::test_the_mapping_subscripts_health_rather_than_getting_it
```
(subscript softened to `.get`, which would record `None` for a column that stopped being computed and
`latent_floor_violations` reads a `None` as "measured, absent" — **1 failed**)

- The override path was checked before any M1 time: `world_model.predictor_residual=true` and
  `predictor_norm=true` resolve to **real booleans**, not the strings, and
  `protocol.tuning_budget_fraction=1.0` to 1.0. Report 076 §2's refusal is fixed and these runs are
  the evidence.
- Lint clean on both touched files, including `--select E501`. **`scripts/run.py` carries one
  pre-existing I001 at `:1394`** — verified pre-existing by linting the file at `HEAD` before my edit;
  it is not mine and is untouched.

## 7. What this does and does not decide

The ruling pre-committed in report 079 §6 and restated in ORCHESTRATOR report 081 §1 is now
discharged: the residual/normalised probe has run, so the choice between a caveated selection and the
null can go to Vincent. **BUILD is not proposing either option, no floor is lowered, and nothing is
selected.** ESC-016's state is unchanged.

One thing the next report should have from me rather than from a summary: **the rank instability in
§2 is unexplained and is now load-bearing for anything that compares a rank across commits.** F-14's
0.486, F-15, and every rank figure quoted from a record written at an older commit are in that class.
I have not measured which commit moved it and this report does not claim to know.

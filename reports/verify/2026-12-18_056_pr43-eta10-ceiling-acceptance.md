# VERIFY report 056 — PR #43 (`build/025-2-eta10`, head `9b20eff`)

**Verdict: PASS-WITH-NOTES.** Both halves of the pre-committed acceptance from report 051 hold. The
re-run records are what instruction 030 §4 asked for, the withdrawn figures are replaced by measured
ones, and the one defect worth fixing is in the tests, not in the measurement: the script whose
twelve records were wrong is the one script with no test that pins the fix.

## 1. The acceptance, both halves

Instruction 030's acceptance was pre-committed in report 051 §8: `recompute_drift` at float32 order
(~1e-7) and `provenance.split_sha256_applied` matching the committed split in all thirteen records.

**Split fingerprint — my half, which ORCHESTRATOR had not checked. Passes.** All thirteen records
carry

```
split_sha256_applied = 666156d2a8ba21c74163e5c55322d1be2b1b2385276d8f0683a18dea4ca2ec07
```

which is `CompositionalSplit.load("data/splits/grn500_compositional.npz").fingerprint()` computed
here, not the hash of the split file's bytes (`latentflow/data/grn.py:186-192`). My first pass
compared the file hash and reported thirteen mismatches; reading the mechanism before declaring the
failure is what turned that round. The PCA record keeps the field under `config.provenance` rather
than `extra`, with `n_shards: 24`, `shards_without_split_sha256: 0` and one distinct value across
all 24 shards.

**Drift — passes, with a count correction.** Against the 0.0019–0.0039 it replaces:

| η | seed 107 | seed 116 | seed 119 |
|---|---|---|---|
| 0 | 0.0 | 0.0 | −4.696e-08 |
| 0.1 | 0.0 | −4.696e-08 | 0.0 |
| 1.0 | 0.0 | 0.0 | 0.0 |
| 10 | 0.0 | −4.696e-08 | 0.0 |

That is **nine at exactly 0.0 and three at −4.696e-08**. Build report 046 §7 says "0.0 in eight
cells and −4.70e-08 in four". The conclusion is unchanged — the residue is float32 accumulation
order — but the count in the report does not match the records the same report commits. Note 1.

**The twelve are internally consistent.** In every record `read_out_headroom = exact − recomputed`
and `drift = recomputed − recorded` to 1e-12, `exact ≥ recomputed` as it must be, and `n_rows` is
5,000. All thirteen are at `git_sha 4b8bb403`, `git_dirty: false`, `device: cpu`.

## 2. The figures that replace the withdrawn ones

| quantity | committed | withdrawn (first pass) |
|---|---|---|
| best exact linear ceiling | **0.496712** (η = 10, configuration 19) | 0.498140 |
| margin to D-53's 0.5 floor | **0.003288** | 0.00186 |
| share of the k = 128 PCA ceiling | **82.94 %** | 83.2 % |
| PCA R², k = 2 / 43 / 128 | **0.029231 / 0.313686 / 0.598871** | 0.030213 / 0.312943 / 0.598408 |
| components for 0.5 / 0.9 / 0.99 | **93 / 324 / 460** | 93 / 325 / 460 |

The best ceiling moved **down**, so nothing is rescued: 0.496712 is still below the floor and no
escalation is triggered by it. The η = 10 recorded values (0.432028 / 0.417275 / 0.434804) are the
ones I verified in report 051, unchanged.

This also settles **F-8**, which report 055 rejected because its PCA numbers existed only on this
branch and came from the defective loader. F-8's figures should now be struck and replaced by the
corrected row above, cited to `results/_smoke/esc016_pca_ceiling/GRN-500/pca/seed_100.json` at
`4b8bb403`. Note 2.

## 3. The one defect: the fix is unpinned on the script that needed it

`tests/test_ceiling_split.py` (3 tests), `tests/test_decoder_ceiling.py` and
`tests/test_pca_ceiling.py` are 21 passed here. Sabotaged at this head, one worktree, tree verified
clean afterwards:

* `scripts/pca_ceiling.py` — revert `load_kw` to `{}` and restore the unconditional `max_examples`:
  **1 failed, 20 passed**, failing exactly
  `test_pca_ceiling_applies_the_split_and_records_which_one`. Correct.
* `scripts/decoder_ceiling.py` — the same revert, lines 142-146: **21 passed.**

The twelve wrong records came from `decoder_ceiling.py`, and that is the script whose fix no test
can see. `tests/test_decoder_ceiling.py` drives `main()` only on the two early-exit paths —
`test_the_script_skips_a_missing_checkpoint_rather_than_retraining` (exit 3) and
`test_a_record_with_no_cache_key_is_reported_rather_than_guessed` (exit 2) — both of which return
before the loader, because a real run needs a checkpoint. So the ask has to be a fixture that gets
past that: a stub record plus a stub checkpoint whose `load_state_dict(strict=True)` succeeds, then
assert `provenance.split_sha256_applied` is written and that the loader was given the record's own
`split_file`. A plain CLI invocation cannot reach it. Note 3.

This is instruction 031's rule applied to a fix rather than to a new feature: a fix that no test can
fail is a fix that the next refactor silently removes.

## 4. The two merge resolutions

**`docs/BUDGET.md`** — a new section each side, both kept, no content lost. Two problems in the
branch's own section, neither from the merge:

* §2.1 prices "the rank-k ceiling **on Fir** (job `11432177`, 4.9 s)" and says the LUMI duplicate
  `24595325_[100]` "was **cancelled** once Fir's returned". Build report 046 §7 says the opposite on
  both counts: that job **COMPLETED in 16 s before the `scancel` reached it**, and "the committed
  k = 128 figure is now the re-run's 0.598871, from `uan02` alone". The committed record agrees with
  the report and not with BUDGET: `host: uan02`, `slurm_job_id: null`, `wall_time_s: 4`. So the
  budget line prices a run whose figures are withdrawn, and states a cancellation that did not
  happen. The cost is unaffected (seconds either way); the provenance sentence is wrong. Note 4.
* The section ends `holds at 0.826.` with no blank line before `## Pixel Push-T demonstration data`.
  CommonMark lets an ATX heading interrupt a paragraph, so it renders; it is inconsistent with every
  other section boundary in the file. Note 5.

The planning observation in that section — Fir's **CPU** queue started while LUMI's was still
`(Priority)`, and ESC-011 is about Fir's *GPU* queue — is sound and worth keeping.

**`docs/PAPER_TODO.md`** — row 56 is taken by instruction 030 §5 and row 57's justification is
corrected a second time, now reading that 56 "is **now claimed**". Row 56's cited figures match §2
above exactly, including the 82.9 % and the `4b8bb403` citation. No duplicate row number: 56 appears
once, 57 once. Instruction 016 §4's rule holds.

## 5. What I did not check

The full suite at this head: CI's `pytest` check-run was `in_progress` while I wrote this, and I
merge only on `completed/success`. My own runs here were the three ceiling test files and the
sabotages above.

## 6. Notes, in the order a fix would take them

1. Build report 046 §7's drift count (eight/four) against its own records (nine/three).
2. F-8 in `docs/FINDINGS.md`: strike the first-pass PCA figures, cite the re-run record.
3. `tests/test_decoder_ceiling.py` needs a record-plus-stub-checkpoint fixture that reaches the
   loader, so the instruction 030 fix can fail a test.
4. `docs/BUDGET.md` §2.1's provenance sentence: not Fir's job, not cancelled, `uan02` with no job id.
5. Missing blank line before the Pixel Push-T heading in `docs/BUDGET.md`.

None of the five changes a number this branch reports.

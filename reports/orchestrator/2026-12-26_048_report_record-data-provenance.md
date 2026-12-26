---
role: ORCHESTRATOR
kind: report
report: 048
date: 2026-12-26
item: "047-§2 — a run record identifies its dataset by the bytes it read, not by the name of a split"
status: done
branch: orch/048-record-data-provenance
pr: ""
commit: ""
instruction: reports/orchestrator/2026-12-26_047_instruction.md
tests: "tests/test_record_data_provenance.py (7 new) -> 7 passed; with neighbours -> 132 passed (see §5)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: []
decisions_used: [D-22, D-37, D-53]
escalate: false
blockers: []
---

# ORCHESTRATOR report 048 — the record now says which bytes it trained on

## 1. Outcome (two lines max)

`load_grn_dataset` computes a sha256 of every shard file and one digest over the set, and both GRN
record paths carry the provenance of **both** splits. A training run can now be tied to the dataset
it consumed rather than to the path of a split file.

## 2. The finding this answers, and why it was not a nicety

Build report 076 §6, found by BUILD while checking something else. Its §5 compared nine M1 runs
against the committed MI250X records and found configuration 19 off by **0.0912** in decoder R²
where 7 and 16 agreed to within 0.012 — and could not say whether that was the machine or the
dataset regenerated the previous night, because **the phase-1 record identified its data only by
`config.task.split_file`'s path**. Searching the record for `split_sha256`, `data_root`, `shard` or
`plan_index` returned nothing.

`split_sha256` was never the missing field, and this is the part worth keeping: it says **which
split was applied**, not **which observations were read**. Two datasets generated from the same
graph seed, the same split file and the same admissible rule on different platforms differ in
precisely the floating-point output of the simulator, and agree on every identifier the record
carried.

**VERIFY report 072 sharpened it into the trap this fix must not be read as having closed:**
`config_hash` hashes the config dict, which holds the split file's **path**. Two different datasets
written to the same path hash identically — so the field a reader is most likely to reach for as a
provenance check *agrees across exactly the substitution it looks like it would catch*. That is now
a test (§4), stated in the negative, because an assurance that a check covers a case it does not
cover is worse than no check.

## 3. What changed

**`latentflow/data/grn.py`** — `_bytes_fingerprint(shards)` returns a per-file sha256 and one
digest over the sorted `name:sha` lines, and `load_grn_dataset`'s provenance gains `data_root`,
`shard_names`, `shard_bytes_sha256` and `data_fingerprint`. Cost is one pass over the shards, about
a second for GRN-500's 121 MB, against a run that trains for minutes.

**`scripts/run.py`** — `data_provenance` is built once, next to the loads, from **both** splits, and
is written into the phase-1 record (which carried none) and into the planning record (which carried
`train_data.provenance` alone). The reason both splits rather than training's: every limb of D-53 —
decoder R² and effective rank alike — is measured on validation, so the training bytes cannot
explain the number the floor is applied to. Non-GRN record paths are untouched; they load their own
data and are not what 076 found.

## 4. Tests, and what each is for

| test | what fails if the fix regresses |
|---|---|
| `…the_per_shard_digests_are_the_files_own_sha256` | the digest is of something other than the file |
| `…the_fingerprint_is_stable_across_reloads` | the digest is not a function of the data |
| `…the_fingerprint_moves_when_one_observation_changes` | **the case the fix exists for**: same path, same split, one observation changed by 1e-6 |
| `…both_splits_carry_the_same_fingerprint` | the digest depends on the split rather than the shard set |
| `…config_hash_does_not_catch_what_the_fingerprint_catches` | VERIFY 072's trap: the test asserts `config_hash` is **unchanged** across a dataset substitution and the fingerprint is not |
| `…every_grn_record_carries_the_data_provenance` | a GRN record path written later forgets it (found by key, not line number) |
| `…the_provenance_written_covers_both_splits` | the provenance narrows back to training |

## 5. Deletion checks

```
S1  fingerprint over names and sizes instead of bytes -> 3 failed, 4 passed
S2  phase-1 record drops data_provenance              -> 1 failed, 6 passed  (the wiring test)
S3  provenance carries training only                  -> 1 failed, 6 passed  (the both-splits test)
restored                                              -> 7 passed in 0.95s
```

S1 fails the two tests that are about bytes and, correctly, not the wiring tests. Each sabotage is
caught by the test named for it.

```
tests/test_record_data_provenance.py                                  -> 7 passed in 1.37s
+ test_data_and_wm_training.py test_cipe_wiring.py test_configs.py    -> 132 passed in 34.60s
```

Copied from the runs (`PROTOCOL.md` item 12). **The full suite is not run here** — it is left to
VERIFY at the head that merges, as on #57.

## 6. What is NOT claimed

- **This does not explain configuration 19.** The gap in report 076 §5 stays unattributed: the
  records that exist were written before this field did. It makes the *next* comparison decidable,
  which is the most a provenance fix can do.
- **It does not fingerprint the graph or the simulator**, only the shard set. The graph cache spec
  is already compared field by field in 076 §5 and matched.
- **No existing record is rewritten.** Nothing in `results/` is touched.

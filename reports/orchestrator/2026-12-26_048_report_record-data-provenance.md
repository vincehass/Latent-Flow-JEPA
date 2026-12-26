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

## 7. VERIFY report 073's two required fixes, applied

**(1) The provenance recorded an unanonymised path, into a public repository.** `grn.py` carried
`"data_root": str(Path(data_root))`, and with `$SCRATCH` and `$USER` set as a cluster sets them that
field comes back holding the account name — the exact case `anonymise_path`'s docstring names, and
the first cluster run to write a record would have published it. Worse than a missed call in two
ways VERIFY spells out: `run.py`'s same dict literal writes the **masked** copy three keys away, so
each record would have carried the same string twice, one masked and one raw, and a reader checking
the field called `data_root` would have found the masked one. And nothing caught it: the three files
that mention `anonymise_path` test the function, and no test asserted that a written record holds no
account name.

**Fixed by dropping the field, not by wrapping it**, as VERIFY directed: `data_fingerprint` and
`shard_names` identify the dataset, and the layout is already in `extra["data_root"]`, masked.

The test is written past its instance: `…the_provenance_carries_no_filesystem_path` walks every
string the provenance dict holds at any depth and fails on any containing a separator or `~`. The
field that was wrong is gone; **the next field added is the one this has to catch**, and a test
pinned to `data_root` would not.

**(2) The wiring tests passed with the wiring reverted, which is the more embarrassing of the two.**
One asserted the key appears in each `extra` literal, the other that the assignment covers both
splits. **Neither asserted that the records are given that dict.** Putting `train_data.provenance`
back into both records — the precise regression the fix undoes — left `data_provenance` built,
correct, both-splits, and discarded, with 7 passed. My own sabotage S2 deleted the *key*, which was
caught; the *value* was never under test.

Fixed by asserting the value is the `Name` node, through one level of `**{...}` spreading, with the
reason in the test's docstring: a key is not a value, and a test that checks the name a value was
built under is not checking what was written.

### Deletion checks on the fixes themselves

```
R1  the unanonymised data_root restored to the provenance   -> 1 failed, 7 passed  (the path test)
R2  VERIFY's regression: records get train_data.provenance,
    the both-splits dict built and discarded                -> 1 failed, 7 passed  (the wiring test)
restored                                                    -> 8 passed in 1.54s
```

```
tests/test_record_data_provenance.py                               -> 8 passed in 2.57s
+ test_data_and_wm_training.py test_cipe_wiring.py test_configs.py -> 133 passed in 34.90s
```

**The pattern VERIFY named, and it is the useful part of this cycle:** five reviews, five costumes of
one fault — shape, data, scope, subject, and now **referent**, the name a value is built under
asserted in place of the value written. `PROTOCOL.md` item 12 says a figure is copied from the run
that printed it; this is its form for a test — **assert the thing written, not the name it was
written from.**

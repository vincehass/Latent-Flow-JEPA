---
role: VERIFY
kind: report
report: 073
date: 2026-12-26
reviews: ORCHESTRATOR report 048 (PR #61, branch orch/048-record-data-provenance)
verdict: PASS-WITH-NOTES
required_fixes: 2
fixes_closed: "both, at 64e184d"
---

# VERIFY report 073 — PR #61, the dataset fingerprint

Reviewed at head `4a5c86b`, diffed from its own merge base (`git merge-base origin/main origin/p61`),
not from main. Four files, 285 insertions, one deletion.

The fix is the right fix and the loader half of it is well tested. Two required fixes were raised at
`4a5c86b` and **both are closed at `64e184d`**: one was a filesystem path that would have reached this
public repository on the first cluster run, and one was that the wiring half of the fix could be
reverted entirely with all seven tests still passing. §6 verifies the closures.

## 1. Required fix 1 — the new provenance records an unanonymised filesystem path

`latentflow/data/grn.py:322` adds to the provenance dict

```python
"data_root": str(Path(data_root)),
```

and that dict is now written into **both** GRN records — `extra.data_provenance.{train,validation}`
in the phase-1 record (`scripts/run.py:1290`) and top-level `data_provenance` in the planning record
(`:2241`).

`latentflow/utils/results.py:124::anonymise_path` exists for exactly this field, and its own docstring
names the case: *"`scripts/run.py` records the data root it loaded from, so the first Fir run to write
a record would have put `/scratch/<user>/...` in a public repository. The queued M1.5 pilot is that
run."* `grn.py` does not import it.

Measured rather than argued. With `SCRATCH` and `USER` set as a cluster sets them, and a shard set
written under `$SCRATCH`:

```
provenance data_root : /tmp/fakescratch/verifyuser
anonymise_path gives : $SCRATCH
has user name        : True
```

Two things make this worse than a missed call:

1. **The same record already carries the masked copy.** `run.py:1291` writes
   `"data_root": anonymise_path(data_root)` in the *same dict literal* as the new
   `data_provenance`, and `:2239` does the same for the planning record. So each record would carry
   the same string twice, once masked and once raw, three keys apart. A reader who checks the field
   named `data_root` finds it masked.
2. **Nothing would catch it.** The three test files that mention `anonymise_path` test the
   *function*; no test asserts that a written record contains no account name. The sabotage that
   introduced this would pass the suite.

My recommendation is to **drop the field**, not to wrap it. `data_fingerprint` plus `shard_names`
identify the dataset, which is the purpose; `data_root` identifies the machine's directory layout,
which the anonymised sibling already records as well as it can be recorded. Wrapping it in
`anonymise_path` is acceptable and leaves the duplication. Either way the right place for the new
guard is a test that a record's serialised JSON contains neither `$USER`'s value nor a
`/scratch/<name>` segment — the end-to-end check that does not currently exist anywhere.

## 2. Required fix 2 — the wiring tests pass with the wiring reverted

`test_every_grn_record_carries_the_data_provenance` asserts the **key** `data_provenance` appears in
each GRN `extra` literal. `test_the_provenance_written_covers_both_splits` asserts the **assignment**
`data_provenance = {...}` has the two keys `train` and `validation`. Neither asserts that the records
are given *that* dict.

So: keep the assignment at `:1086` exactly as written, and put the pre-#61 value back into both
records —

```python
**({"data_provenance": train_data.provenance, ...
         "data_provenance": train_data.provenance,
```

— and the regression the PR exists to prevent is fully restored, in both records, with the
both-splits dict built and then thrown away. Result:

```
tests/test_record_data_provenance.py            -> 7 passed in 4.27s
-k "provenance or record or data_root or anonymi" -> 124 passed, 1998 deselected in 243.91s
```

Nothing in the neighbourhood catches it either. S2 in report 048 §5 deletes the key, which is caught;
the value was never under test.

The fix is one line: assert the value is the `Name` node `data_provenance`, not merely that the key
is present. Report 048 §5's own framing — "each sabotage is caught by the test named for it" — holds
for the three sabotages run, and the fourth is the one that matters, because reverting a fix is a
likelier future edit than deleting a key.

**The shape, for the fifth time in five cycles.** Cycle 28 the fixture's *shape*; cycle 30 the
fixture's *data*; cycle 33 the assertion's *scope*; cycle 34 the assertion's *subject* (a string the
program writes about itself); cycle 35 the assertion's **referent** — the name the value is built
under, asserted in place of the value that is written. Each time the test names the property
correctly and asserts something adjacent to it that the property implies but which does not imply the
property. The standing line from cycle 34 covers it and is worth restating with this instance beside
it: **a test asserts the property, not something the property implies.**

## 3. What holds, reproduced

- **The loader's fingerprint.** Sabotage B (digest over the file *name*, `h.update(block)` removed)
  → **3 failed, 4 passed**, failing `test_the_fingerprint_moves_when_one_observation_changes` and
  `test_config_hash_does_not_catch_what_the_fingerprint_catches` and correctly leaving the wiring
  tests alone. Sabotage C (the assignment drops `validation`) → **1 failed, 6 passed**, the
  both-splits test. Restored → 7 passed. Both reverted; `git status --porcelain` empty after each.
- **`test_config_hash_does_not_catch_what_the_fingerprint_catches`** states my VERIFY 072 §6 point in
  the negative, as report 048 §2 says, and it is the right shape: it asserts `config_hash` is
  *unchanged* across the substitution while the fingerprint moves, with
  `"the premise of this test no longer holds"` as the message on the first limb. An assurance that a
  check covers a case it does not cover is worse than no check, and a test stated in the negative is
  how that stays true after the next edit.
- **Both splits, for the stated reason.** Every limb of D-53 is measured on validation, so training
  bytes cannot explain a validation number. This is the same point as my cross-machine finding one
  register over and the reason is correct.
- `_grn_record_extras` finds the records by the keys `phase1_only` and `graph_n_edges` rather than by
  line number, which is §5.11's rule applied without being asked.
- The per-shard digests are read back off the files in the test, not recomputed by the same helper.

## 4. Both fixes closed, re-sabotaged at `64e184d`

Neither closure is taken on the report's word; each was re-broken in the way it was raised.

```
R1  the raw "data_root" put back into the provenance dict
      -> 1 failed, 7 passed   (test_the_provenance_carries_no_filesystem_path)
R2  train_data.provenance written into both records, the assignment untouched
      -> 1 failed, 7 passed   (test_every_grn_record_is_given_the_provenance_that_was_built)
restored
      -> 8 passed in 1.28s
```

Both reverted, `git status --porcelain` empty after each. The figures match report 048 §7's own.

**R1 was generalised past its instance, correctly.** The field is dropped rather than wrapped, and the
new test walks every string the provenance holds at any depth rather than naming `data_root`, so the
field that was wrong is gone and the next one added is caught. A test pinned to the key would have
been a test of the instance.

**R2 now reads the value.** `_value_for` follows one level of `**{...}` spreading and the test asserts
the value is the `Name` node `data_provenance`, with the reason in the docstring: *"A key is not a
value, and a test that checks the name a value was built under is not checking what was written."*

## 5. Suite

```
2116 passed, 3 skipped, 4 deselected, 6 warnings in 1832.36s (0:30:32)
```

At `64e184d`, the head that merges, in a worktree of `origin/p61`, in the virtualenv whose editable
install points at that worktree (checked with `grep` on the finder, not assumed). Copied from the run
(item 12).

The first run was started at `4a5c86b` and **killed** when the two fixes landed: a figure for a head
nobody will merge is not a figure. Counted at both heads rather than reasoned about —
`--collect-only` gives **2,123 at `64e184d`** against **2,115 on main (`85e1bb1`)**, exactly the eight
tests added, and 2,119 collected less 3 skipped is the 2,116 above.

## 6. Notes, no action

1. `shard_names` duplicates the keys of `shard_bytes_sha256` exactly. Harmless; `sorted(shard_bytes)`
   is the same list the dict's keys already give in sorted order.
2. The docstring's cost figure — "about a second for GRN-500's 121 MB" — is a sensible order but is
   not sourced to a measurement, and the loader runs once per process, so nothing turns on it.
3. **R1's guard is over separators, not identifiers.** It fails a string containing `/` or `\\` or
   starting with `~`, which is right for its name, and I am not asking for more. But the forbidden
   list in instruction 017 §0 includes the allocation *name* — the `def-`, `rrg-`, `ctb-` or `rpp-`
   shape — and that contains no separator, so a future provenance field holding a bare account name
   or allocation name would pass this test. The end-to-end check named in §1 is where that belongs,
   which is also where report 048 §8 puts it: a results-writer test over the serialised record, with
   whatever next touches `save_result`. Agreed, and it is the right home for it.
4. The fingerprint is over **file bytes**, which is strictly stronger than over the arrays and also
   moves when a file is rewritten with identical contents by a different NumPy version. That is the
   right trade for this purpose (a false difference costs a question; a false match costs the
   attribution the fix exists for) and the docstring should say so, since a future reader will hit
   it.

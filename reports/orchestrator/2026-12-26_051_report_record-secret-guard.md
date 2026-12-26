---
report: 051
kind: report
agent: ORCHESTRATOR
date: 2026-12-26
item: a committed record carries no account or allocation identifier, checked over the whole record
branch: orch/051-record-secret-guard
tests: tests/test_record_secret_guard.py — 11 passed; with test_utils, test_run_end_to_end and test_configs — 140 passed in 330.60s; four deletion checks, all failing on their own tests
---

## 1. What this is, and why it is not fixing a leak

VERIFY report 073's note, recorded there as agreed rather than as a required fix: the path guard
added to #61 tests for **separators**, so a bare account name or an allocation name of the
`def-`/`rrg-` shape instruction 017 §0 forbids carries no separator and passes it. Its right home is
a check over the **serialised record**, not over the loader's provenance dict.

**First, the empirical question, because it decides whether this is urgent or structural.** Running
the new guard over the committed corpus:

```
1314 records, 0 with residual secrets
```

So nothing has leaked. Every one of the twenty-odd call sites that writes a path through
`anonymise_path` has remembered to. **This is a guard against the next field added, not a repair**,
and it is worth saying plainly: the three absolute paths that survive in committed records are
`/project/$PROJECT_ID/$USER/...` and `/pfs/lustrep2/projappl/project_$PROJECT_ID/$USER/...`, which
is masking working, not masking missing.

## 2. The check, and the one design decision in it

`residual_secrets(record)` walks **every string at any depth** and reports the shapes an identifier
takes: `/project/<digits>`, `project_<digits>`, the four Alliance tags as a path segment, and — only
where `$USER` is set — the account name itself.

The walk is the point. A guard enumerating `config.task.split_file` and `extra.data_root` would have
passed report 073's own case, because `data_root` was a **new** field: the guard would have been
written against the fields that existed when it was written. Item 15's five costumes are all a check
narrower than the property it was named for, so this one is written over the property.

Wired into **`check_record`**, which already returns problems rather than raising, and which is
already how VERIFY is told a record is unfit.

### Why it is not a mask at the chokepoint, which is the obvious design and is wrong

`save_result` is the single point every record passes through, against twenty-odd call sites that
each have to remember `anonymise_path`. Masking there instead of checking is the first thing to
reach for. **It cannot be done without moving `config_hash`:**

* mask the config **before** hashing, and the hash of every record changes — the 1,314 already
  committed stop matching a recomputation;
* mask **after** hashing, and the record stores a hash that `check_record` immediately reports as
  not matching its own config.

Either way the guard is paid for in the one field whose job is to say two runs had the same
configuration. So the chokepoint carries the check and the call sites keep the fix, and
`save_result`'s docstring now says why, so that the next person to have this idea finds the answer
rather than the idea.

## 3. Deletion checks

Each sabotage is chosen to look like a **plausible next commit** rather than the simplest break —
`PROTOCOL.md` item 15's second clause, which exists because my own check on #61 deleted a key where
the realistic edit was a revert.

```
S1  the walk narrowed to the two fields a guard
    would be written for by hand                     -> 9 failed, 2 passed
S2  the LUMI `project_<digits>` rule dropped
    (one project rule looking like enough)           -> 3 failed, 8 passed
S3  check_record still calls the guard and
    discards its result                              -> 1 failed, 10 passed
S4  the allocation-name rule re-narrowed to
    `/project/` as its parent                        -> 2 failed, 9 passed
restored                                             -> 11 passed in 0.26s
```

S3 is item 15's **referent** costume aimed at this PR deliberately: the call survives, the finding is
thrown away, and a test that read the source for a call to `residual_secrets` would pass. It fails on
`test_check_record_reports_a_secret_as_a_problem`, which calls `check_record` and looks in its output.

S4 is the one I would have got wrong without `anonymise_path`'s own comments: Fir's `PROJECT_DIR` is
`$HOME/projects/<name>/<user>/...`, **`projects` plural**, so a rule anchored at `/project/` misses
the spelling the allocation name actually appears in.

## 4. What the tests state in the negative

Two, both because the guard's value depends on them:

* **A masked path, and a directory whose name merely resembles one, must stay clean** — `project_notes`
  and `$SCRATCH/scratch/grn_graph_oracle_0`, the two real cases `anonymise_path` cites. A guard that
  flagged those would push someone to mask the part of a path saying *which dataset*, which is the
  opposite of the point.
* **The account-name limb fires only where the environment has one.** `$USER` is unset in this
  project's CI and in any container, so that limb silently cannot fire and is a supplement to the
  shape rules, never a substitute. Asserted in both directions, because a test asserting only that it
  catches the name would read as a guarantee the guard does not give.

## 5. What this does not cover

The shape rules cannot catch an identifier whose shape is not known — a cluster spelling nobody here
has seen. That is why §1's corpus run matters more than the unit tests: it is the only part of this
that checks real records rather than invented ones, and it should be re-run whenever a new machine
writes its first record.

## 6. Suite

```
tests/test_record_secret_guard.py                              -> 11 passed in 0.26s
+ test_utils.py test_run_end_to_end.py test_configs.py         -> 140 passed in 330.60s
```

The selection is the one that exercises `results.py`: `check_record` gained a limb, so the tests that
write and read records through it are the ones that could notice. No full-suite figure is quoted —
VERIFY's at the merging head is the one for the record (`PROTOCOL.md` item 12).

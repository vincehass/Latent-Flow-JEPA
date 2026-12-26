---
report: 051
kind: report
agent: ORCHESTRATOR
date: 2026-12-26
item: a committed record carries no account or allocation identifier, checked over the whole record
branch: orch/051-record-secret-guard
tests: tests/test_record_secret_guard.py — 16 passed; the three files CI failed, under CI's own USER — 59 passed; with test_utils, test_run_end_to_end and test_configs — 140 passed in 330.60s; four deletion checks, all failing on their own tests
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

## 7. VERIFY report 075's required fix — the walk did not walk keys

**The guard had the fault it exists to catch, one level down.** `_walk_strings` iterated `items()`
and recursed on the **value** only, putting the key in the trail. A key is a string in the record;
the docstring said *every string at any depth*; and a key was never matched against a pattern.

Measured at the level of the guard's purpose rather than on the helper, which is VERIFY's framing and
the right one:

```
/project/<digits> in a value -> test_every_committed_record_is_clean fails
the same secret in a key     -> 14 passed, whole suite green on a record holding an allocation id
```

The account-name limb missed it too.

**It is reachable, and from this very cycle.** `shard_bytes_sha256`, added to the GRN provenance in
#61, is a dict **keyed by shard file name**. Bare names today — a version keyed by relative or
absolute path is the obvious next edit, and a shard set read from `$SCRATCH` would key by it. So the
field the walk missed is precisely the kind the function exists to catch. VERIFY also notes that my
own #61 test is **stricter than the general guard**: its `strings()` helper does `yield from
strings(k)`. I wrote the narrow version second, having written the strict one first, which is worth
sitting with — the guard got weaker as it got more general, in the direction nobody re-checks.

Fixed: keys are yielded, trailed as `<path> (key)` so a finding still says where it is. Corpus
re-run with keys walked: **1314 records, 0 with residual secrets** — unchanged, so no committed
record has a secret in a key either.

```
S5  the walk reverted to values only (VERIFY's sabotage) -> 3 failed, 11 passed
restored                                                 -> 14 passed in 0.28s
```

### Two wording corrections VERIFY is right about

* **`save_result` is not the chokepoint for the check; `check_record` is, and nothing on the write
  path calls it.** §2 said "the chokepoint carries the check", which overstates what exists by
  exactly the distance between a call site and a guarantee — the same mistake this PR is about.
  `save_result`'s docstring now says so plainly and points at the test instead.
* **What covers the records is `test_every_committed_record_is_clean`**, and VERIFY's reason for
  preferring it to a call on the write path is better than my own: it reaches every record **already
  committed**, not only the next one written. The queued note about nothing invoking the guard on the
  write path was dropped on that basis.

VERIFY also confirms §2's trade independently and adds the sharper statement of its cost: either way
the price lands in `config_hash` — the field it had already told me not to trust as provenance.

## 8. CI failed on this PR, and the failure is the guard's own

Five tests red at `aec1814` — `test_run_end_to_end.py` at all four methods and
`test_e5_coordination.py` — all on the same finding:

```
AssertionError: ['host carries the current account name']
```

**A true positive in form and a false positive in substance.** `host` is `platform.node()`, a machine
name this project records on purpose — LUMI's `nid0050xx` is how a run is traced to its node. The
account-name limb is a plain **substring** test, so a short account name that happens to sit inside
the machine name fails **every record that machine writes**, not one field. This project's own CI is
that case: `$USER` is `runner` and the runner VM's name contains it.

**Why I did not see it locally, which is the part worth keeping.** Every local run was
`USER=verifyuser`, the project's convention for a `USER`-less container, and `verifyuser` is not a
substring of this container's hostname (`vm`). So the limb could not fire here however many times I
ran it. **I tested the guard in an environment the guard's own behaviour depends on, and chose that
environment to make the tests run at all.** The reproduction had to be `USER=runner` with a
CI-shaped node name before the fault appeared:

```
USER=runner, host "runnervmabcdef"  -> ['host carries the current account name']
USER=runner, host "nid005012"       -> []
```

Fixed by excluding `host` from the **substring limb only** — the shape rules still run over it,
because an allocation id in a machine name is a real finding whatever the field is called. The
exclusion is named as a field rather than inferred, and kept to one entry, because **every exclusion
here is a place a secret can hide**; `device` carries a GPU model, which is not an identifier, and is
not excluded because nothing has needed it to be.

Two tests state it in both directions, including that `host` still fails on a shape and that the
exclusion is the field `host` alone and not any field holding a machine-like name.

```
tests/test_record_secret_guard.py (USER=runner)                        -> 16 passed in 0.46s
the three files CI failed, USER set as CI sets it                      -> 59 passed in 339.08s
```

That last run is the one that matters: the same environment, the same tests, from red to green.

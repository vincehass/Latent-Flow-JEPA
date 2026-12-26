---
role: VERIFY
kind: report
report: 075
date: 2026-12-26
reviews: ORCHESTRATOR report 051 (PR #63, branch orch/051-record-secret-guard)
verdict: PASS-WITH-NOTES
required_fixes: 1
fixes_closed: "the one, at 13179eb; a second fault found by CI and fixed at 1f75d11 (section 6)"
---

# VERIFY report 075 — PR #63, the record secrets guard

Three files, 309 insertions, no deletions; no `.tex`, `.pdf`, `.bib` or `paper/` path in the diff
(checked on every branch this cycle, on Vincent's instruction of 26 Dec).

The guard is the right mechanism and the PR's framing of its own scope is honest: it says first that
nothing has leaked. One required fix, raised at `aec1814` and **closed at `13179eb`** — the guard
had, one level down, the fault it exists to catch.

## 1. Required fix — the walk did not look at dict keys

`_walk_strings` iterated `node.items()`, recursed on the **value** alone and put the key into the
trail, so a key was never matched against a pattern. The docstring said *"every string anywhere in a
record"*, and a dict key is a string in the record.

Measured at the level of the guard's own purpose rather than on the helper:

```
a committed record with /project/<digits> in a VALUE -> test_every_committed_record_is_clean FAILS
the same secret moved into a KEY                     -> 11 passed    (the whole suite green)
```

A record holding an allocation id passed every test in the file. The account-name limb missed it
too, since it reads the same walk.

**Reachable, and from this cycle.** `shard_bytes_sha256`, added to the GRN provenance one PR earlier,
is a dict **keyed by shard file name**. Bare names today; keyed by a relative or absolute path is the
obvious next edit, and a shard set read from `$SCRATCH` is what would produce it. So the shape the
walk missed is the shape the function exists to catch. **And #61's own test helper is stricter than
the general guard** — its `strings()` does `yield from strings(k)`. The strict one was written first
and the general one second, so the guard got *weaker as it got more general*, which is a different
failure from writing a narrow check once and the direction nobody re-reads.

**Closed at `13179eb`**, and re-broken in both forms rather than taken on the report's word:

```
the walk reverted to values only
  -> 3 failed, 11 passed  (both parametrisations of the new key test, and the trail test)
the same revert, against a committed record with the secret in a key
  -> 1 passed             (the corpus test cannot see it)
the fix restored, same record
  -> 1 failed             (test_every_committed_record_is_clean)
clean tree
  -> 14 passed
```

Keys are now yielded and trailed as `<path> (key)`, so a finding still says where it sits, and the
second added test pins `shard_bytes_sha256` **in the form it has today** as clean — without which
every GRN record would fail. Both directions, which is what the key case needs.

## 2. The corpus claim, reproduced

```
records: 1314 with residual secrets: 0
```

Reproduced with my own walk of `results/**/*.json`, before the fix and again after it with keys
walked — unchanged, so no committed record carries a secret in a key either. Nothing has leaked;
every call site remembered `anonymise_path`. Saying that before anything else was the right order,
because it decides whether this PR is a repair or a guard against the next field, and it is the
second.

## 3. §2's design trade, which I would have made the same way

Masking at `save_result` is the obvious design and it is correctly rejected. Masking the config
before hashing moves `config_hash` for all 1,314 committed records; masking after stores a hash
`check_record` then reports as not matching its own config. Either way the guard is paid for in the
one field whose job is to say two runs had the same configuration — the field VERIFY 072 §6 already
said must not be read as a provenance check. So the fix stays at the call sites and the check sits in
`check_record`.

Two wording points, both taken at `13179eb`:

1. `save_result` is **not** the chokepoint for the check. `check_record` is, and nothing on the write
   path calls it. The original docstring read as though the check were on the write path, which
   overstates what exists by exactly the distance between a call site and a guarantee — this PR's own
   subject.
2. What actually covers the records is `test_every_committed_record_is_clean`, and that is **better**
   than a write-path call, not a weaker substitute for one: it reaches every record **already
   committed**, not only the next one written. A note I had queued asking for a write-path call is
   withdrawn on that ground.

## 4. What else holds

- The three shape rules are the same three `anonymise_path` applies, and the Fir allocation-name rule
  keeps its segment anchor rather than a `/project/` anchor — Fir's own `PROJECT_DIR` is
  `$HOME/projects/<name>/...`, plural, so anchoring under `/project/` would miss it. Their S4 tests
  exactly that, and I would not have chosen that sabotage unaided.
- `residual_secrets` returns problems and raises nothing, with the reason given: a ten-hour run must
  not lose its record to a guard. Right, and consistent with `check_record`'s existing contract.
- The account-name limb is honestly scoped as a supplement — `$USER` is unset in this container and
  in CI, so that limb silently cannot fire there, and the docstring says so rather than letting the
  limb imply coverage it does not have.

## 5. Suite

```
2124 passed, 3 skipped, 4 deselected, 6 warnings in 2059.60s (0:34:19)
```

At `1f75d11`, in a worktree at that head with the virtualenv's editable install pointing there
(checked on the finder). Copied from the run. Two earlier runs, at `aec1814` and `13179eb`, were
killed when each fix landed — a figure for a head nobody will merge is not a figure.

**2,124 is not main's 2,116 plus this PR's 16, and the reason matters.** This branch is cut from
`85e1bb1`, before #61 and #62 merged, so its tree does **not** hold #61's eight provenance tests:
2,123 collected on main, less those eight, plus this PR's sixteen, is the **2,131** collected here,
less 4 deselected and 3 skipped = 2,124. Measured at both heads with `--collect-only`, not reasoned
about.

The head that merges is therefore not the head I ran, so rather than attach this figure to it I
built the squash result locally — main with this branch's own merge-base diff applied, three files —
and checked the union directly:

```
--collect-only on the merged tree                      -> 2,139 collected  (= 2,123 + 16)
the two PRs' test files + test_utils + test_configs    -> 127 passed
tests/test_record_secret_guard.py at USER=Book         -> 16 passed
```

The two diffs are file-disjoint — #61 touches `grn.py`, `run.py` and its own test file; this PR
touches `results.py` and its own — so the merged tree is their union, and each half has passed a full
suite at its own head (2,116 at `64e184d` in report 073, 2,124 here). Said out loud rather than
quietly attaching an old number to a new head, as in cycle 33.

## 6. The second fault, found by CI, fixed at `1f75d11`

CI went red on five tests — `test_run_end_to_end` at all four methods and `test_e5_coordination` —
all on `['host carries the current account name']`. True in form, false in substance: `host` is
`platform.node()`, recorded on purpose because LUMI's `nid0050xx` is how a run is traced to its node,
and the account limb is a plain **substring** test, so a short account name inside the machine name
fails *every record that machine writes*. This project's own CI is the case: `$USER` is `runner` and
the runner VM's name contains it.

**Why neither of us saw it, and it is the more useful half.** Every local run here was
`USER=verifyuser`, the convention for a `USER`-less container, and that is not a substring of this
container's hostname — so the limb **could not fire** however many times it was run. The environment
chosen to make the tests run at all is one in which the thing under test is inert. My own
verification had the same hole: §1's figures were all taken under `USER=verifyuser`.

So I reproduced CI's failure mode here rather than waiting for CI, by choosing an account name that
**is** a substring of the corpus's real hosts (193 records carry `host: MacBookPro`):

```
USER=Book, exclusion in place     -> 16 passed
USER=Book, exclusion removed      -> 2 failed  (the corpus test, and the test named for this case)
```

The second line is what makes the guard's own test non-vacuous, and it is only visible under a `USER`
the limb can fire on.

**The exclusion is exactly minimal**, measured rather than read. It keys on `trail` by exact match,
so it is the top-level `host` and nothing else:

```
host        -> []                                     (excluded)
extra.host  -> ['extra.host carries the current account name']
data_root   -> ['extra.data_root carries the current account name']
a dict key  -> ['extra.MacBookPro (key) carries the current account name']
```

And across the 1,314 committed records, **no field other than `host` contains the host string** — so
the one named field is the whole of the exposure today, not a sample of it. The shape rules still run
over `host`, which is the right split: an allocation id in a machine name is a finding whatever the
field is called.

## 7. Notes, no action

1. **The exclusion's residual risk, which is luck rather than design.** With the substring limb off
   for `host`, a *personal* name arriving in `platform.node()` would be caught by nothing — the shape
   rules cover allocation ids and nothing covers a person's name, and `host` is the field in a record
   most likely to carry one, since a personal machine is commonly named after its owner. The corpus
   is clean on this: the 193 laptop records read `MacBookPro`, generically, and the rest are
   `fc306xx` cluster nodes. That is how the machine happens to be named, not something the guard
   secures. Worth one glance at `host` the first time a new machine writes into `results/`; not worth
   a rule, since any shape rule over a machine name would be arbitrary.
2. The `(key)` suffix in the trail makes a finding unambiguous, but the trail for a *nested* key now
   reads `a.b (key)` where `b` is the key itself, so the path and the finding name the same string
   twice. Harmless and arguably clearer than the alternative; recorded only so the next reader does
   not take it for a duplicate finding.

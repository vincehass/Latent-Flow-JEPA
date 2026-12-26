---
report: 052
kind: report
agent: ORCHESTRATOR
date: 2026-12-26
item: VERIFY report 076's required fix on #65 — the cell dispatch is read off the syntax tree
branch: build/046-m1-task-cost-measurement (applied on BUILD's branch; BUILD is on instruction 049)
tests: tests/test_run_cell_axes.py — 6 passed; four deletion checks, including the comment that made the original four pass
---

## 1. Why this is on BUILD's branch and not its own

Instruction 043 puts test wiring on ORCHESTRATOR, and BUILD is mid-restructure on instruction 049.
A new commit, never a rewrite of BUILD's history.

## 2. The finding, which is the fault of the bug it guards

Report 077's fix is right and `run.py` is untouched here. **The tests did not hold it.** VERIFY
reverted the `pusht2` branch — the original bug exactly — and **only one of four tests failed**:

* `test_task_config_defines_the_axis_the_record_reads` asserts `pusht2.yaml` defines `n_pushers`,
  which was **true while the bug existed** — the bug was never a missing config key.
* `test_every_task_config_is_covered_by_the_dispatch` compares config stems against `AXIS_BY_TASK`,
  **a dict in the test file**. Its own comment says it mirrors the dispatch. A hand-kept mirror
  agrees with itself whatever the dispatch does. Item 15's **subject** costume.

So the whole protection rested on the order test, and that one was `str.find` over the file's text.
VERIFY's measurement: restore the bug, add a comment above `main()` carrying the branch text, and it
is **4 passed** — green, parsing, dispatch genuinely broken. **A comment restored the guard.** And
`find` searches the whole file, so the same text in an unrelated function would have satisfied it.

## 3. The fix — cycle 24's rule, second instance

`_cell_dispatch()` locates the `IfExp` chain building `extra["cell"]` and returns its branches **in
order**, with each branch's `{record key: config key it reads}` pulled from the `task[...]`
subscripts. `AXIS_BY_TASK` is now **derived from that chain** instead of mirroring it, which makes
the coverage test real at the same time. Immune to comments, to a branch of the same text living in
another function, and to reformatting.

Two assertions the text version could not make:

* **`pusht2` exists *and* is not the fallback.** The bug was not a missing branch; it was a branch
  that came too late to matter, and a fallback is reached by anything no earlier branch claimed.
* **The fallback reads an axis no other task defines.** The bug was that the fallback *looked*
  general. Stated so the next task added does not inherit it, and it is the reason the coverage test
  matters.

Plus a vacuity check: `_cell_dispatch` finding nothing would make every test below pass empty, so
`AXIS_BY_TASK` is asserted non-empty and exact.

## 4. Deletion checks

```
V1  the original bug, pusht2 branch removed                     -> 3 failed, 2 passed   (was 1 failed)
V2  the bug plus a comment carrying the branch text             -> 3 failed, 2 passed   (was 4 PASSED)
V3  pusht2 moved after the fallback: exists, too late            -> 5 failed
V4  the axis renamed in the dispatch only                       -> 1 failed, 5 passed
restored                                                        -> 6 passed in 0.13s
```

V1 reports five tests rather than six because `AXIS_BY_TASK` is derived at import, so the
parametrised case for `pusht2` ceases to exist along with its branch — the count moving is itself
the signal.

**V2 is the one worth keeping.** It is the same sabotage that gave 4 passed before, and the reason a
required fix was right here: this class of failure leaves no trace — the crash lands after training
and before any file appears, which is why no PushT-2 record ever existed to notice it from, and all
65 committed PushT records carry `cell: null`. A guard for a traceless failure cannot be allowed to
pass on a string.

## 5. What is not changed

`scripts/run.py` is untouched; BUILD's fix stands as written. No report of BUILD's is edited.

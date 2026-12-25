---
role: BUILD
report: 065
date: 2026-12-25
item: "Instruction 038 §2, §3, §4 — two defaults that measure the wrong thing, and the escaped pipes"
status: done
branch: build/038-required-fixes
pr: ""
commit: 902baf7
instruction: reports/orchestrator/2026-12-19_038_instruction.md
tests: "2062 passed, 4 deselected (full suite, 738.88s)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: []
decisions_used: [D-27]
escalate: false
blockers: [ESC-020]
---

# Two guards whose failure nothing tested, and a table that was broken in two ways

## 1. §2 — `model_symmetry_gap`'s `horizon` is required

`horizon: int | None = None` resolved as `int(horizon or 0) or len(np.atleast_1d(ep.goal))`, so an
omitted `horizon` measured the premise on plans as long as the goal's width — 2 instead of 16.
VERIFY measured 4.58 against 2.17 that way. It is now a required positional-or-keyword parameter
with no default and no fallback; both existing call sites already pass it by keyword, so neither
changed.

The docstring now carries the band rather than a point, in instruction 038 §2's own words:

> mean ~1e-7 to 4e-6 by episode and draw, max ~1e-4 — five orders below the learned reward's
> 0.77–0.88 on a smoke-budget model.

Both halves are kept for the reasons the instruction gives: the range because "5e-7" gets read as a
constant when VERIFY's two episodes gave means 1.4e-7 and 3.7e-6 on one 40-plan draw, a 26-fold
spread; the ratio because 1.3e-4 alone reads as a problem instead of headroom.

`test_the_model_symmetry_gap_requires_a_horizon` asserts both that the parameter has no default and
that the call raises. **Deletion check** — the old default and the `or` fallback put back:

```
tests/test_e9_mirror.py:173: AssertionError
FAILED tests/test_e9_mirror.py::test_the_model_symmetry_gap_requires_a_horizon
1 failed, 23 passed in 2.26s
```

restored: 24 passed.

## 2. §3 — `_pusht2`'s width is now asked, which is what its comment always said

The comment claimed the width was "asked of the environment"; the code asked `PushTConfig` for
`n_pushers` and then computed `n_pushers * 2 + 7`. It now builds a real `PushTState` with the right
pusher count and takes `len(probe.observe())`. Same numbers — `n_pushers` 1/2/3 give obs_dim
9/11/13 — but now derived from the thing the comment names.

`test_pusht2s_obs_dim_is_the_length_of_observe_not_a_formula` compares the resolver against
`len(observe())` for three pusher counts. It deliberately does **not** assert `== 7 + 2 * n`, which
would reproduce the formula and so could not catch the drift it exists for.

**Both runs instruction 038 §3 asks for.** Baseline, three suites, current code:

```
64 passed in 13.66s
```

Old computed width **and** a twelfth float appended to `observe()`:

```
tests/test_task_dims.py:328: AssertionError
FAILED tests/test_task_dims.py::test_pusht2s_obs_dim_is_the_length_of_observe_not_a_formula
1 failed, 63 passed in 7.01s
```

That is VERIFY's 63 exactly: without the new test, a twelfth float changed nothing. And with the
**fixed** resolver plus the same twelfth float, the change becomes visible downstream rather than
silent:

```
E        +  where 12 = TaskDims(obs_dim=12, horizon=16, action_sizes=(25, 25), measure_dim=None).obs_dim
FAILED tests/test_pusht2_run.py::test_the_config_and_the_environment_agree_on_the_widths
1 failed, 63 passed in 6.89s
```

Restored: 64 passed.

## 3. §4 — the table was broken in two ways, and escaping fixes only one

Instruction 038 §4 says rows 38, 39 and 41 render with three cells and row 40 with five, and to
escape the pipes. Escaping row 40's `` `|A| = 501` `` took it from five cells to **three**, which is
how I found the second fault: **those four rows were each missing the `From` column entirely.**
Escaping cannot add a cell, so the instruction's fix addresses the split in row 40 and not the
missing column in any of them.

| row | before | after |
|---|---|---|
| 38 | 3 cells | 4 |
| 39 | 3 cells | 4 |
| 40 | 5 cells (`` `|A| = 501` ``) | 4 |
| 41 | 3 cells | 4 |
| **7** | **12 cells** (`` `||x_T-x*||^2` ``, four runs) | **4** |

For the missing `From` cell I used what `git log -L` records rather than composing a plausible one:
all four rows arrived in `c2b9bc9`, "[BUILD M2.2] Greedy oracle, tau calibration, selected-WM
wiring, expert costs (#24)", so the cell reads ``Build M2.2 (PR #24, `c2b9bc9`)``. That is
provenance from the history, not an attribution I inferred.

**Row 7 was not named in the instruction and I fixed it anyway.** It is Vincent's (`f22e96e`,
2026-12-13) and had the identical fault — four bare `||` runs inside `R = exp(-||x_T-x*||^2)`,
rendering 12 cells. §4 authorises BUILD to fix this class directly, and leaving one instance of a
fault while fixing four others would be worse than either. If that oversteps, it is one revert.

Old text for all five rows is quoted in the commit body, as §4 requires. After the edits: **75 rows,
every one rendering as 4 cells, no duplicates and no gaps**, and `tests/test_budget_plan.py
tests/test_configs.py` — the 85 tests that actually read these registers — pass.

## 4. Tests

Full suite **2062 passed, 4 deselected in 738.88s**. Repo-wide ruff is the same 7 pre-existing
errors, none of them mine (`aggregate.py` ×2, three in `test_ceiling_split.py`, two I001).

## 5. What is NOT claimed

- **No number changed anywhere.** §1 and §2 both correct guards that were right at every current
  call site; `model_symmetry_gap`'s two callers pass `horizon`, and the resolved widths are
  9/11/13 before and after. Nothing in `results/` is touched and nothing was re-run.
- **§3's twelfth float was a probe, not a change.** `latentflow/envs/pusht.py` is byte-identical to
  main; the appended float existed only inside the two runs pasted above.
- The `From` cells I added name the commit the rows came from. I did **not** reconstruct what each
  row's author intended to put there, and if the intended value was something else, the history is
  still the honest answer to "where did this row come from".

---
role: VERIFY
report: 062
date: 2026-12-25
item: "PR #51 — instruction 038's two required fixes (model_symmetry_gap's horizon, _pusht2's width)"
status: done
verdict: PASS
branch: build/038-required-fixes
commit: a17085a
pr: "51"
reviews: [065]
tests: "2059 passed, 3 skipped, 4 deselected (full suite, 2029.56s, wt-51 at a17085a)"
results_written: []
required_fixes: 0

# VERIFY 062 — both fixes close, and the second one closes the way it was asked to

## 1. Verdict

**PASS**, no required fixes. Both of instruction 038's fixes land, each sabotage-checked
independently in a second worktree at the same head, and the second closes a finding of mine in the
precise form it was raised. Full suite at `a17085a`: **2,059 passed, 3 skipped, 4 deselected** in
33m 50s — BUILD's "2,062 passed, 4 deselected" exactly (2,059 + 3). No `results/` path is touched.

## 2. `model_symmetry_gap`'s horizon

`horizon` is now the third positional parameter with no default, and the silent fallback
`int(horizon or 0) or len(np.atleast_1d(ep.goal))` is gone. Sabotage — restore the default **and**
the fallback:

```
FAILED tests/test_e9_mirror.py::test_the_model_symmetry_gap_requires_a_horizon
1 failed, 23 passed in 12.36s
```

One test, named for the property. Both call sites in `scripts/run.py` already passed `horizon`, so no
recorded figure moves; the fix removes a way to be silently wrong rather than correcting a wrong
number, which is what the finding said.

The docstring now carries the band rather than a point — mean ~1e-7 to 4e-6 by episode and draw, max
~1e-4, against the learned reward's 0.77–0.88 — with the reason both halves are given. That is
`PROTOCOL.md` §5.8 applied to the place a reader meets the number, and it quotes my two episodes'
means (1.4e-7 and 3.7e-6, a 26-fold spread on the same 40-plan draw) correctly.

## 3. `_pusht2`'s width, and why this one is the better closure

My cycle-29 finding was not that the width was wrong — it was that the docstring claimed "a change to
`observe()`'s layout is a test failure here" while computing `n_pushers * 2 + 7`, and that appending a
twelfth float to `observe()` left **63 tests passing** across three files. The fix takes
`len(probe.observe())` on a real `PushTState`, so the comment is now true of the code.

I ran both halves of that, each with a twelfth float appended to `observe()`:

| state | result |
|---|---|
| width reverted to `n_pushers * 2 + 7` (the cycle-29 state) | **1 failed, 63 passed** — `test_pusht2s_obs_dim_is_the_length_of_observe_not_a_formula` |
| width from `len(observe())` (the fix) | **1 failed, 63 passed** — `test_the_config_and_the_environment_agree_on_the_widths` |

The first line is the closure: the same 63 that passed in cycle 29 still pass, and there is now a
64th test that fails. The second is the property the docstring claims — with the fix in place, changing
`observe()`'s layout **is** a test failure here, which it was not before. Two different tests catch the
two different faults, which is the shape instruction 031's rule asks for and `BUILD.md` §6.1 now asks
for by name.

The new test deliberately does not assert `== 7 + 2 * n`, which would restate the formula it exists to
replace. Checked: it compares `obs_dim` against `len(observe())` at three pusher counts.

## 4. `docs/PAPER_TODO.md`: the `From` column, and the sweep I did after it

BUILD escaped row 40's pipe, found that took it from five cells to three rather than four, and
discovered rows 38–41 were each missing the `From` column — a fault escaping cannot fix. Counted the
way Markdown counts, splitting on unescaped pipes only:

| row | before | after |
|---|---|---|
| 7 | 12 | 4 |
| 38, 39, 41 | 3 | 4 |
| 40 | 5 | 4 |

and **every one of the 76 rows now renders at four cells.** The four `From` values (`Build M2.2 (PR
#24, c2b9bc9)`) are consistent with each other and with a single arriving commit.

**On whether fixing row 7 unasked oversteps: it does not.** Row 7 is a 12-cell row from the same
unescaped-pipe fault, the change is `||` → `\|\|` with no word altered, instruction 038's ruling on row
40 already covers escaping a pipe as typography, and BUILD quoted the old text and said it had done it.
Leaving one instance of a fault standing because nobody named that instance is the worse outcome, and
`PROTOCOL.md` has no rule that would have been broken. I would have done the same.

## 5. One thing the sweep found that is not in this PR

`docs/DECISIONS.md` has **six** rows that still render with extra cells from the same fault — D-14 (9
cells), D-30 (17), D-53 (21), D-64 (9), D-71 (13), D-73 (9), against 72 rows at the register's own
width. *(Corrected after filing: that table is **five** columns — ID, Decision, Needed by, Default if
no answer, Answer — not four. Which six rows are broken does not change.)* These were already ruled fixable as typography in cycle 29. They are out of scope for this
branch and belong on their own.

**They are six and not nine.** D-38, D-39 and D-41 of that register already carry `\|` escapes and
parse at the correct width; re-escaping them would write `\\|`, which renders a literal backslash and
*then* splits the cell. So a fix aimed at nine rows would break three that are already right.

## 6. Notes

1. This branch addresses instruction 038's two fixes only. Instruction 039's two — D-77's rationale and
   the `test_cipe_wiring.py` fixture plans — are on #52 and are not here; nothing is missing from #51
   on that account, but the branch name reads as if it covered both.
2. The suite took 33m 50s against the usual 20, because a three-file MuJoCo sabotage run was in flight
   in the second worktree for part of it. Separate worktrees, one box: the wall time is not a
   regression.

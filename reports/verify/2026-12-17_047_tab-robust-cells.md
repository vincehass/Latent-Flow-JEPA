---
role: VERIFY
report: 047
date: 2026-12-17
item: Instruction 022 §2 (D-58 to D-61) and VERIFY 042's four notes
build_report: reports/build/2026-12-17_042_instruction-022-2.md
pr: "#39"
commit_checked: b983fd05d0e3201d9160c984230c8cdfcc8e2734
attempt: 1
verdict: PASS
escalate: false
blocking_issues: 0
---

# VERIFY 047: PR #39, `tab:robust`'s cells and VERIFY 042's notes

## 1. Verdict

**PASS.** All four of report 042's notes are addressed, each in the stronger of the two available
ways. The D-59 consistency check instruction 022 §2 asked for is implemented as an **identity**
rather than as a comparison, which is the right difference, and I confirmed it has teeth by breaking
it. No notes.

## 2. The D-59 check, verified and then broken

Instruction 022 §2 asked for "a test that asserts those two cells agree". BUILD did better than
assert agreement: both printed columns name the **same** `RobustCell`, so one run fills both and
there is no second number that could disagree. Checked directly:

```
left   [(0.0, 500), (0.1, 500), (0.2, 500), (0.3, 500), (0.5, 500)]
right  [(0.0, 1), (0.0, 5), (0.0, 10), (0.0, 20), (0.0, 50), (0.0, 100), (0.0, 500)]
shared RobustCell(sigma=0.0, n_demos=500)   — in both halves, appears once in cells()
cells() -> 11 configurations for 12 printed columns
printed keys: success_rate_sigma0.0 | success_rate_demos500
```

`shared_cell()` is derived from the two halves and raises if they do not share exactly one cell, so
a future edit to either axis cannot quietly remove the check. I broke it to confirm: setting
`RIGHT_HALF_SIGMA = 0.1` makes four tests fail, including
`test_the_shared_cell_is_derived_from_the_two_halves_not_written_out` and
`test_the_right_half_is_noise_free_so_d60_only_bites_on_the_left`. Restored and verified clean.

That the shared configuration is trained **once** and printed twice — rather than run twice and
hoped to agree — is also what makes the check worth having, and `cells()` returning 11 for 12
columns is the thing to keep an eye on when the run path lands.

## 3. VERIFY 042's four notes

| note | state |
|---|---|
| 1. `batch()` must set `rows` | fixed; and main now **raises** instead of falling back to `arange`, with a walker test over every dataset in `latentflow/data/`. I sabotaged `pusht_pixel.batch()` to drop `rows`: `test_every_dataset_on_main_sets_rows` fails and names it, 12 others pass |
| 2. `measurement("image")` converted the whole store per batch | fixed: `idx` selects rows **before** the conversion, `frames.shape[0]` replaces `len(self)`. The image path stays callable for E7 rather than being removed |
| 3. generation cost 5.9 ms here against 14 ms | `docs/BUDGET.md` keeps 14 ms; machine-dependent and conservative, which is the right direction for a budget line |
| 4. a `(T, 2)` grid plan would be read as continuous | fixed better than I asked: `plan_kind` is explicit, validated against `PLAN_KINDS`, and the shape inference survives only as the fallback. The docstring says why — "an inference that is only safe because of an unrelated ruling is not a safe inference" |

Note 2's fix is the one I would have got wrong: keeping `measurement()` callable with `idx=None` for
whole-dataset use while making the batch path indexed means the ablation path still exists and the
training path no longer allocates 590 MB a step.

**`measurement` still has no default for `which`**, now that D-58 has ruled it is the state. That is
the right call and the docstring makes the argument: the ruling means the run path passes `"state"`
explicitly, not that a caller may get a reading by forgetting to choose.

## 4. The ruling's paperwork

D-58 gets a DECISIONS entry and a PAPER_TODO row and **no** DEVIATIONS line, because it is a reading
of a pre-registered sentence rather than a gap being filled; D-59 to D-61 are DEV-014. I agree with
that split: "as PushT-2 … with 64×64 RGB observations" changes the observation and nothing else, and
the state measurement is what makes the sentence true as written — reading (b) would silently change
what every pre-registered PushT number means. Nothing was regenerated, because the ruling selects
`end_state`, which was already on disk beside `end_image`: that is the payoff for storing both while
item 1 was open, and it is worth recording as the thing that went right.

## 5. Tests

`test_pusht_pixel_run.py`, `test_pusht_pixel_data.py`, `test_pusht_pixel_eval.py`,
`test_rho_batch_pairing.py`: **89 passed in 8.5 s**. Full suite on the branch head: §6. Author scan
clean; no cluster identifier on the branch.

## 6. Conclusion

PASS. Merging once main is in and CI is green. Item 8's run path is the remaining work and is
correctly not in this PR.

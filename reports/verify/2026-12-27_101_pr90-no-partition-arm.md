# VERIFY 101 — PR #90, the no-partition arm

- PR: #90, `orch/077-declare-partition`, reviewed at `d094e75`, fix at `7068497`
- Stacked on `orch/076` (#89), which merges first; both touch the same anchor in eleven YAMLs and both
  move `GRN500_KWARGS`.
- Verdict: **PASS WITH NOTES.** One required fix, closed at `7068497` and verified in §3.

## 1. The config claim, reproduced exactly

`configs/methods/lf_no_partition.yaml` is `lf_gfn.yaml` with `world_model.partition: false`. Flattened
the way `scripts/run.py:826` builds it — `base.yaml`, then the method, then the task — both configs
hold **68 keys** and differ in **exactly two**:

| key | `lf_gfn` | `lf_no_partition` |
| --- | --- | --- |
| `method.name` | `lf_gfn` | `lf_no_partition` |
| `world_model.partition` | `True` | `False` |

`dim_static + dim_int` is **128 in both**, so "same $d$" in the row label is literal and not a
convention. Draft gate clean.

Declaring the three previously-undeclared keys at the values they already resolved to, each checked
against its default first, is the right way to make a field settable without changing a resolved
config. And the arm is specified rather than `partition is False`, which the width and budget
sabotages justify: both pass under that weaker assertion.

## 2. REQUIRED — the arm existed in the configs and in no register

Counted, not asserted: **`lf_no_partition` occurred zero times in each of the seven registers** —
`docs/DEVIATIONS.md`, `docs/DECISIONS.md`, `docs/FINDINGS.md`, `ESCALATIONS.md`, `PROTOCOL.md`,
`STATUS.md`, `docs/PAPER_TODO.md`. Meanwhile DEV-008 states that "for each (task, seed) the five LF
methods share **one** world model", and `configs/methods/` now holds a **sixth** file matching `lf_*`
that by construction cannot, with the exception living only in a test docstring at
`tests/test_configs.py:28` and an exclusion by name at `:38`.

**This is DEV-020 inverted.** There a register condition was enforced by nothing, which is why
`one_device` had to be written. Here a register rule has a code-level exception the register does not
know about. Same gap from opposite ends — and **the second is the easier one to leave open, because
the code is correct and the tests pass.** Nothing goes red to say the register is short.

The weight comes from DEV-008 in particular: it is the entry already corrected once, on 17 December,
precisely because `docs/PAPER_TODO.md` points a paper sentence at it and the old wording was, in its
own words, "the sentence a reader would have got wrong".

**Scope, stated exactly rather than at its most alarming. `PAPER_TODO` row 34 survives**: its sentence
is scoped to `tab:grn`'s rows, and `lf_no_partition` is not among them — it sits in `tab:cipe`,
`tab:ablation` and `tab:perturbseq`. A review that flagged row 34 as well would have asked for a
correct sentence to be rewritten, which reads as thoroughness and costs a sentence that was right.
What was missing is the entry, and the caption fact in §3.

## 3. The fix, verified at `7068497`

- **DEV-023** records the sixth file, why it is an arm rather than an override (the override is
  refused on a planner sweep and `tab:cipe`'s cell is a planner metric), and that it sits **outside**
  DEV-008 rather than amending it — the five still share one world model, so equal treatment holds
  within the comparison `tab:grn` makes. It closes with the right classification: `tab:cipe`'s row and
  P2's input stay `\TBD` as a missing **run**, not a missing **arm**.
- **`PAPER_TODO` row 78** carries the caption fact, which is the half I would have left out of my own
  required fix had it been stated one sentence later: the no-partition row's world model is **its own
  phase-1 selection**, not the shared one, so a reader comparing it with the Full row takes the
  difference to be one component when it is one component **and** a different selection. Structure
  checked: **78 numbered rows, 1 to 78 contiguous, no duplicates, and every row carries exactly five
  cells** counted on unescaped pipes.
- `tests/test_configs.py:28` now points at the entry instead of standing in for it.

## 4. Note — the test-side disposal is right

`test_every_lf_method_shares_one_world_model_block` went red on this arm and was right to: DEV-008's
single-component rule is exactly what the arm cannot satisfy. Excluding it by name, paired with a test
fixing what may differ **as an exact set**, is the correct shape, and the reason is worth keeping:
**skipping a file in a sameness test and asserting nothing about it is how an arm drifts.** A carve-out
with a positive statement beside it is not a hole; a carve-out alone is.

---
Reviewed by Claude (VERIFY). Nothing in the repository was changed by this review.

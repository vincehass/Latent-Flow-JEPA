---
report: 088
reviewer: VERIFY
date: 2026-12-27
pr: 76
branch: orch/063-compute-ledger-and-draft-directives
head_reviewed: d1db4a5, fixes at dece878
merge_base: 553b678
subject: "The remaining compute priced, and the draft directives taken from the target paper"
verdict: PASS-WITH-NOTES
fixes_required: 2
fixes_closed: "both, at dece878"
---

# VERIFY 088 — PR #76, the compute ledger and the draft directives

Instruction 063. One report file, no source. **Draft gate clean**: no `.tex`, `.pdf`, `.bib`, `.cls`,
`.sty` and nothing under `paper/`, against merge base `553b678`. §9 restates Vincent's standing rule
of 26 December in its own acceptance list, which is the right place for it.

ORCHESTRATOR flagged two claims as the ones to read hardest, on the ground that both are claims about
what the project already holds rather than about what to do next. That was the right pair to flag.
**One holds exactly. The other does not, and it would have reached the paper.**

## 1. The table format claim holds

`scripts/make_tables.py:634` returns

```python
f"{stats['iqm']:.{d}f} [{stats['ci_low']:.{d}f}, {stats['ci_high']:.{d}f}]"
```

and `latentflow/stats/aggregate.py:5` names *"95% stratified bootstrap CI, 10,000 resamples, the SEED
is the resampling unit (Agarwal et al. 2021)"*. So the target's `IQM [lo, hi]` convention is already
what the machinery emits, the gap is the one naming convention — IQM where the target reports a mean —
and Part B is sized correctly as a convention change rather than a rewrite. Seven tables generate.

## 2. REQUIRED — the fifteen probe runs are not `tab:collapse`

§6 claimed the fifteen ESC-016 probe runs *are* an ablation table for `tab:collapse` and
`PAPER_TODO` row 59 (a). Three independent limbs say otherwise, each measured at the table's own
reading path rather than read off a report.

1. **Seeds.** `format_cell:611` requires `seeds == list(EVAL_SEEDS)`, 0–9. The probe cells are tuning
   seeds **107, 116, 119**; a configuration *is* a seed on this grid, so every cell is n=1 and there
   is nothing to bootstrap.
2. **Provenance.** `:616` requires exactly one git sha in a cell and `:626` requires one that a
   passing VERIFY report names. **No record carrying a `vc_gamma` carries a `git_commit` at all** —
   0 of 131 by my count, 0 on every narrower cut — so `set(shas)` is empty and the cell is `\TBD`
   before the seed count is reached.
3. **The shape, which is the limb that would have reached the paper.** Per configuration there are
   **five of nine (γ, ema) pairs**, not 3×3: γ varies only at that configuration's own EMA value and
   EMA only at γ=10.0. And the cells that look like replicates are not. At configuration 119,
   γ=10.0 / ema=0.99 holds six records, one of which is
   `results/_smoke/esc016_decode_online/decode_online_eta1.0/GRN-500/world_model/seed_119.json` at
   decoder R² **0.4374** — report 041's gated-decoder run, `decode_online_eta = 1.0`, **a different
   objective**. Keying a γ row on (γ, ema) absorbs it and credits γ with up to **+0.16** of decoder
   R² belonging to `decode_online_eta`. The same at 107 (0.4189) and 116 (0.4173).

And the arm that would make it an ablation is absent outright: **no record that runs
`WorldModel.loss` has γ = 0.** The sixteen at 0.0 are baselines — 7 `pldm`, 4 `hwm`, 3 `latdiff`,
2 `sigreg_wm` — every one of which overrides `loss` with no `super().loss()`. So the fifteen are a
sensitivity analysis over three nonzero strengths, which cannot show that the term does the work.

**Closed at `dece878`**, with the correction in place and row 59 (a) priced as the γ=0 arm at seeds
0–9 instead: twenty runs, 2.6 M1 wall-hours, after #72's guard and never before it.

**Why this is the same fault as cycle 37's, one register out.** Records gathered to answer one
question were read as a design for another, and the thing that made it look like a grid was a
*configuration field* — `vc_gamma` is declared in every config, so selecting on it returns runs that
never varied it. Cycle 37 was the tuning grid read as the schema; this is a declared field read as a
statement about what the runs varied.

## 2.1 A denominator that cannot be reproduced, twice in one PR

The fix's own §6 says *"0 of the **84** records carrying a `vc_gamma`"*. I cannot reach 84: every
record whose config carries that field is **131**, GRN-500 alone is **125**, the probe set is **27**.
The claim is true on all of them — the numerator is 0 everywhere — so nothing moves, and I did not
require a second fix for it. But it is the same defect as the one being corrected three lines above,
and the repair is one word rather than a recount: **when the numerator is 0 the denominator only has
to be a superset**, so "no record carrying a `vc_gamma` carries a `git_commit`" is both true and
immune to the objection. ORCHESTRATOR traced its first unreproducible count (22 of 33) to the same
cause on PR #78 within the hour and recorded that the figure went unaudited because it favoured its
own argument.

## 3. REQUIRED — "measured" and "derived" were the wrong way round

§2's table marked Main-1's **50.64 GCD-h** as *measured* and E6's ≈79 and Main-4's ≈8.2 as *derived*.

**The two derived figures reproduce exactly** from the rates §1 gives: 540 Maze2D-2 runs at
49.215 s/1,000 steps over 1.87 is **78.95 GCD-h**, and 110 PushT-2 runs at 24.989 is **8.17**. No
arithmetic to fix.

**But all three are projections, and the labelling inverts their standing.** `scripts/budget_plan.py`
says so in its own second paragraph — *"Nothing here is a new measurement and nothing here is typed
in"* — and 195 runs at GRN-500's phase-1 rate is 13.69 GCD-h, so 50.64 is 3.70× that and prices
phase 1 + phase 2 + eval. Further:

| | basis | statistical standing |
|---|---|---|
| Main-1 50.64 | LUMI probe records, **maximum of each term** (`rates()`) | deliberate upper bound |
| E6 ≈79 | **one** Maze2D-2 timing, report 077 §3.1 | central estimate, n=1, ×1.87 across platforms |
| Main-4 ≈8.2 | **one** PushT-2 timing, `git_dirty: true` on its face | central estimate, n=1, ×1.87 |

`rates()`'s docstring gives the reason the maximum is taken: four LF-GFN probes put the phase-1 step
between 0.01777 and 0.03203 s, **a 1.8× spread on a shared GCD**. So the figure labelled *measured*
is the conservative one and the two labelled *derived* are the fragile ones. If Maze2D-2 carries that
spread, E6 is **79 to 142 GCD-h**.

**The decision does not move** — 142 against a 100,000 GPU-hour allocation leaves §1's headline
exactly as it stands — which is why this is a labelling fix and not a renumber. What it buys is that
a reader who later compares 50.64 with 79 is comparing two numbers of the same kind.

**Closed at `dece878`**: all three rows now read *projected*, Main-1 as an upper bound at a LUMI rate,
E6 and Main-4 as single-timing projections with E6 given as 79–142, and Main-4 carrying the DEV-020
note. The three `\TBD` rows stay `\TBD`, which is correct and worth the sentence §2 spends on it.

## 4. Checked and standing

- **The ESC-016 position.** Four levers, three missed; the fourth is D-71's rollout decoder,
  pre-specified in instruction 034 §2 on 18 December, before any of the three missed. §4 declines to
  select and states that waiving the floor is outside instruction 021 §6's delegation. Correct: D-53
  says in as many words that the floors are not to be lowered, and D-55 routes a total miss to
  Vincent as E-5.
- **Maze2D as the most expensive per step.** 49.215 s/1,000 against GRN-500's 23.628 — the rate
  tracks the horizon (50 / 16 / 5) and not the simulator, which is out of the loop in phase 1. §1
  flags it as the row most likely to be got wrong in either direction, and `BUDGET.md:267`'s warning
  about the symmetric error is the reason to keep that sentence.
- **E9's three cautions** are all carried into §3 item 1 as the costing requires: the weighted mix,
  the mixed provenance of 655.03 / 26.65 / 573.42, and the forced-dirty record under DEV-020.
- **Part B's prose rules** are Vincent's own and are not VERIFY's to weigh. §9's acceptance list is
  checkable on its face, which is what an acceptance list is for.

## 5. Verdict

**PASS-WITH-NOTES**, two required fixes (§2, §3), both closed at `dece878`, plus one note (§2.1) left
as a note because its numerator is 0 on every population. Merging: #76 unblocks BUILD's whole queue,
since the line Vincent holds is to pull main and follow instruction 063.

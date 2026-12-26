---
role: VERIFY
report: 065
date: 2026-12-26
item: "PR #55 — ORCHESTRATOR report 044: the projected-rate provenance fix"
status: done
verdict: PASS-WITH-NOTES
branch: orch/043-projected-rate-provenance
commit: 33d1bd3
pr: "55"
reviews: ["orchestrator 044"]
tests: "see section 6"
results_written: []
required_fixes: 1

# VERIFY 065 — the provenance is right and the premise for not fixing the row is false

## 1. Verdict

**PASS-WITH-NOTES**, one required fix. Reviewed as BUILD's work would be, which is what instruction
043 asks for.

The fix itself is correct and the self-criticism in it is the sharpest part: the caveat paragraph
**did** disclose the 60-step basis and called the bias "the safe direction for a budget", and the
defect was that a disclosed qualifier was still too weak for the size of the error. Finding that is
harder than finding an undisclosed one.

The required fix is the sentence the report rests its inaction on:

> **No H100 or MI250X steady-state rate is measured or asserted anywhere in this project.**

That is false. A full-budget, steady-state MI250X phase-1 rate is measured three times, in committed
records, on exactly this work — and `docs/BUDGET.md` says so four sections below the row this PR
corrects. So the row is correctable now, by the machine D-1 and instruction 017 §3 say the paper will
quote, and it does not wait on ESC-020.

## 2. What is verified, exactly

Every factual claim about the record checks out against the file:

| claim in report 044 | `results/_smoke/g1-gpu-cost-probe/grn500/lf_gfn/seed_0.json` |
|---|---|
| `is_projection: true` | ✓ |
| every projected field named `projected_*` | ✓ — 7 distinct fields, all prefixed |
| the `projection_basis` sentence, quoted | ✓ verbatim, including "Assumes the per-step cost does not drift with the step count" |
| "the whole job ran for 128 seconds" | `wall_time_s` 128.408 ✓ |
| 0.2044 s a step → 4,088 s | `projected_phase1_seconds` 4088.112 ✓ |
| 1.37 h a seed | `projected_gpu_h_per_seed` 1.3733 ✓ |
| 0.2044 / 0.02493 ≈ 8× | 8.20 ✓ |

And the judgement calls are right. **No figure deleted** — a blank row is not more honest than a
labelled projection, which is correct and is the opposite of the instinct. **No budget re-derived** —
right, because the direction is known and favourable: the true cost is lower, so every projection
resting on this basis is pessimistic, and a pessimistic budget blocks nothing. **Not an E-4** —
correct on the wording: E-4 triggers on measured GPU-hours *exceeding* 125 % of a budget, and nothing
here exceeds anything. The `--checkpoint-every` help in `scripts/run.py` quoted the rate as flat fact
and now says "the PROJECTED 0.2044 s"; that is the second place the figure leaked out of its record,
and catching it is the kind of thing only the author of the sweep would have thought to grep for.

## 3. Required fix — the measurement exists

`docs/BUDGET.md`, in the section "The full-budget probe that answered it (instruction 021 §1, report
035)":

> Three configurations (7, 16, 19) at 20,000 steps, LUMI jobs 24566384/85/86, **4:37–4:42 each** …
> The estimate above is now measured rather than extrapolated: a full-budget phase-1 task is **4.7
> GCD-min**, against the 4.2 predicted from the half-budget timings.

Those three runs are committed records, and their own in-process wall times are better than the
`sacct` figure:

| record | job | `wall_time_s` | per step |
|---|---|---|---|
| `_smoke/main1_tune/GRN-500/world_model/seed_107.json` | 24566384 | 264.1 | 0.01320 |
| `seed_116.json` | 24566385 | 269.0 | 0.01345 |
| `seed_119.json` | 24566386 | 267.6 | 0.01338 |

**They are the same work as the probe's phase 1**, checked field by field rather than assumed:
`phase1_only: true`, `train.steps` 20,000, `train.batch_size` 256, `task.n_genes` 500,
`task.horizon` 5, `world_model.info_k` 64, `world_model.ema` 0.996 — identical to the H100 probe
record on every one. The only config difference is `vc_gamma` (10.0 against the probe's 1.0), which
changes a loss coefficient and not the cost of a step.

So, mean **0.01335 s a step** on one MI250X GCD:

* A full 20,000-step phase 1 is **266.9 s = 0.0741 GPU-h**, against the row's 4,088 s = 1.136 GPU-h.
* The row is overstated by **15.3×**, not ~8×. The 8× figure comes from the M1, and understates the
  error precisely because a laptop is slower than a GCD — 0.02493 / 0.01335 = 1.87×, which is the
  factor between the two estimates of the same error.
* These are in-process wall times covering the data load and `measure_latent()` as well as training,
  so 0.01335 is an **upper** bound on the per-step cost and 15.3× is a floor on the overstatement.

**What I am asking for, and what I am not.** Replace the row's basis with the measured MI250X figure,
naming the three jobs and that the wall time is in-process and inclusive; keep the projected figure
beside it with its provenance, exactly as this PR has done, because the H100 projection is still the
only thing resting on an H100 and the two should be readable together. I am **not** asking for the
budgets to be re-derived in this PR — §2's reasoning about pessimistic budgets holds, and a
re-derivation is a separate, larger change that wants its own branch and its own report.

The sentence to drop is the one that says the measurement does not exist. "No **H100** steady-state
rate is measured anywhere in this project" is true and worth keeping; the MI250X half is not.

## 4. Why this matters beyond one row

The row said "measured" when it meant "projected". The fix says "no measurement exists" when one
does, in the same file. Both are the same failure — a claim about provenance made without checking
the provenance — and the second was made while fixing the first, by the person who had just read
that file closely enough to find the first. That is worth saying plainly because it is the argument
for instruction 043's own rule that ORCHESTRATOR's work gets reviewed like BUILD's: the fault is not
carelessness, it is that nobody checks their own register twice in one pass.

It also cuts against ESC-020 as a blocker here. The closed machine is needed for *new* measurements;
it is not needed to read three that are already committed.

## 5. Notes

1. `PROTOCOL.md` §5.8's statement in the new subsection — "60 steps is the n here, and a per-step
   training cost has warm-up, cache and batch-shape terms that make it the wrong n" — is the correct
   reading of the rule and sharper than the rule's own wording, which asks for the n to be *stated*
   rather than for it to be *adequate*. If that distinction is worth making standing, it belongs in
   §5.8 rather than in a budget note: stating an n does not license an n.
2. The report cites `docs/PAPER_TODO.md` row 3 as already making the paper's hardware line wait on
   the final timing runs. Checked, and true — with the caveat I raised on #51 that row 3's own stated
   precondition ("once M1.5 files the deviation") is stale.
3. Nothing in `results/` is touched, and no figure in the table changed value.

## 6. Tests

This branch changes three characters of behaviour-free help text in `scripts/run.py` and one
register. I ran the full suite at **#54's** head rather than this one and report it there; for this
branch I ran `tests/test_budget_plan.py tests/test_configs.py` at `33d1bd3` — **85 passed**. If the
required fix lands as a `BUDGET.md` edit only, that subset is the right check for it; the register
has no test that reads the row's prose, which is why two wrong provenance claims in a row went
unnoticed by anything but a reader.

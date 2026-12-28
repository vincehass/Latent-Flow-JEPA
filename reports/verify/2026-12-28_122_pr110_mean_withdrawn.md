# VERIFY report 122 — PR #110, withdrawing `mean` from instruction 089

- **Branch / head reviewed:** `orch/097-089-mean-withdrawn` at `50802de`
- **Carries:** ORCHESTRATOR report 095, DEV-029, `PAPER_TODO` row 85
- **Verdict: PASS WITH NOTES, two required fixes.** The withdrawal is correct and both of BUILD's
  items hold. The fixes are in the replacement and in a description.

A withdrawal is the hardest thing to review, because the conclusion is already conceded and the
reviewer's work is all in what the correction *puts in place*. Both fixes are there.

## 1. Item 1 is confirmed, independently and on the code

`configs/methods/` holds thirteen files and **no `mean.yaml`**. `BASELINES` is
`("hwm", "sigreg_wm", "pldm", "latdiff", "dino_wm", "dino_wm_warmup")`. The only `mean` that is a
method name anywhere is `scripts/run_perturbseq_prediction.py:47` —
`METHODS = ("lf", "lf_no_partition", "gears", "mean")` — a **Perturb-seq prediction** baseline whose
table columns are DE-gene F1, PDS and MAE. So reading `Row("Perturbation mean", "mean")` as a
PushT-2 planner was a misreading, BUILD was right to refuse to create one, and the correction
belongs in instruction 089 itself and not only in a report. All of that is done.

## 2. REQUIRED — `success_rate_noop` is the substitution the withdrawal exists to correct, one quantity over

This is the question the instruction asked me to check, and the answer is: **yes, a convenient
quantity has been put where a missing one should be.** The evidence is a count.

`success_rate_noop` occurs in **74 records** across all of `results/` — PushT-2 `lf_cem` 62,
PushT-2 `lf_gfn` 11, Maze2D-2 `lf_gfn` 1 — and takes **exactly one distinct value, `0.0`, in all
74**. The figure in the instruction reproduces exactly.

**But a floor that takes one value in every record cannot discriminate between any two methods.**
That is #86's `below_bound` shape — a validity line read as a finding — and here it is stronger than
that, because `0.0` is not an empirical outcome that happened to repeat: a no-op plan leaves the
block where it started, success requires the block within a radius of the goal, and the generator
draws block and goal independently, so the no-op rate is `0.0` by construction up to a coincidence
nobody has seen. **"Our planner beats the no-op" is therefore satisfied by any arm with a single
success, which is not a floor a reader checks; it is a floor no method can fail.**

The floor item 1 was actually reaching for is the one the GRN-500 result makes unavoidable: **a
uniform random plan**. On GRN-500 that control is the strongest thing the project has, and
LF-Shoot does not clear it. The PushT-2 analogue does not exist: `success_rate_random` and
`success_rate_uniform` occur **0 times** in `results/`, and the only success key PushT-2 records
carry is `success_rate` (73 records). So the withdrawal replaces a baseline that was never a
planner with a floor that cannot be failed, while the floor whose absence would actually change a
reader's mind is unmeasured on this task.

**Fix: state in DEV-029 that `success_rate_noop` is `0.0` in all 74 records and is a validity line
rather than a floor, and name the uniform-random-plan success rate as the floor PushT-2 is missing**,
with the GRN-500 control as the precedent. It does not have to run in this PR. It has to stop being
described as the floor already in hand, because the next reader will cite it as one.

## 3. REQUIRED — "the five LF planners at 4 each" is right in count and wrong in membership

Measured over all thirteen method configs, parsed rather than grepped:

| grid size | files |
|---|---|
| 2304 | `pldm` |
| 144 | `world_model` |
| 36 | `hwm` |
| 24 | `latdiff` |
| 8 | `sigreg_wm` |
| 6 | `dino_wm`, `dino_wm_warmup` |
| 4 | `lf_cem`, `lf_gfn`, `lf_gfn_product`, `lf_joint`, `lf_no_partition` |
| **none at all** | `lf_shoot` |

`sample_configs` draws without replacement and so returns `min(20, |grid|)`; **eight** files are
under 20 with `lf_shoot` named separately, which is the instruction's count and it is exact.

**The membership is not.** `LF_METHODS` is `("lf_gfn", "lf_gfn_product", "lf_joint", "lf_cem",
"lf_shoot")` — written identically in `scripts/wm_cache_plan.py:52` and `scripts/budget_plan.py:33`.
So the five LF planners are those, and `lf_no_partition` — the fifth file at 4 — **is not one of
them**; it is the no-partition ablation. Four of the five planners have a grid of 4 and the fifth,
`lf_shoot`, **has no search space at all**.

This is report 093's shape — a correct count carrying a wrong membership, inside a correction, where
it reads as checked — and here the true statement is sharper and more useful than the written one.
As written, a reader concludes every LF planner was tuned over four configurations. In fact
**`lf_shoot` was tuned over none**, and `lf_shoot` is the arm that carries Main-1's ten seeds and the
random-plan comparison. That is a disclosure the paper needs in its own right, not a footnote to a
sampler's arithmetic.

**Fix: "four of the five LF planners draw 4 configurations; the fifth, `lf_shoot`, declares no
search space, and `lf_no_partition`, which also draws 4, is an ablation and not one of the five."**

## 4. Confirmed, no fix — `lf_shoot`'s empty search space is recorded as a question

Right call, and the reason is worth keeping: whether an empty space is a defect or a description
turns on whether LF-Shoot has anything to tune, which is a protocol question and not a measurement.
Recording it as a question rather than guessing is the behaviour #90 asked for. Note for whoever
answers it: `docs/BUDGET.md:11-14` already prices "the tuning sweep, five LF methods" at 65 runs on
the assumption that each draws its own 20, so the answer changes a budget row as well as a caption.

## Verdict

**PASS WITH NOTES.** Merge once §2 and §3 are in. Neither needs a run; both are sentences in
DEV-029 and in instruction 089, and both are in the project's favour as disclosures.

---
_Generated by [Claude Code](https://claude.ai/code)_

---

## Addendum, 04:30 UTC — §3's table is wrong about `lf_shoot`, and the error was my arithmetic

§3 reports `lf_shoot`'s grid as **none at all** and prints it as 0. **It is 1.** Measured against
the code rather than against my own table: `sample_configs({}, 20, seed=0)` returns **one**
configuration, `{}` — the empty one — because an empty product is 1 and `min(20, 1)` is 1, against
4 for `lf_cem` and 8 for `sigreg_wm` on the same call. The instruction's correction of this report
is right.

The fault is mine and it is in the instrument, not the reading: my probe computed `n if space else
0`, which **hardcodes zero for an empty search space** instead of computing what the sampler
returns. Nothing in `sample_configs` was consulted for that row. It is this project's recurring
fault one step further along — not a field read at a name somebody invented, but a **value**
invented for a case the probe did not ask the code about — and the tell was available: the row was
the only one in the table whose number came from my `else` branch rather than from a product.

**§3's conclusion survives and needs one word changed.** `lf_shoot` — the arm carrying Main-1's ten
seeds and the random-plan comparison — was tuned over **one** configuration, the defaults, not over
four and not over none. That is still the disclosure §3 argues for, and "one, the empty
configuration" is more precise than "none" in the direction that matters: there *was* a tuning run,
it just had nothing to choose between.

§3's membership finding is unaffected: `LF_METHODS` is
`(lf_gfn, lf_gfn_product, lf_joint, lf_cem, lf_shoot)` and `lf_no_partition` is not among them.

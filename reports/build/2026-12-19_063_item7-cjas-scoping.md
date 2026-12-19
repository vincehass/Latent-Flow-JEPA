---
role: BUILD
report: 063
date: 2026-12-19
item: "Instruction 020 item 7 (M2.2) — CJAS is not blocked: D-16 already settled it, and the budget row it needed"
status: partial
branch: build/034-1-esc016-probe
pr: ""
commit: 567c56b
instruction: reports/orchestrator/2026-12-16_020_instruction.md
tests: "2060 passed, 4 deselected (full suite, 714.57s) — unchanged; this report adds no code"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "M2.2"
results_written: []
deviations: []
decisions_used: [D-16, D-22]
escalate: false
blockers: [ESC-016]
---

# CJAS is not blocked, and I was wrong to say it was

## 1. The correction

I have been carrying an open question — "the CJAS call site: shared plan vs per-method plan" — and
reporting CJAS as blocked on it, most recently in reports 060 §7 and 062 §3. **That question was
answered on 2026-12-12, by me, as D-16.** It is in `docs/DECISIONS.md` and settles every part of it:

* **One row per sub-action slot** (`N·T` rows), each row `x_T(plan with slot k moved to its
  alternative) − x_T(plan)`.
* **The alternative** is the no-op for a knockout slot, and a knockout of gene 0 for a no-op slot.
* **Base plans are drawn from a fixed, method-independent distribution from the evaluation seed**,
  so the simulator Jacobian is computed **once per seed and shared by all 9 methods** — "cheaper,
  and it compares every method at the same points, which equal treatment requires".
* Common random numbers for the base and every perturbation.

D-16 even priced it: 6 rollouts per start state, ≈5.4 CPU-h per seed, ≈54 CPU-h for ten.

So there was never a call-site ruling to wait for. The figures I had been quoting alongside the
question (57.5 vs 1,208 CPU-h) were also not quite anything: **57.5 is E5's plan spread at β=16**
from report 056 §4, an unrelated number, and 1,208 appears in no report. The real figures are below
and they do reproduce D-16's.

What report 033 §2 said is the thing that is actually true, and I had folded it into the wrong
story: *"CJAS is not only a call site. It is a finite-difference simulator Jacobian over 1,000 test
start states … so it needs a `docs/BUDGET.md` row before it runs, not just wiring."* A missing
budget row, not a missing decision.

## 2. The cost, counted rather than assumed

`latentflow/eval/metrics.py::finite_difference_jacobian` already implements D-16 (it was written
for it). Driven on GRN-500's plan shape with a counting stub:

```
plan shape (5, 1) -> Jacobian (5, 500) from 6 rollouts
alternative == plan everywhere: 1 rollout (the base only)
```

So **6 simulator rollouts per start state**, counted from the implementation, not inferred from the
shape. With `app:metrics`'s 1,000 start states and the **3.5358 CPU-s per rollout measured over
61,297 plans** on Fir (`docs/BUDGET.md`, D-22 top-up):

| reading | per seed | ten seeds |
|---|---|---|
| **shared across method rows (D-16)** | **5.89 CPU-h** | **58.9 CPU-h** |
| recomputed per method row (21 rows) | — | 1,238 CPU-h |

58.9 against D-16's ≈54 is the same arithmetic at a later per-rollout figure, not a new estimate.
The second row is what D-16 exists to rule out; I give it only so the budget row can say why the
first one is the one being paid.

**`docs/BUDGET.md` now carries that row**, which is what report 033 asked for and what was genuinely
missing. Both numbers in it are composed from measured quantities — the counted rollouts and the
measured per-rollout cost — and the row says so rather than presenting them as a measurement of
CJAS, which nobody has run.

## 3. What remains, and why I stopped here

CJAS needs three things, none of them a decision:

1. **A generating script** for the per-seed artifact: 1,000 start states, their base plans and
   alternatives, and the simulator Jacobians, written as an `.npz` (1,000 × 5 × 500 floats is
   ≈10 MB per seed, so the greedy oracle's JSON-record pattern fits the provenance but not the
   array) plus a small record carrying the cost and the graph fingerprint.
2. **A read-back** following `load_calibration`'s contract exactly: absent artifact returns `None`,
   the metric is left out, and the cell stays `\TBD`. No default — ESC-009's rule.
3. **The wiring**: the *model* Jacobian is also a finite difference, since the actions are
   discrete, but through the world model rather than the simulator, so it is cheap. The one
   property that matters is that it is evaluated at **the artifact's own base plans and start
   states**, not at freshly drawn ones — otherwise the two Jacobians are linearised at different
   points and the cosine is meaningless. That is the thing to sabotage.

I stopped before building it because it is a new script, a new loader and a runner change, which is
the size of each of tonight's three completed items, and because the correction in §1 is worth
landing on its own: anyone reading reports 060 or 062 would otherwise keep treating CJAS as waiting
on a person.

## 4. What is NOT claimed

- **No CJAS number has been measured**, and no simulator Jacobian has been generated. §2 is a
  rollout count and an arithmetic composition of it with an already-measured per-rollout cost.
- **Nothing was submitted.** The Fir master connection is not open, and the standing hazard forbids
  submitting to LUMI while jobs are PENDING — three still are (`24609305_[0]`, `24608085`,
  `24608084`, all `PD (Priority)`, unchanged all session).
- **No code changed in this report.** The suite figure in the frontmatter is report 062's, carried
  forward unchanged and labelled as such.
- D-16 is **not** re-opened or amended. I am recording that I failed to apply a decision I had
  already made, not revisiting it.

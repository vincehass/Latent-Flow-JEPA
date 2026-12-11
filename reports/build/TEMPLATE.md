---
role: BUILD
report: NNN                 # 3-digit counter in reports/build/, never reused
date: YYYY-MM-DD            # America/Toronto
item: B0.1                  # one item ID (list several only if the PR covers several)
status: done                # done | in-progress | blocked
branch: build/B0.1-slug
pr: "#NN"                   # "" until opened
commit: abc1234             # head of the branch when this report was written
instruction: reports/orchestrator/YYYY-MM-DD_NNN_instruction.md   # "" if none yet
tests: "19 passed"          # `pytest -q` one-liner
fir_job_ids: []             # every Slurm job this item used
gpu_hours_requested: 0
gpu_hours_used: 0           # from sacct; 0 for M1-only items
budget_item: "-"            # docs/BUDGET.md row, "-" if not GPU-budgeted
results_written: []         # results/**/seed_k.json paths committed in this PR
deviations: []              # docs/DEVIATIONS.md ids
decisions_used: []          # e.g. [D-1 default, D-7 answered]
escalate: false             # true if an ESCALATIONS.md entry was added
blockers: []                # item IDs or escalation ids blocking this item
---

# BUILD report NNN — <item ID>: <short title>

## 1. Outcome (two lines max — ORCHESTRATOR reads this first)

## 2. What was done
- Bullets tied to the item's "Done when" column in `prompts/BUILD.md` §4.

## 3. Acceptance criteria
| Criterion (from the plan) | Evidence | Met |
|---|---|---|
| … | command output / file path | yes / no |

## 4. Numbers
Every number with the committed file it came from. No number without a path.

| Quantity | Value | Source file |
|---|---|---|
| … | … | `results/…/seed_0.json` |

(If the item produced no numbers, say so in one line.)

## 5. Tests
| Test | What paper statement it protects | Result |
|---|---|---|
| `tests/…::…` | eq. (wmloss) / Prop. `prop:tb` / — | pass |

## 6. Compute
Requested vs. `sacct`-measured GPU-hours, job IDs, and the `docs/BUDGET.md` row updated.

## 7. Deviations, decisions and escalations
- Deviations: `docs/DEVIATIONS.md` entries added (or "none").
- Decisions used: which `docs/DECISIONS.md` default or answer.
- Escalations: `ESCALATIONS.md` entries added (or "none").

## 8. What is next, and what is blocked
Next item BUILD starts, and anything waiting on VERIFY, Fir or Vincent.

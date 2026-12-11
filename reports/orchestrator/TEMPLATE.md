---
role: ORCHESTRATOR
report: NNN
date: YYYY-MM-DD
to: BUILD                   # BUILD | VERIFY | BOTH
items: [M1.3]
based_on: [reports/build/..., reports/verify/...]
deadline: YYYY-MM-DD
gpu_hour_budget: 0
---

# Instruction NNN

## For BUILD
- Item(s), acceptance criteria (numbered, checkable), budget, deadline.

## For VERIFY
- What to check with priority, any extra tolerance or spot re-run.

## Schedule and budget status
- On track / slipping by N days; GPU-h used vs plan.

---
role: VERIFY
report: NNN                 # 3-digit counter in reports/verify/
date: YYYY-MM-DD
item: M1.2
build_report: reports/build/YYYY-MM-DD_NNN_M1.2.md
pr: "#12"
commit_checked: abc1234     # exact SHA verified
attempt: 1                  # 1, 2 or 3 for this item
verdict: PASS               # PASS | PASS-WITH-NOTES | FAIL | BLOCKED
escalate: false             # true on the 3rd FAIL or any E-trigger
blocking_issues: 0
---

# VERIFY report NNN — <item ID>: <verdict>

## 1. Verdict (2 lines max)

## 2. Checks run
| Check | Command / method | Result |
|---|---|---|
| Tests | `pytest -q` | 84 passed |
| Paper conformance | compared X with main.tex §4 eq. (wmloss) | OK / mismatch |
| Re-aggregation | `python scripts/aggregate.py ...` vs committed summary | max abs diff = … |
| Provenance | all raw files have sha, seed, config_hash, job id | OK |
| Seeds / splits | seeds 0–9 present, eval seed separate, no split leakage | OK |
| Spot re-run | seed k, reduced budget on M1 / Fir | within tolerance? |
| Tuning parity | 20 configs per method/task | OK |

## 3. Blocking issues (FAIL only)
1. `path/file.py:123` — what is wrong — concrete fix — how VERIFY will re-check.

## 4. Non-blocking notes

## 5. Numbers confirmed
Which report numbers VERIFY reproduced or traced, and which cells in the paper they may now fill.

## 6. Recommendation to ORCHESTRATOR

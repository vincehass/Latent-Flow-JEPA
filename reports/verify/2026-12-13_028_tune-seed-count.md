---
role: VERIFY
report: 028
date: 2026-12-13
item: tuning-seed admissible count + submit fixes
build_report: reports/build/ (report 024)
pr: "#22"
commit_checked: 803c070
attempt: 1
verdict: PASS
escalate: false
blocking_issues: 0
---

# VERIFY report 028 — tuning-seed admissible count, PHASE1 in the tune array, submit.sh PYTHONPATH (attempt 1): PASS

## 1. Verdict
PASS. Three changes, all checked:
- `count_admissible.py --seed-list` counts seed 100 (D-37's tuning graph): 36,679 admissible plans,
  +1,679 margin, and 0 held-out pairs stored. It was generated with `--split-file`, so every stored
  plan is admissible.
- `fir_tune_array.sbatch` gains `PHASE1=1` for the world-model sweep. It is written as an `if`, so
  that under `set -e` `PHASE1=0` does not abort the job.
- `slurm/submit.sh` pins `PYTHONPATH`, so `tuning_plan.py --count` on the login node sizes the array
  from this checkout.

## 2. Checks run
| Check | Result |
|---|---|
| CI | success; PR clean |
| `tests/test_count_admissible.py` and `tests/test_submit_sh.py` locally | 33 passed |
| Record `results/_smoke/grn500-admissible/.../seed_100.json` | `git_dirty: false`; `git_sha` dfcff78 is reachable from the branch; `split_sha256` 666156d2… matches the committed split; `data_root` anonymised; `slurm_job_id` 10380568 |
| Secrets/anonymity scan | clean |

## 3. Blocking issues
None.

## 4. Non-blocking notes
1. I cannot re-count from here, because the shards are on Fir scratch. I accept the count on its
   clean-tree provenance, as in report 023.

## 5. Numbers confirmed
| Number | Source |
|---|---|
| Seed 100: 36,679 admissible, margin +1,679, held-out stored 0 | record above |

## 6. Recommendation
Merge. The tuning dataset for D-37 is complete.

---
role: VERIFY
report: 032
date: 2026-12-14
item: Instructions 016 §6-§7 and 017 §0-§4 (tau, LUMI port, GCD rates, M4.4a rules)
build_report: reports/build/2026-12-14_028_instruction-017.md
pr: "#26"
commit_checked: 482986b8bf5d888ddd2055bc0dfc9a83f7f8d733
attempt: 1
verdict: PASS-WITH-NOTES
escalate: false
blocking_issues: 0
---

# VERIFY 032: PR #26, instructions 016 §6-§7 and 017

## 1. Verdict

**PASS-WITH-NOTES.** Tau pooling, the sha pin, the two fixes from report 031 (SIGUSR1 reaches
Python; no phase-1 retrain without the cache), the path masks and the Main-1 projection all check
out against committed records and committed code. No blocking issue. Five notes below; none changes
a number the paper will quote.

## 2. Checks run

- **Tests.** `pytest -q` at 482986b: 745 passed, 4 skipped (749 collected, matching BUILD's count).
  In a shell with `$USER` unset, 7 tests in `tests/test_submit_sh.py` fail with
  `slurm/lumi.env: line 28: USER: unbound variable`; with `USER` set they pass (74/74). Note 1.
- **Tau.** Recomputed from all 1,000 shards in `results/grn500-oracle/GRN-500/greedy_oracle/`:
  every shard is `git_dirty: false`, same episode set (seed 54321, 200 episodes, horizon 5,
  1,000 micro-steps, validation); 200 episodes per graph seed 0-9, 100 shards each, no gap.
  Per-seed tau = `nextafter(max distance)` matches `tau_per_seed` in the calibration record
  bit-for-bit for all ten seeds; pooled tau = max = 18.657539297044025 (seed 3); median
  18.242958704474574; ratio 1.0227; no seed over twice the median. R\* = mean of 2,000 episode
  log rewards = -278.0998114985594. `source_records` is exactly the 1,000 shard names.
  998 shards are at 47893f0 and 2 (shard_0, shard_1) at 3b07e5e; `git diff 3b07e5e 47893f0`
  touches no file under `latentflow/`, `configs/`, `third_party/` or `scripts/greedy_oracle.py`,
  so both commits ran the same oracle. The calibration record is clean at 2218f15.
- **Masks.** Ran `anonymise_path` in an empty environment on the Fir spellings
  `/project/<digits>/<user>/...`, `/lustre06/project/<digits>/...`,
  `/home/<user>/projects/<def|rrg>-<name>/...` and `/project/<def>-<name>/...`, and the LUMI
  spellings under `/scratch`, `/flash`, `/projappl` and `/pfs/lustrep2/scratch`: every allocation
  id and allocation name is masked. A bare `/scratch/<user>` or `/home/<user>` is masked only when
  `$USER`/`$HOME` are set, as before (accepted in report 016).
- **Secrets.** Scanned the added lines of the PR diff and every commit message on the branch for
  user names, home/scratch/project paths, allocation ids and names, tokens, the paper title and
  venue: nothing beyond the documented placeholders in tests and comments.
- **016 §7, USR1.** `fir_gpu_chain.sbatch`, `fir_gpu_pack.sbatch` and the LUMI templates now
  `exec` Python. Independent test on GRN-40 smoke data with `--no-wm-cache` and
  `--checkpoint-dir`, run through a bash wrapper that `exec`s `scripts/run.py`, with SIGUSR1 sent
  to the **wrapper's** PID: link A stopped at phase-1 step 175/200 ("stopping at step 175/200 on
  SIGUSR1"); link B resumed at 175, finished phase 1, and stopped at phase-2 step 0; link C
  logged `resumed from step 200/200` and `phase 1 done in 0.2s` (no retrain), resumed phase 2 and
  wrote a record with `distance_mean` 18.07968907173752 and `log_reward_mean` -328.62393578364356,
  identical to an uninterrupted run. Both phase directories were empty after the record was
  written.
- **016 §6, sha pin.** `select_config.py` records `world_model_git_sha` and `git_shas_in_sweep`;
  `submit.sh tune` refuses a planner sweep from another commit (exit 6) and exempts `PHASE1=1`.
  Covered by the three tests at `tests/test_submit_sh.py:657-695`, which pass.
- **017 §2.** `--require-graph-cache` refuses before building, and conflicts with
  `--no-graph-cache`; `pack_runs.py` passes it to every item.
- **017 §3.** `python scripts/budget_plan.py --probe-experiment lumi-gpu-cost-probe --task grn500`
  prints 31.6995 final + 18.5127 tuning = **50.2122 GPU-h**, from nine clean probe records
  (eight at 5a8bc9e, LF-GFN at 9480c43). The script refuses dirty records and missing tasks.
- **017 §4.** The seven rules in `latentflow/stats/predictions.py` quote the "Supported if" column
  of the appendix's predictions table exactly (checked against the paper source, which is not in
  this repository).

## 3. Blocking issues

None.

## 4. Non-blocking notes

1. **`slurm/lumi.env:28-30` aborts under `set -u` when `$USER` is unset** (as in this VERIFY
   container; Slurm jobs normally set it). Use `${USER:-$(id -un)}`. Re-check: the 7 tests pass
   with `env -u USER`.
2. **The SERGIO parity magnitudes are not traceable to a committed record.** BUILD report 028 §4
   quotes max abs/relative/ULP gaps (for example `pool` 4.877e-13 relative, 3,584 ULP) "from
   subtracting the two `--dump-arrays` dumps", but the dumps are not committed, and the committed
   LUMI record's `comparison.gaps` shows 0.0 for max/mean/sum on all three differing arrays. The
   LUMI record is also `git_dirty: true` at 7e42746. The engineering conclusion (a graph-cache miss
   on LUMI is fatal) is the safe direction and does not depend on the size of the gap, so this is
   not blocking. Before the paper says anything about cross-cluster agreement: re-run the check
   from a clean tree and write the per-array element counts and max gaps into the record.
3. **The projection uses LF-GFN's first probe (0.02836 s/step), not the maximum of the four
   (0.03203)**, although report 028 says planning uses the maximum as an upper bound. At the
   maximum, the 50 world models plus the 20-model sweep add about 1.2 GPU-h (about 51.4 total).
   Either take the max in `budget_plan.py` or change the sentence.
4. **The sha pin fails open.** `submit.sh` runs `tuning_plan.py --world-model-sha ... || true`, so a
   Python error there skips the check instead of stopping the submit. Only "no selection yet"
   should be allowed through; let that case print nothing with exit 0, and fail on any other error.
5. **50.21 GPU-h is GRN-500 Main-1 only.** `docs/BUDGET.md` says so in its table; keep the
   qualifier wherever the figure is quoted, since Main-3 and E5-E9 still need their own probes.

## 5. Numbers confirmed

| quantity | value | source |
|---|---|---|
| tau (pooled) | 18.657539297044025 | recomputed from 1,000 shards; calibration record |
| median per-seed tau / ratio | 18.242958704474574 / 1.0227 | same |
| R\* | -278.0998114985594 | same, 2,000 episodes |
| per-seed tau range | 18.0284 (seed 1) to 18.6575 (seed 3) | same |
| Main-1 projection, GRN-500, MI250X GCD | 50.2122 GPU-h (31.6995 + 18.5127) | `scripts/budget_plan.py` on the nine probe records |
| LF-GFN phase-1 s/step, four probes | 0.0178 / 0.0284 / 0.0320 / 0.0316 | `results/_smoke/lumi-gpu-cost-probe{,-r3,-r4,-r5}/grn500/lf_gfn/` |
| chained resume with `--no-wm-cache` | identical `distance_mean` 18.07968907173752 | my own run (GRN-40 smoke) |

Not confirmed: the SERGIO gap magnitudes (note 2).

## 6. Recommendation

Merge. BUILD picks up notes 1-4 on its next item; note 2 must be closed before any cross-cluster
claim is written. tau = 18.6575 can be used for the LF planner sweeps.

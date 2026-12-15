---
role: VERIFY
report: 033
date: 2026-12-15
item: Instruction 017 §7 + Main-1 world-model sweep and LF-Shoot finals on LUMI
build_report: reports/build/2026-12-15_029_instruction-017-7.md
pr: "#27"
commit_checked: af0f88c4dbe4d7d8ca926335d773fa87a79ffd18
attempt: 1
verdict: PASS-WITH-NOTES
escalate: false
blocking_issues: 0
---

# VERIFY 033: PR #27, instruction 017 §7, LUMI tuning, Main-1 world-model sweep

## 1. Verdict

**PASS-WITH-NOTES for the code and the records as raw data. The world-model selection is NOT
accepted.** The four VERIFY 032 notes are fixed, the parity record is clean and self-contained,
the LF-Shoot finals ran the tuning commit's model and planner code, and no secret is in the diff.
But the selected world model (config 3, seed 103) shows clear signs of collapse, and the reason it
won is a defect in D-18's metric, not good prediction (finding A). `world_model/selected.json`,
the 17 LF planner-sweep records and the ten LF-Shoot finals are committed as raw records only.
None of them may be used for a result, a ruling or another run's configuration until the world
model has been re-selected. This answers ESC-014 item 3 (instruction 018 §1) from the committed
records. BUILD's measurement on the validation set is still needed to confirm it.

## 2. Checks run

- **Secrets.** Scanned the added lines of the diff and all 7 commit messages for user names,
  home/scratch/project paths, LUMI `project_<digits>`, Fir allocation ids and names, tokens, the
  paper title and venue. Clean. All commits have the `noreply` author.
- **Tests.** `pytest -q` at af0f88c with `USER` set: 785 passed, 4 skipped.
- **032 note 1.** `slurm/lumi.env` resolves `USER` once when it is unset.
- **032 note 2.** `results/_smoke/sergio-parity/grn500/lumi/seed_0.json` is now `git_dirty: false`
  at 6635608 and carries `comparison.elementwise` per array: `edge_half` 87/1,920 differing,
  max relative 6.10e-16, 5 ULP; 9 arrays bit-identical. The cross-cluster figures can now be
  traced to a committed record.
- **032 note 3.** `budget_plan.py` takes the term-wise maximum over the base probe and every `-r<n>`
  repeat.
- **032 note 4.** `submit.sh` captures `tuning_plan.py --world-model-sha`'s exit code. Empty output
  with exit 0 passes; any other failure stops the submit.
- **World-model sweep.** All 20 records clean at 300be33, 10,000 steps, 30,000/5,000 examples,
  `git_shas_in_sweep` a single sha. `selected.json` matches the argmin of `val_end_point_relative`
  (6.3015e-05, config 3).
- **LF-Shoot finals vs tuning code.** The finals are at e9102fc and the sweep at 300be33.
  `git diff --stat 300be33 e9102fc` touches only `ESCALATIONS.md`, `slurm/lumi_gpu.sbatch` and
  `tests/test_submit_sh.py`. There is no change under `latentflow/`, `scripts/`, `configs/` or
  `third_party/`, so BUILD's claim holds. The finals train their own 20,000-step world model at the
  selected config (`world_model_cache.hit: false`, `trained_by: lf_shoot`), which is expected
  because the cache key carries the commit. All 10 are clean: SR 0.00 on every seed, tau 18.6575,
  `distance_ratio_to_start` 1.2157-1.2907.

## 3. Finding A: the selected world model shows clear signs of collapse; D-18's metric is the defect

`latentflow/models/train.py:96` computes `end_point_relative = Σ‖ẑ_T − y‖² / Σ‖y‖²`. The
denominator is the **second moment** of the target, not its variance. D-18 chose this form to be
scale-free, and it is scale-free under multiplication. It is not scale-free under a constant
**offset**: an encoder that maps every state near one large vector gets a huge `Σ‖y‖²`, and so a
tiny relative error, while carrying almost no information. The committed records show exactly
that:

| config (seed) | val rel. | val abs. | E‖y‖² (= abs/rel) | VC term | decoder | grad norm |
|---|---|---|---|---|---|---|
| **3 (103), selected** | 6.30e-05 | 5.450 | **86,485** | 0.926 | 633.5 | 6,059 |
| 15 (115), 2nd | 7.01e-05 | 1.413 | 20,149 | 0.933 | 522.5 | 394 |
| 9 (109), 3rd | 4.87e-04 | 25.978 | 53,291 | 0.785 | 501.7 | 669 |
| 4 (104) | 4.75e-02 | 1.716 | 36 | 0.892 | 546.3 | 19 |
| 11 (111) | 2.92e-02 | 1.037 | 35 | 0.920 | 640.8 | 9 |

(VC, decoder and grad norm are means of the 5-step `wm_history_tail` ending at step 9,999.)

- Over the 20 configs, the Spearman correlation of `val_end_point_relative` with `E‖y‖²` is
  **-0.76** (p = 9.8e-05). Its correlation with the absolute error is 0.03 (p = 0.91). The ranking
  follows the latent's magnitude and has nothing to do with prediction. By absolute
  `val_end_point`, config 3 ranks **9th of 20**.
- Config 3's latent has a mean squared norm of 86,485 over 128 dims, about 26 per dim. Its VICReg
  term is 0.926. Because `vc_loss` is `mean(relu(1 − std)) + cov ≥ 0`
  (`latentflow/models/world_model.py:311-319`), the per-dim standard deviation, clipped at 1,
  averages at most about 0.074 + cov. Either almost every dimension has std far below 1, or about
  93 % of them carry nothing. Both readings give a large constant offset with little spread, which
  is the collapsed shape instruction 018 asked about. The LF-Shoot final for seed 0 (20,000 steps)
  has the same shape: `E‖y‖²` = 4.3097 / 1.963e-05 ≈ 219,500 and VC 0.922.
- Its absolute error (5.45) is far larger than the latent variance the VC bound allows, so the
  model probably predicts worse than a constant. That fits every LF planner ending about 22-29 %
  farther from the target than the start: a collapsed `z_T` cannot rank plans.
- Its decoder loss (633.5) is the 2nd worst of 20, and its gradient norm (6,059) is 10-600× the
  others'.

**Limits.** These are training-batch statistics of `z_0` from the record tail, not a
validation-set measurement, and the VC term bounds the per-dim std from one side only. ESC-014
item 3 (per-dim std and effective rank of `z_T` on the validation set, plus the decoder's
gene-space R²) is the confirming measurement. I expect it to confirm this.

**Fix (BUILD, own branch, test that fails first):**
1. Normalise by the target's **variance**: `Σ‖ẑ_T − y‖² / Σ‖y − ȳ‖²`, with ȳ the validation-set
   mean. This is scale-free and offset-free, and a constant encoder scores ≥ 1. A test should
   plant a constant-plus-tiny-noise encoder and check that it scores ≥ 1 on the new metric and
   < 1e-3 on the old one.
2. Record per-dim std (min, median), the M1.4 effective rank, and the gene-space decoder R² in
   every phase-1 record, and refuse to select a config whose effective rank is below a pre-stated
   floor. ORCHESTRATOR should set the floor before re-selection.
3. Re-select from the existing 20 records **only if** the new metric can be computed from them. It
   cannot, because the variance is not stored, so the 20 phase-1 runs must be re-scored. This is a
   re-run caused by a defect, not re-tuning to change a conclusion. Then re-run the LF planner
   sweeps and the LF-Shoot finals.

**Re-check:** the new metric's test; the 20 re-scored records with effective rank; a new
`selected.json` whose winner has a validation effective rank above the floor.

**Consequence beyond this PR.** Instruction 018 §2 has baselines inherit shared keys
(`ema`, `vc_gamma`, `decoder_weight_eta`) from `world_model/selected.json`, and §3 sends Main-2's
world-model runs to LUMI now. Both would use config 3's values. Hold baseline inheritance and the
Main-2 world-model runs until the world model is re-selected, or they inherit the defect.

## 4. Non-blocking notes

1. All 17 LF planner-sweep records give `val_episode_success_rate` 0.0 (ratios 1.244-1.293), so
   no planner selection is possible on them in any case. They become moot once finding A's
   re-selection is done.
2. The LF-Shoot finals' `data_provenance` reports `shards_without_split_sha256: 20` of 24, with
   the split applied by sha `666156d2…`. This was known from #13; mention it in the paper's data
   note.

## 5. Numbers confirmed

| quantity | value | source |
|---|---|---|
| world-model sweep argmin | config 3 / seed 103, 6.3015e-05 | 20 records + `selected.json` |
| Spearman(rel. error, E‖y‖²) over 20 configs | -0.761 (p 9.8e-05) | computed from the records |
| config 3 rank by absolute val error | 9 / 20 | same |
| LF-Shoot finals SR | 0.00 on seeds 0-9 | `results/main1/GRN-500/lf_shoot/seed_*.json` |
| LF-Shoot finals distance ratio | 1.2157-1.2907 | same |
| SERGIO parity, `edge_half` | 87/1,920 differ, max rel 6.10e-16, 5 ULP | clean LUMI parity record |

**Not accepted as results:** the world-model selection, and everything run on it (17 LF planner
sweep records, 10 LF-Shoot finals).

## 6. Recommendation

Merge for the infrastructure (LUMI tuning template, submission fixes, parity record). Treat
finding A as ESC-014's collapse answer: fix the metric, re-score, re-select, then re-run the LF
sweeps. Hold Main-2 world-model runs and baseline inheritance until then.

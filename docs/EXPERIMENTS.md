# Experiment registry

Source of truth: `paper/appendix.tex`, section "Detailed experimental design" (app:design). This file only indexes it. If they disagree, the appendix wins.

Common protocol for every row: seeds 0–9, 100 test episodes per seed from `eval_seed`, IQM + 95% stratified bootstrap over seeds (10,000 resamples), Welch + Holm within each table, tuning = 20 random configs × 1 tuning seed (100+j) × half budget, selected on validation.

## Which paper cells each experiment fills

| ID | Paper location | Tasks | Methods | Fills | Prediction | Stated GPU-h (appendix) | Run on |
|---|---|---|---|---|---|---|---|
| Main-1 | Table `tab:grn` (main.tex) | GRN-500 | LF-GFN (S,B), LF-GFN-⊗, LF-Joint, LF-CEM, LF-Shoot, HWM, SIGReg-WM, PLDM, LatDiff (9) | all rows; Opt. gap column | P1 | 450 runs + 450 tuning = 900 | Fir |
| Main-2 | Table `tab:cipe` (appendix) | GRN-500 compositional | LF, LF-no-partition, LF λ=0, GEARS (+ planners on shared models) | CIPE, DE-F1, unseen SR, gap rows | P2 | 200 (world models) | Fir |
| Main-3 | Table `tab:twoagent` (main.tex) | Maze2D-2, PushT-2; **GRN-500-2A out of scope (D-78, DEV-019)**. The **NashConv column is PushT-2 only** — Maze2D-2's is cut (its estimator is mostly exact zeros on that task) | LF variants, LF-CEM, LF-Shoot, HWM, SIGReg-WM, PLDM, LatDiff; rules S and B | SR, NashConv, Opt. gap, time | — (Holm) | 900 + tuning (not stated; see BUDGET.md) | Fir |
| Main-4 | Table `tab:robust` (appendix) | Pixel Push-T, σ∈{0,.1,.2,.3,.5}, demos∈{1,5,10,20,50,100,500} | LF-GFN ± variance head, LF-CEM, HWM, SIGReg-WM, PLDM, LatDiff, DINO-WM | all cells incl. variance-head row | — | \TODO in paper (D-6) | Fir |
| Main-5 | "Perturb-seq" paragraph (main.tex) | Norman 2019 | prediction: LF, LF-no-partition, GEARS, mean baseline; planning: LF-GFN, LF-CEM, LF-Shoot | MAE, DE-F1, PDS per stratum; top-1/top-5, distance | — | \TODO in paper (D-6) | M1 preprocessing, Fir training |
| E1 | text/appendix figure | 5 GRN-500 graphs | frozen LF, LF-no-partition, SIGReg-WM encoders | probe R², AUROC (zi vs zs) | P3 | not stated (cheap) | M1 |
| E2 | text | GRN-500 | InfoNCE critic K=256 on blocks | MI estimates vs log 256 ceiling | P2–P3 | not stated (cheap) | M1 or Fir |
| E3 | text | GRN-500, Perturb-seq | LF-GFN, LF-CEM, LF-Shoot × β0∈{0,.5,1} | interaction test | — | not stated | Fir — **blocked on D-3** |
| E4 | rows of `tab:twoagent` | Maze2D-2, PushT-2; **GRN-500-2A out of scope (D-78)** | LF-GFN, LF-GFN-⊗, LF-Joint × rules S/B | SR, NashConv, gap, steps-to-90% | — | shares Main-3 runs | Fir |
| E5 | figure | coordination game (exact), Maze2D-2; **GRN-500-2A out of scope (D-78)** | LF-GFN-⊗, β∈{1,2,4,8,16} + linear 1→16 | NashConv vs bound, Spearman | P4 | not stated | M1 (game), Fir |
| E6 | figure | Maze2D-N, N∈{1,2,3,4,6,8} | LF-GFN, LF-GFN-⊗, LF-CEM (pop 128N and 128) | slope c1 with CI, SR vs N | P5 | 540 | Fir |
| E7 | text/table | Pixel Push-T, Maze2D-2 with plan-dependent noise | LF-GFN with R̂ vs R̂_var | SR, reward, 90% PI coverage | P6 | not stated | Fir |
| E8 | figure — **out of scope (D-78), last-in only if the freeze allows; DEV-019** | all end-point-trained models, T∈{5,10,20} | ± spectral norm | L estimate, grad norms | — | not stated | Fir (light) |
| E9 | text | mirror-symmetric PushT-2 | LF-CEM mean vs best-elite, pop {32,128,512}; LF-GFN ref | SR, mean-to-symmetry distance | P7 | not stated | Fir |
| E10 | text — **OUT OF SCOPE (D-78), not run for the 15 Jan submission; DEV-019** | all tasks | every world model retrained end-point only; repeat Main-1, Main-3 | drop vs full-trajectory | — | not stated (≈ Main-1 + Main-3 again; see BUDGET.md) | Fir |
| E11 | text — **out of scope (D-78), last-in only if the freeze allows; DEV-019** | GRN-500 | LF-GFN, LF-CEM, LF-Shoot | train/per-call FLOPs, break-even n | — | none (profiling) | M1 + Fir timing |
| Abl | appendix table | GRN-500 | full; no partition; λ∈{0,1e-3,1e-2,1e-1,1}; no VC; no target enc; entropy bonus on/off | CJAS, CIPE, SR, diversity | — | 500 | Fir |

## Pre-registered predictions → experiment
P1 Main-1 · P2 Main-2 (+E2) · P3 E1 (+E2) · P4 E5 · P5 E6 · P6 E7 · P7 E9. Decision rules: `paper/appendix.tex`, Table `tab:predictions`. Implemented in `latentflow/stats/predictions.py` (BUILD item M4.4).

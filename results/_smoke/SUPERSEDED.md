# Smoke records that were written by code that has since been corrected

A smoke record is evidence of what ran, not a result, so nothing here is deleted or edited: the
files stay exactly as the code wrote them. This file says which ones no longer describe the code
on this branch, so that no one reads a number out of them by mistake. No number in `paper/` may
come from `results/_smoke/` in any case (`prompts/BUILD.md` §1, PROTOCOL §4).

| record | written by | why it is superseded |
|---|---|---|
| `pldm-probe-alpha4.0/GRN-40/pldm/seed_0.json` | PLDM with a six-term objective | VERIFY report 012: the objective had a `lambda L_time-var` term that no version of `sobal2025pldm` has, an unsquared `L_sim`, and `omega = 1.0`, a value in none of App. J.2's tables. Fixed in `latentflow/baselines/pldm.py`; re-measured in `baseline-smoke3`. |
| `pldm-probe-alpha35.0/GRN-40/pldm/seed_0.json` | as above | as above |
| `pldm-probe-alpha54.5/GRN-40/pldm/seed_0.json` | as above | as above |
| `baseline-smoke/GRN-40/pldm/seed_0.json` | as above | as above |
| `baseline-smoke/GRN-40/latdiff/seed_0.json` | LatDiff before the whitening fix | its reverse process diverged (relative end-point error 3.195e16); kept deliberately, because build report 015 §4 cites it as the measurement that found the bug. Superseded by `baseline-smoke2`. |
| `maze-noise-diagnostic/maze2d/open_loop_all_h50/seed_0.json` | the Maze2D environment before D-40 | its drift table is still exactly right -- it sweeps both readings and three dampings, which is what ESC-005 was decided on, and the answered cell (sd, damping 0.8) is in it. Its **SR and search** tables are not: they were measured at damping 1.0 and with `goal_directed_plan`'s undamped `(2, 2)` impulse bursts, both of which D-40 changed. Re-measured in `open_loop_all_h50_d0.8_sd` and `open_loop_search_h50_d0.8_sd`. |
| `maze-noise-diagnostic/maze2d/open_loop_drift_h5/seed_0.json`, `…_h15/seed_0.json`, `…/open_loop_reference/seed_0.json` | as above | drift at shorter horizons and the no-noise reference, measured under the literal constants. The question they answer (shortening the horizon does not rescue the task) is not re-opened, but the numbers belong to the old dynamics. |
| every GRN-500 and GRN-40 smoke record that ran an **LF-GFN** method before 2026-12-13 | the literal model log-reward | D-39 divides the model log-reward by the number of genes, which changes the temperature `beta` acts at, so every `tb_loss_*`, `log_z_*`, `logz_baseline_*` and `residual_*` number written before it is on a different scale. The world-model metrics in those records are unaffected -- phase 1 never sees the planner's reward -- and `log_reward_*` is the **environment** reward, which D-39 does not touch. `per-gene-smoke/GRN-60/lf_gfn` and `per-gene-smoke-literal/GRN-60/lf_gfn` are the two sides measured together. |

The three `pldm-probe-alpha*` records measured whether PLDM trains stably across the published
alpha range. That question is **not** re-opened by the fix -- `baseline-smoke3` re-measures
alpha = 4.0 under the corrected objective and PLDM is stable there too -- but the three numbers
themselves belong to the old objective and are not comparable with anything measured after it.

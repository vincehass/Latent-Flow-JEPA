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

The three `pldm-probe-alpha*` records measured whether PLDM trains stably across the published
alpha range. That question is **not** re-opened by the fix -- `baseline-smoke3` re-measures
alpha = 4.0 under the corrected objective and PLDM is stable there too -- but the three numbers
themselves belong to the old objective and are not comparable with anything measured after it.

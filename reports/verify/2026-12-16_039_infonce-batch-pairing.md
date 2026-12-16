---
role: VERIFY
report: 039
date: 2026-12-16
item: InfoNCE batch pairing fix (found during instruction 020 item 9)
build_report: reports/build/2026-12-16_037_infonce-batch-pairing.md
pr: "#33"
commit_checked: 47b677db1cfe59f1b544841a0b5a56e464c8b81e
attempt: 1
verdict: PASS
escalate: false
blocking_issues: 0
---

# VERIFY 039: PR #33, the InfoNCE positive action was not the batch's

## 1. Verdict

**PASS.** The bug is real, the fix is right and minimal, the tests pin it from several directions,
and the report states what it measured and what it did not. The reason this one matters is
provenance, not code: every world-model run in the repository was trained with this term
mispaired, including the 20-configuration sweep and report 035's full-budget probes. That bears on
the ESC-016 ruling and is the subject of note 1.

## 2. Checks run

- **The bug.** `train_world_model` passed `torch.arange(batch_size)` to `rho_samples`, which
  returns `self.plans[idx][:, 0, :]` — dataset rows 0…B−1, not the rows that produced `z0`. The
  batch comes from a shuffled permutation, so the positive action was unrelated to the latent it
  was applied to, and the same ≤256 rows at every step of every run. Confirmed by reading the
  code on main and the fix on the branch.
- **The fix.** `EndPointBatch` gains an optional `rows`, set by both datasets' `batch()`, kept off
  `as_dict()` so it never reaches the loss, kept on the CPU across `.to(device)` because it
  indexes CPU tensors, and used as `batch.rows if batch.rows is not None else arange(...)`. The
  fallback keeps hand-built batches working. Nothing else moves: `info_nce`, `info_k`,
  `info_sigma` and the negatives' distribution are untouched.
- **The shortcut arithmetic, independently.** BUILD's claim is that a critic scoring only "is this
  action one of the 202 the fixed slice covers" reaches 0.885 of 4.159 nats with no use of
  `z̃`. I recomputed it by Monte Carlo over 2,000,000 draws with `K = 64` and a hit probability of
  202/501: **0.8966 nats** against a ceiling of 4.1589, i.e. 21.6 % of it. BUILD's 0.885 and my
  0.897 differ by 1.3 %, which is accounting for the positive's own membership, not disagreement.
  202/501 = 0.4032 matches the stated 40.3 % exactly. The mechanism is as described.
- **Tests.** The new file pins: the positive is the batch's own first action; a shuffled batch is
  genuinely not rows 0…B−1 (without which the first test would pass on the old code); the payload
  reaching `WorldModel.loss` carries the batch's actions, spied on the payload and not on a loss
  value; the positive is not constant across steps; `rows` never reaches the loss; `rows` survives
  `.to()` and stays on the CPU; the Maze dataset too; both `info_lambda` paths still run.
  `tests/test_rho_batch_pairing.py`, `test_data_and_wm_training.py` and `test_wm_selection_floor.py`
  together: 58 passed. BUILD reports the whole suite at 1,148 passed.
- **Secrets.** Clean on the added lines and the two commits.

## 3. Blocking issues

None.

## 4. Non-blocking notes

1. **"It does not explain ESC-016" is not established, and the report's own §3 says why.** The
   synthetic probe has 51 actions against a batch of 256, so rows 0…255 cover essentially the whole
   action table and mechanism (a) — the fixed-slice positive — is nearly absent from it. On
   GRN-500 only 40 % of the table is ever a positive, which is where (a) is strongest. BUILD states
   this limit plainly in §3 and then writes a stronger sentence in §1. The supportable claim is
   "not measured on GRN-500". Six of the 20 configurations carried `info_lambda = 1.0`, and the
   InfoNCE gradient reaches the encoder through `z_int`, so a mispaired positive is a gradient
   pushing `z̃_int` to be predictive of an action the latent never saw. Whether that contributed
   to the decoder-R² failure is open.
   **Concrete and cheap:** re-run report 035's three full-budget probe configurations under the fix
   and compare trained and rollout decoder R² against the pre-fix values. That is the same
   ~15 GCD-min each the probe already costs, and it is the difference between ruling ESC-016 on
   numbers from a known-broken objective and ruling it on numbers from the fixed one. I am not
   asking for the 20-configuration sweep to be re-run on this evidence.
2. **E2 must be run on the fixed code**, as BUILD says: that experiment reads InfoNCE estimates
   near the ceiling as saturation, and under mechanism (a) a near-ceiling reading could be the
   shortcut instead. Worth a PAPER_TODO row so it is not re-learned later.
3. **The §3 probe is not committed.** It monkey-patches the old pairing, so I understand not
   keeping it; its configuration is stated fully enough to rebuild. I checked the one number that
   carries the argument (§2 above) rather than take the table on trust. The table itself is a
   synthetic diagnostic, feeds no result and enters no paper cell, so I am not treating it as an
   untraceable number under PROTOCOL line 76 — but if any of it is ever quoted outside this report,
   it needs a committed record first.

## 5. Numbers confirmed

| quantity | value | source |
|---|---|---|
| shortcut information with no use of `z̃` | 0.8966 nats of 4.1589 (21.6 %) | my own Monte Carlo, 2e6 draws, K = 64, p = 202/501 |
| fraction of the action table ever a positive | 202/501 = 40.3 % | arithmetic; the 202 itself is BUILD's count on data not in this container |
| tests | 58 passed in the three affected files | pytest at 47b677d |

## 6. Recommendation

Merge, and merge it before anything else is run: every phase-1 run from here should be under the
fixed pairing. Then decide note 1 before ruling ESC-016.

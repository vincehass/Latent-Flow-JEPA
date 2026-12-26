---
role: ORCHESTRATOR
kind: report
report: 047
date: 2026-12-26
item: "Instruction 020 item 10 (E2) — the per-block InfoNCE bound, K=256, against the log 256 ceiling"
status: done
branch: orch/020-10-e2-infonce-mi
pr: ""
instruction: reports/orchestrator/2026-12-16_020_instruction.md
tests: "see Sec 6 -- figures copied from the runs (PROTOCOL item 12)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "M4.3"
results_written: []
decisions_used: [D-36, D-37]
deviations: []
escalate: false
blockers: []
---

# E2: what each block tells a critic about the intervention

Instruction 020 item 10's remaining kept half. D-78 cuts E8 and E11 and keeps **E1 and E2**, and
E1 landed on main as #54, so this is the last of that item. No cluster needed: it is a measurement
on a trained model and it runs wherever the model does.

`app:extra`'s whole specification is one line — "InfoNCE critic K=256 on blocks", metric "MI
estimates vs log 256 ceiling", feeding **P2 and P3**.

## 1. The decision row is VERIFY's, as D-79 was

E1 needed a decision row for the three things `app:extra` left open, and VERIFY ruled it. E2 needs
the same and I have **not** written the row: this branch is the proposal and the measurement behind
it. Nothing in it cites a row number that does not exist (`PROTOCOL.md` item 11) — an earlier draft
of `info_mi.py` said "resolved here and in D-80", which is that fault, and it is gone.

Four things the line does not fix:

1. **Which critic estimates a block's bound.**
2. **What the bound is computed on** (fit half, held-out half, or all of it).
3. **Which latent, and what is conditioned on.**
4. **What to say when the bound reaches its own ceiling.**

My answers are in `latentflow/eval/info_mi.py`'s docstring in full. Two of them are near-forced; one
is a real choice with a measurement behind it; one is a reporting rule.

## 2. The choice that matters, and the measurement that made it

**Conditioning on the whole latent makes the comparison vacuous**, and this is not an argument but a
number. The training term bounds `I(z_tilde_int ; A | z_0)` and conditions on the whole `z`. The
whole `z` *contains* `z_int`. So a critic nominally scoring the **static** block can read the action
out of the conditioning, and the comparison P3 rests on measures nothing.

Measured on synthetic data where the static block is **pure noise** and the intervention block is a
clean code of the action (K=16, ceiling `log 16` = 2.7726, 512 rows, 300 steps):

| | conditioned on the whole z | unconditioned |
|---|---|---|
| intervention block | **1.4638** | **1.6705** |
| static block (pure noise) | **1.4173** | **-0.5242** |
| gap | **0.0465** | **2.1947** |

Conditioned, a block of pure noise scores within 0.05 nats of a clean code — out of a 2.77 ceiling.
Unconditioned, it scores *below zero*, which is what a lower bound does when there is nothing to
find. So E2 estimates **`I(block ; A)`**, and this is the one place it departs from `def:info`
deliberately. A conditional variant with the conditioning restricted to the same block is a third
quantity; it is not run and not claimed. If VERIFY rules the other way the change is one argument —
`info_nce_bound` takes `cond` for exactly that reason.

## 3. The other three answers

- **A fresh critic per block**, same architecture, optimiser, steps, seed and K. The model's own
  `self.critic` has only ever seen the intervention block (`WorldModel.info_nce` builds `z_tilde`
  from `nxt[..., dim_static:]` under a partition), so scoring the static block with it would measure
  the critic. That is the shape of the E1 mistake D-79 records: a real property measured under the
  wrong name.
- **Fitted on one half of the validation split, scored on the other.** A bound read off the critic's
  own training rows is optimistically biased, and the bias grows with capacity — so the
  uninformative control would look *better* the harder it was trained, inverting the comparison. Both
  numbers are reported (`estimate_nats`, `estimate_on_fit_half_nats`) so the overfitting is visible
  rather than merely prevented: in the table above the noise block reaches **1.4076** on its fit half
  against **-0.5242** held out.
- **A bound at the ceiling has stopped measuring.** `at_ceiling` is recorded per block and
  `mi_gap_is_a_lower_bound` is set when the intervention block is at it, the same disclosure
  `trajectory_diversity_report` makes about `ln n` (`PROTOCOL.md` item 8).

`whole` is reported and is **not** in the gap: 128 dimensions against 64 is twice the critic input,
exactly as `probes.py` records of its ridge column. The gap P3 reads is intervention minus static,
equal-dimensional by construction.

## 4. Wiring

On the **validation** split, at `INFO_K = 256`, 1,024 rows by default (`--e2-mi-rows`, 0 disables),
on the model's device, under `no_grad` for the encode. `mi_*` enters the record beside
`probe_*`. Three wiring tests assert exactly the three things a reader of an `mi_*` cell must trust:
the split is validation and not train, K is the pre-registered constant and not `model.cfg.info_k`
(64), and the metrics reach the record.

## 5. Deletion checks

Estimator (`tests/test_e2_info_mi.py`):

```
A  drop the log K term from the bound:              2 failed, 9 passed in 10.31s
B  score the fit half instead of the held-out half: 2 failed, 9 passed in  8.79s
C  put the conditioning back:                       1 failed, 10 passed in 9.77s
   restored:                                       11 passed in  8.28s
```

Wiring (`tests/test_e2_wiring.py`):

```
W1 draw rho from train_data:          2 failed, 1 passed in 0.06s
W2 K from model.cfg.info_k:           1 failed, 2 passed in 0.06s
W3 mi_metrics not merged:             1 failed, 2 passed in 0.06s
   restored:                          3 passed in 0.04s
```

Sabotage C is the one to look at: putting the conditioning back fails
`test_the_noise_block_scores_below_the_action_block`, which is §2's measurement turned into a test.
The design choice is not asserted anywhere — it is **measured**, and the measurement fails if the
choice is reverted.

One test of mine was wrong on its first run: `test_a_perfect_critic_reaches_the_log_k_ceiling…`
asserted `bound <= log K + 1e-9` and a separating critic lands **7.6e-9 above** `log 16` in float32.
The cap is a property of the estimator in exact arithmetic; the tolerance is now 1e-6 and the comment
says so, because a tighter one asserts float64.

## 6. Tests

```
tests/test_e2_info_mi.py tests/test_e2_wiring.py                     -> 14 passed in 10.88s
tests/test_e2_info_mi.py tests/test_e1_wiring.py tests/test_configs.py -> 91 passed in 32.20s
```

Copied from the runs, not recalled (`PROTOCOL.md` item 12, which exists because I got this wrong in
report 046 an hour ago). **The full suite is not run here**: this branch adds 14 tests and touches
`scripts/run.py`, so it wants a full run before merge, and I would rather VERIFY's count be the one
on the record than quote a long run of my own from a head that may move.

## 7. What is NOT claimed

- **No E2 number for the paper exists.** There is no eligible GRN-500 world model (ESC-016), so
  every figure above is synthetic or a smoke-scale check of the machinery. `results/` is untouched.
- **No prediction is evaluated.** P2 and P3 read E2 once there is a model; `predictions.py` is not
  changed here.
- The synthetic demonstration in §2 is a **construction**: I chose a static block of pure noise and
  an intervention block that codes the action, precisely so that the correct answer is known in
  advance. It shows that conditioning destroys a gap that is there by construction. It does not show
  what the real blocks will do.

## 8. VERIFY 068's required fix, applied

**The finding.** `test_the_estimator_passes_no_conditioning` was docstringed for the critic's input
width and then asserted `_shared["estimand"].startswith("I(block; A)")` — a string the estimator
writes about itself. With sabotage A applied (conditioning restored at every call site and the
critic widened to take it), **that test passes**. What actually caught the sabotage was
`test_the_noise_block_scores_below_the_action_block`, and only because the vacuous gap falls under
its 1.0 threshold. So the test named for the property did not test the property, and the numbers
§2 reports as the sabotage's output (1.4638 and 1.4173) were produced by a tree that test called
clean.

This is `PROTOCOL.md` item 13's shape one register over: an assertion about *what the code does* was
discharged against *what the code says about itself*. A self-description is not evidence, and it is
the one thing a sabotage never has to change.

**The fix** (this commit). The test now spies on the real `info_nce_bound` calls: it monkeypatches
the module-level name, and for every call records `cond is None` and the critic's first
`nn.Linear.in_features`, asserting in-call that the width equals `block + a_emb` and afterwards that
the only width seen is `dim_static + a_dim` and that no call carried conditioning. `in_features` is
read off the layer, so the sabotage cannot leave it alone — passing `cond` requires widening it.
The estimand assertion is kept as a last line, no longer load-bearing.

**Deletion check.** Sabotage A, conditioning restored at all three call sites and the critic widened
by `z.shape[-1]`:

```
tests/test_e2_info_mi.py -> 2 failed, 9 passed in 10.60s
  FAILED test_the_estimator_passes_no_conditioning
  FAILED test_the_noise_block_scores_below_the_action_block
restored -> 11 passed in 10.17s
```

The named test now fails first and on its own grounds; the noise-block test still fails behind it,
which is the belt-and-braces VERIFY was left relying on.

## 9. VERIFY 068's note on `cond`, taken

VERIFY's reason for the vacuity differs from mine, makes a prediction, and the prediction held: with
negatives from the unconditional rho, a critic given `(block, cond)` bounds `I(block, cond ; A)`, so
for `cond = z` the conditioned-static, conditioned-intervention and unconditioned-`whole` bounds are
**one quantity measured three times** — VERIFY reproduced them agreeing within 0.0014 nats on its own
construction. That is a stronger statement than mine ("the comparison is weakened"), and it is now in
`info_nce_bound`'s docstring with the condition a real conditional bound would need: negatives drawn
from `p(a | cond)`, which this module does not draw. The argument is kept rather than removed, for a
caller with a block-restricted conditioning and matching negatives; at `encode(o_0)` there is no such
caller, because the conditioning would determine the block. E1's rolled-out latent is where the
conditional form is not degenerate.

```
tests/test_e2_info_mi.py tests/test_e2_wiring.py -> 14 passed in 9.71s
```

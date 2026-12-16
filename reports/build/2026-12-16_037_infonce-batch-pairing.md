---
role: BUILD
report: 037
date: 2026-12-16
item: "bug fix found while starting instruction 020 item 9"
status: done
branch: build/020-infonce-batch-pairing
pr: ""
commit: PENDING
instruction: reports/orchestrator/2026-12-16_020_instruction.md
tests: "1148 passed, 4 deselected in 466.73s"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: []
decisions_used: []
escalate: false
blockers: []
---

# BUILD report 037 — the InfoNCE positive action was not the batch's

## 1. Outcome

`train_world_model` fed `WorldModel.info_nce` the first `batch_size` rows of the **dataset** as the
positive action instead of the rows of the batch that produced `z0`. Fixed: a batch now carries its
own row indices and `rho_samples` is asked for those. **This is a bug BUILD can fix, not an
escalation** (`PROTOCOL.md` §7, "Not escalations"). Measured on a synthetic task it inflates the
reported `info_nce` by **1.10 nats of a 4.16-nat ceiling at 400 steps** and the gap closes by 2,000
steps; the end-point loss moves by 2%. **It does not explain ESC-016**, and this report does not
claim it does.

## 2. What the code did

`latentflow/models/train.py`, inside the training loop:

```python
if model.cfg.info_lambda != 0.0:
    idx = torch.arange(b.o0.shape[0])            # rho samples for this batch
    rho = train_data.rho_samples(idx, n_actions, model.cfg.info_k, generator=generator)
```

`b` came from `order[start:start + batch_size]` — an arbitrary slice of a shuffled permutation — but
`idx` is `0, 1, …, batch_size - 1`. `rho_samples` returns `self.plans[idx][:, 0, :]`, so the
positive action belonged to dataset rows 0…255, not to the batch. Demonstrated on a 64-row dataset
with a shuffled epoch:

```
batch rows            [44, 46, 17, 3, 47, 21, 35, 6]
batch's first action  [ 4,  1,  2, 3,  2,  1,  0, 1]
rho_action            [ 0,  1,  2, 3,  4,  0,  1, 2]   <- rows 0..7, every step
```

Nothing raised. The shapes agree, `info_nce` is still a valid lower bound on
`I(z̃_int ; A | z)` for *whatever* action it is handed, and `z̃` is computed **from** that action —
so the term stayed finite, stayed below its ceiling, and looked healthy. That is why this needed a
test rather than an assertion.

## 3. Why it matters, stated no more strongly than the evidence supports

Two mechanisms, and they are not the same claim:

**(a) The positive is drawn from a fixed slice, not resampled.** `arange(batch_size)` is the same
256 rows at every step of every run, so the positive action is a constant sequence while the
negatives are redrawn each step. On GRN-500 (`n_actions` 501, `batch_size` 256) those rows cover
**202 distinct actions, 40.3% of the table**. A critic that scored only "is this action one of the
202" would separate positives from negatives with no use of `z̃` at all, and at `info_k = 64` that
shortcut alone reaches **0.885 of the 4.159-nat ceiling**. This is arithmetic on the action support,
not a measurement of a trained critic.

**(b) Measured, on a synthetic task.** 6,000 pairs, 51 actions, `info_lambda` 0.1, `info_k` 64,
`dim_static = dim_int = 16`, with `o_T` a genuine function of the plan, identical seeds both ways:

| | `info_nce`, last 50 steps | end-point loss, last 50 | `val_end_point_relative` |
|---|---|---|---|
| 400 steps, old pairing | **2.4497** | 5.39019 | 0.23486 |
| 400 steps, fixed | **1.3456** | 5.31045 | 0.23416 |
| 2,000 steps, old pairing | 3.4723 | 2.43290 | 0.05101 |
| 2,000 steps, fixed | 3.4584 | 2.37903 | 0.04977 |

Ceiling `log 64 = 4.1589` throughout.

**What that says.** Early in training the old pairing reports **1.10 nats more information than
there is** — 27% of the ceiling — and by 2,000 steps the two agree to 0.014 nats. The end-point loss
is 2% better with the fix at both budgets, which is within what one seed of one synthetic task can
distinguish from nothing.

**What it does not say.** This probe has 51 actions and a batch of 256, so rows 0…255 cover
essentially the whole action table and mechanism (a) is nearly absent from it. On GRN-500 only 40%
of the table is ever a positive, where (a) is strongest, and this probe cannot tell whether the gap
closes there too. The honest statement is: the diagnostic `info_nce` was overstated, the
`info_lambda` axis of the 20-configuration sweep was tuned against an overstated term, and **whether
that changed which configuration ranked first is not something this report measures.**

**Consequences worth naming anyway**, because each is a number someone will read:

1. **E2** flags InfoNCE estimates "near the ceiling" as saturated. Under (a) a saturated reading
   could be the shortcut rather than the critic, so E2 must be run on the fixed code.
2. The 20 half-budget tuning records and the three full-budget probes in report 035 were produced
   under this pairing, and **all 20 had `info_lambda != 0`** — the sampled values are
   {0.001 ×5, 0.01 ×6, 0.1 ×3, 1.0 ×6}, with `info_k = 64` throughout — so every one of them carried
   the term, and the six at `info_lambda = 1.0` carried it at full weight. Their **decoder** R² is
   affected only through training dynamics, and ESC-016's finding is a decoder-R² finding, but
   ORCHESTRATOR should know the provenance before ruling tonight.

## 4. The fix

`EndPointBatch` gains an optional `rows`, set by `GRNEndPointDataset.batch` and
`MazeEndPointDataset.batch`, and the loop asks for `batch.rows`:

```python
idx = batch.rows if batch.rows is not None else torch.arange(b.o0.shape[0])
```

`rows` is **not** in `as_dict()`, so it never reaches `WorldModel.loss`; it stays on the CPU across
`.to(device)`, because it indexes the dataset's CPU tensors; and it is optional, so every existing
positional construction of a batch still works. The fallback keeps a hand-built batch working rather
than raising — the tests cover both paths.

## 5. Acceptance

| Claim | Evidence |
|---|---|
| the positive is the batch's own first action | `test_the_rho_positive_is_the_batch_s_own_first_action` |
| and a shuffled batch is genuinely not rows 0…B-1 | `test_a_shuffled_batch_is_not_the_first_rows_of_the_dataset` — without it the first test would pass on the old code for an unshuffled first batch |
| end to end through `train_world_model` | `test_training_feeds_the_batch_s_own_actions_to_the_info_term`, which spies on `WorldModel.loss`'s payload rather than on a loss value |
| the positive is no longer constant across steps | `test_the_info_term_is_not_fed_a_constant_positive_across_steps` |
| `rows` never reaches the loss | `test_rows_never_reach_the_loss` |
| `rows` survives `.to()` and stays on the CPU | `test_rows_survive_a_move_to_a_device_and_stay_on_the_cpu` |
| Main-3's dataset too | `test_the_maze_dataset_reports_its_rows_too` |
| both `info_lambda` paths still run | `test_training_runs_either_way` |

## 6. What BUILD did not do

- **No re-run and no re-tune.** Rule 5 of `prompts/BUILD.md` and `PROTOCOL.md` §3: the fix is
  pushed, and whether the GRN-500 sweep is re-measured under it is ORCHESTRATOR's call, not a thing
  BUILD decides while a ruling on the same code is pending.
- **No change to `info_nce`, to `rho_samples`' contract, or to any default.** The InfoNCE term,
  `info_k`, `info_sigma` and the negatives' distribution are untouched; only which rows the positive
  comes from changed.
- **No escalation.** `PROTOCOL.md` §7 lists "a bug BUILD can fix" as not an escalation. It is
  reported here instead, where ORCHESTRATOR reads it before ruling ESC-016.

## 7. Notes

1. **Found while starting instruction 020 item 9.** Main-5's Perturb-seq dataset has to supply
   `rho_samples` with the same contract as GRN-500's, and writing that contract down is what made
   the mismatch visible. Item 9's own work is on `build/020-9-main5-perturbseq` and continues.
2. **torch 2.9.1** (local `.venv`); CI pins `torch==2.15.0`. No GPU work in this item; the probe in
   §3 is CPU and took under a minute.
3. The probe script is not committed: it monkey-patches `GRNEndPointDataset.batch` to reproduce the
   old pairing, which is a thing to run once and not a thing to keep in the tree. §3 states its
   configuration in full so it can be rebuilt.

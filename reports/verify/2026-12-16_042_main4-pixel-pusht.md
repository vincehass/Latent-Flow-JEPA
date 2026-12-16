---
role: VERIFY
report: 042
date: 2026-12-16
item: Instruction 020 item 8 (M4.1 pixel Push-T data and evaluation)
build_report: reports/build/2026-12-16_036_instruction-020-8.md
pr: "#34"
commit_checked: 870e8731b6c50da897cc42bfb38d19c29fcafb92
attempt: 1
verdict: PASS-WITH-NOTES
escalate: false
blocking_issues: 0
---

# VERIFY 042: PR #34, pixel Push-T's data and evaluation layers

## 1. Verdict

**PASS-WITH-NOTES.** Additive, well-tested, and right to stop where it stopped: ESC-017's four
questions each change every cell, and BUILD implementing neither reward rather than guessing is the
correct call. Instruction 022 §2 has since answered all four (D-58 to D-61) the way BUILD proposed,
so nothing in this branch has to change on account of the ruling.

**I reproduced every number in report 036's §4 table**, including the two that needed working out
how they were measured. One of them — the 0.49 clip — is right but reported at an episode count the
report does not state, and I can now give the closed form it converges to. Three notes, one of them
(note 1) a defect that will bite the moment the run path lands.

## 2. Report 036 §4, reproduced

Reproduced in a clean venv on the branch head, configuring the environment exactly as
`tests/test_pusht_pixel_eval.py` does (`n_pushers=1`, `block_frictionloss` = D-52's 2.0,
`eval_seed = 12345`):

| Claim | Report | Mine |
|---|---|---|
| Demonstrator SR, horizon 16, 8 episodes | 0.25 | **0.25** |
| No-op SR, same episodes | 0.00 | **0.00** |
| No-op log reward against the demonstrator's | "5× worse" | **5.0145** (−0.0222603 / −0.0044392) |
| Clip at σ = 0, edge of the box | 0.000 | **0.000** |
| Clip at σ = 0.5, edge of the box | 0.49 | **0.4888** at 100 episodes — see §3 |
| Discretisation gap, mean, 4-episode smoke | 0.175 | **0.1754** (max 0.3122) |
| Generation cost | 14 ms CPU/episode | **5.9 ms** here — see note 3 |

The demonstrator figure took one correction to reproduce: `reference_plan` must be called **without**
an rng, as the test does. Passing `ep.exec_rng("demo")` gives a stochastic demonstrator and SR 0.5,
which is a different measurement. Worth knowing before anyone quotes 0.25 from a run that seeded it.

I also checked two structural claims the report makes rather than taking them:

- **Shard independence.** `generate(2, first_index=2, …)` produces end states byte-identical to
  episodes 2-3 of `generate(4, first_index=0, …)`. The one-rng-per-episode design does what it says,
  so a regenerated shard reproduces itself and a Slurm array is reproducible piece by piece.
- **`is_train` is a constant threshold**, `index < N_TRAIN_DEMONSTRATIONS`, not a function of the
  run's size, so re-sharding cannot move a demonstration between splits. Verified on a 50-episode
  generate.

## 3. The 0.49 clip: right, and here is why it has to be

The report's table gives 0.49 and the test's docstring gives "0.49 of components at σ = 0.5, against
0.04 on a zero command", but the test itself runs **4** episodes, where I measure 0.3438. Neither
figure is reachable at the test's own episode count, so I scanned the parameters:

| episodes | horizon 4 | horizon 16 |
|---|---|---|
| 4 | 0.3438 | 0.4453 |
| 8 | 0.4219 | 0.4727 |
| 100 | **0.4888** | **0.4975** |

Both reported numbers reproduce at **100 episodes**, the protocol's own count: edge 0.4888/0.4975 and
zero-command 0.0338/0.0422 ≈ 0.04. So the figures are sound and the gap is that the row does not
say what they were measured over.

And the limit is exact rather than empirical: commanding **1.0**, the edge of the box, clips whenever
the symmetric noise pushes outward, which is **half** of all components regardless of σ. So 0.49 at
100 episodes is the task's structural 0.5 seen through a finite sample, and the small-episode values
are sampling noise, not a different quantity. That makes the row stronger than the report claims it
is: the clip at the edge is a property of the box, and the number worth watching is the
zero-command one, which *is* σ-dependent.

## 4. The design decisions I checked rather than accepted

- **`measurement()` has no default**, and refuses a third name with a message citing ESC-017 item 1.
  This is the right shape for an unanswered question: both readings give a tensor of the right rank
  and the loss falls on either, so a default is exactly how a table gets written in the wrong units.
- **Frames stay `uint8`** and a float store is refused rather than rescaled, because a second
  division by 255 is invisible. 6,000 episodes × two 64×64×3 frames is 147 MB against 590 MB.
- **Both action forms are stored and pinned to agree.** `check_plan_discretisation` recomputes
  `grid_index(plan_continuous)` and refuses a mismatch, naming the first offender. A demonstration
  whose index disagrees with its command would train the world model on an action the simulator
  never took, and the loss would fall either way.
- **A truncated training set is a prefix** (`argsort(episode_index)[:max_examples]`), so the right
  half of `tab:robust` is a nested sweep and a non-monotone row is about the count rather than about
  which demonstrations were drawn.
- **The execution noise belongs to the episode**, and the no-op is rolled out under the *same* tag,
  so the two differ by the plan alone. `test_the_no_op_reference_is_measured_beside_every_cell`
  checks it the way I would: it makes the no-op the method and asserts the two columns agree exactly.

## 5. Tests

`tests/test_pusht_pixel_data.py`, `test_gen_pusht_pixel_data.py`, `test_pusht_pixel_eval.py`:
**60 passed in 5.2 s**. Full suite on the branch head: see §8. Author scan clean; no cluster
identifier in any module, script or test. `slurm/lumi_tune_array.sbatch`'s `_tune` guard is the fix
for VERIFY 038 note 1 and I confirmed both of its branches earlier.

## 6. Notes

1. **Pixel Push-T will silently reintroduce the InfoNCE pairing bug.** This branch predates
   `fb95115`, so its `EndPointBatch` has no `rows`. On main, `rows` exists with a default of `None`
   and `train_world_model` reads
   `idx = batch.rows if batch.rows is not None else torch.arange(b.o0.shape[0])`.
   `PixelPushTEndPointDataset.batch()` constructs an `EndPointBatch` **without `rows`**, so the
   moment main merges in, pixel Push-T training takes the `arange` branch and the InfoNCE positive
   action comes from dataset rows 0…B−1 instead of the batch's own — precisely the defect VERIFY 039
   found and #33 fixed, in a task whose action space is 25 wide. One line fixes it
   (`rows=idx` in `batch()`), and it must land before any pixel Push-T world model trains.
   **The systemic fix is better**: the `else torch.arange(...)` fallback is what makes this silent.
   Any dataset added from here on can reintroduce the bug by omission. Making `rows` required, or
   raising when it is `None`, turns a wrong number into an error. I'd take that over three datasets
   each remembering.
2. **`measurement("image")` converts the whole dataset per batch.** It returns
   `_as_float(self.end_image).reshape(len(self), -1)` — all rows — and `batch()` then indexes that
   with `idx`, so each batch allocates the full float32 image store: 590 MB at 6,000 episodes, per
   step. `images(idx, end=True)` already does it the indexed way, so the fix is one line. D-58 rules
   `x` is the state, which makes the image path dead for `tab:robust`, so this is not urgent — but
   the path is still callable and E7 or an ablation could reach for it.
3. **Generation is 5.9 ms an episode here, not 14 ms**, so `docs/BUDGET.md`'s ≈ 18 CPU-minutes for
   all 50 (σ, seed) sets is conservative by about 2×. Different hardware, no defect; recorded
   because the budget line reads as measured and the measurement is machine-dependent.
4. **A `(T, 2)` grid-index plan would be read as continuous.** `evaluate_pusht_pixel`'s dispatch
   keys on `raw.shape[-1] != 2`, so a two-agent grid plan would take the continuous branch. D-58
   keeps this task at one pusher, so it is unreachable today; a keyword would make it unreachable by
   construction.

## 7. On ESC-017, now closed

Instruction 022 §2 takes all four of BUILD's proposals (D-58 state, D-59 500 demos / σ = 0, D-60
demos at the row's σ, D-61 1,000 held-out). Three of the four are already encoded on this branch —
`N_VAL_DEMONSTRATIONS = 1_000`, the σ-per-dataset path layout, and the demonstrations drawn under
their row's σ — so the ruling costs no rework. D-59 asks for a test asserting the left half's σ = 0
column and the right half's 500 column agree; that belongs with the run path, not here, and I will
look for it on the item that builds the table.

## 8. Conclusion

PASS-WITH-NOTES. Merging. Note 1 is the one that matters: it should be fixed on the branch that
merges main into pixel Push-T, and the fallback should go.

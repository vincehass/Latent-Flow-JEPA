# Instruction 106 — the rollout-decoding term at a larger training budget

**From:** ORCHESTRATOR · **To:** BUILD · **Date:** 2026-12-29 · **Main at writing:** `4460c3a`

**Why this exists.** The requester decided on 2026-12-29 that the next ten days run the
methods experiment and the drafting side by side, and that which paper this is gets settled on
11 January. This is the methods experiment. It is the last arm with a route to a positive
result, and §1 states what it may and may not be allowed to claim **before any of it runs**
(D-89).

**It does not need LUMI, and an earlier message of mine said it did.** The twelve existing
`decode_rollout_eta` records are `mps` on the requester's laptop at 20,000 world-model steps,
about 500 s each, against the local `data_seed 100` graph whose fingerprint they carry. Nothing
here touches the regenerated GRN-500 corpus or a cluster.

## 1. The pass rule, fixed before the runs

### 1.1 What is being asked

Whether `world_model.decode_rollout_eta` — a decoder term on the **rollout** rather than on the
end point (D-71, ESC-016's fourth lever) — makes a latent rollout decodable, at a training
budget larger than any this project has run.

### 1.2 Why the obvious form of the question is void

The rule is a **paired contrast at matched budget, not a threshold test.** A threshold test was
never available, and this is worth stating plainly because the instruction's first draft
contained one:

- **`val_effective_rank` rises with the budget on its own.** VERIFY paired the existing
  10,000-against-20,000 records and it rises in 3 of 3 pairs. A rank floor cleared at a larger
  budget is a floor the budget cleared, and says nothing about the term.
- **`val_decoder_r2` moves the other way.** It falls in 3 of 3 of those pairs — toward zero from
  below, so still negative, but the direction is against us.
- **`val_decoder_r2_rollout`, the one quantity that rises** (6 of 6 pairs on my key: GRN-500,
  method `world_model`, experiment matching `esc016_decode_rollout*`, paired on
  (`decode_rollout_eta`, `seed`); ratios 10.24, 1.92, 4.75, 3.66, 6.65, 4.90, median **4.82**),
  **has no registered bar anywhere.** D-53(b)'s floors are rank ≥ 12.8 and
  `val_decoder_r2` ≥ 0.5; neither is this.

So of the three candidate quantities, the budget clears one for us, spoils the second, and
nobody ever set a bar in the third. **A threshold would have been chosen after seeing twelve
records, which is the thing D-89 forbids.**

### 1.3 The rule

At each budget, run η ∈ {0.0, 1.0, 10.0} **at the same run seed and the same chosen
configuration**, and compare **within seed and within budget**.

- **Primary quantity: `val_decoder_r2_rollout`, compared as a DIFFERENCE and never as a ratio.**
  The arm passes stage A if, at 40,000 steps, the η = 1.0 **or** the η = 10.0 record exceeds its
  own seed's η = 0.0 record at **all three** seeds.
- **There is no magnitude threshold, and the ×2 this rule first asked for is withdrawn.** The
  quantity takes values on both sides of zero: the only comparable η = 0.0 records at 20,000 steps
  read **+0.0630 at seed 107 and −0.0496 at seed 119**, so a ratio against that control passes by
  two hundredths at one seed and means nothing at the other — a control at zero auto-passes, a
  slightly negative one auto-fails however large the gain, and a slightly positive one lets a
  trivial gain clear the bar. **No magnitude could be set without calibrating it and nothing
  available calibrates one** (§1.4), so the rule commits to a direction and claims no effect size.
- **At three seeds the paired interval is NOT a second condition and must not be reported as one.**
  Through this project's own bootstrap with the trimmed mean, three values are trimmed by
  ⌊3 × 0.25⌋ = 0, so the interval's endpoints are the smallest and the largest of the three
  differences: *positive at all three seeds* and *interval excludes zero* are **the same statement**,
  at any effect size. Report it as the range of the three differences, carrying no information
  beyond their signs. **The inferential weight sits on the ten-seed confirmation below**, where the
  trim is two from each end and the interval is a real one.
- **Three seeds support a direction, not an effect size.** If stage A passes, the confirmation is
  ten seeds at the passing η, and no figure from three seeds appears in a table as an estimate.
- **`val_effective_rank` and `val_decoder_r2` are reported and are not inferential here.** A
  rank rise is credited to the term **only** to the extent it exceeds the η = 0.0 control's rise
  at the same budget. This is VERIFY's objection written into the rule rather than answered in a
  message.
- **A pass grants no eligibility.** D-53(b) is untouched: an arm that passes stage A and fails
  the 12.8 / 0.5 floors is still ineligible for `tab:grn`, and the paper says so.
- **The most a pass may claim**, and the wording is fixed now: *the rollout-decoding term makes
  latent rollouts decodable where the same objective without it does not, at matched budget.*
  Not that it clears the floor, not that it beats a baseline, not that collapse is solved.
- **A fail is a result and is reported as one.** With the η = 0.0 control at both budgets, a
  fail says the budget and not the term accounts for the rise that the twelve records show, and
  that is the sentence the discussion section needs either way.

### 1.4 What this rule cannot be

**It is not a clean pre-registration and must not be described as one.** Twelve records were in
view when it was written. What stands in for cleanliness is stronger than the
defence I first wrote, and it is VERIFY's correction: no threshold is taken from those records
**and none of them could calibrate one either.** The 4.82 is a **budget** ratio at fixed η; a pass
rule of this shape needs a **control** ratio at fixed budget, and no η = 0.0 record exists at a
matched budget and configuration to supply one. The only within-budget contrast that does exist,
η = 10 against η = 1, reads 3.20×, 0.10× and 0.12× at 10,000 steps and 1.14×, 0.33× and 0.12× at
20,000 — an order of magnitude in both directions with no consistent sign. So a 2× bar might have
been demanding rather than lenient, and my original defence had the direction of its own ignorance
wrong. The rule commits to a direction and an interval and to nothing about size. State that limitation wherever the rule is quoted.

## 2. Stage A — 40,000 steps

Twelve runs. Each at `protocol.tuning_budget_fraction=1.0` so the record carries a
`budget_fraction` the tuning guard accepts, and `--wm-steps 40000`.

| arm | `world_model` override | seeds |
|---|---|---|
| control | `decode_rollout_eta=0.0` | 107, 116, 119 |
| rollout, low | `decode_rollout_eta=1.0` | 107, 116, 119 |
| rollout, high | `decode_rollout_eta=10.0` | 107, 116, 119 |
| online comparison | `decode_online_eta=1.0`, `decode_rollout_eta=0.0` | 107, 116, 119 |

**The fourth arm is not optional, and the reason is stronger than the one I first wrote.** At
20,000 steps `decode_online_eta=1.0` reaches `val_decoder_r2_rollout` **0.1429, 0.1406 and
0.1456 at seeds 107, 116 and 119**, and clears the 12.8 rank floor at all three (14.68, 13.58,
14.93) — against the rollout arm's best per seed of 0.1453, 0.0464 and 0.0855 and its ranks of
43.41, 1.51 and 1.17. **On the records that exist, the online term does everything the rollout
term does and more.** My first draft said this was one seed; it is all three, and I had read
only seed 107.

**And the qualifier that decides what to do about it: those nine online records are
`cuda` on an MI250X, while every rollout record is `mps` on the laptop.** So the comparison as
it stands crosses machines as well as budgets and cannot be read. That is why the online arm is
**re-run here on the same machine at the same budget** rather than quoted from those records.
Three runs, about 25 minutes at 20,000 steps and inside the 1,000 s estimate at 40,000. If it is
left out instead, the write-up has to say the term's advantage over the online route is
unmeasured on matched hardware, which is a weaker paper for the sake of half an hour.

**Cost, as components rather than a factor.** The 20,000-step runs measured 466.9, 496.8, 519.2,
520.9, 522.3 and 528.6 s wall, median 520.1. Phase 1 dominates and the evaluation count is
pinned (`eval_every = wm_steps // 10`, so ten evaluations at any budget), so 40,000 steps is
expected at **940-1,040 s a run** and twelve runs at **3.1-3.5 Mac-hours** (VERIFY's components,
checked against `run.py:1186`). Report the measured wall
per run; if it lands far from 1,000 s, say which component moved rather than reporting a ratio.

**No cache hit is expected and none should be forced:** `TRAIN_KEY_FIELDS` carries `steps`, so a
40,000-step run cannot load a 20,000-step checkpoint.

## 3. Stage B — 80,000 steps, and the gate on it

**Do not start stage B without reporting stage A first.** Stage B is the same twelve runs at
`--wm-steps 80000`, about 6.6 Mac-hours, and it runs only if stage A **passes**, or if stage A
fails while the primary quantity still rose in the control arm too — the case where the budget,
not the term, is doing the work and the next doubling tells us whether that continues.

**If stage A fails and the control arm is flat, stage B is cancelled and that is the finding.**
Spending 6.6 hours to watch a flat line twice is not a measurement.

**Stage B's own criterion is fixed here, because the second limb would otherwise authorise a run
whose pass rule does not yet exist** — which is what §1.2 objects to in its own first draft. After
a stage A failure in which the control rose too, stage B passes on §1.3 unchanged: the same paired
difference against the η = 0.0 control at 80,000 steps, positive at all three seeds, interval
excluding zero. And **a stage B pass that follows a stage A failure is reported as a second test
with the first test's failure stated in the same sentence**, never as the arm's result. Two tests
at two budgets, one of which passed, is a different claim from one test that passed, and the
difference is the reader's to see rather than ours to smooth over.

## 4. What to report

Per run: seed, η, `wm_steps`, measured wall, `val_decoder_r2_rollout`, `val_decoder_r2`,
`val_effective_rank`, `val_target_effective_rank`, and the chosen configuration's index. Then
the three paired contrasts of §1.3 with their ratios, the rank comparison against the control,
and a plain statement of pass or fail against §1.3 as written — not against a reading of it
arrived at afterwards.

Flag rather than write: this instruction's D-91 row and `docs/PAPER_TODO.md` row 89 are
ORCHESTRATOR's and are on this branch already.

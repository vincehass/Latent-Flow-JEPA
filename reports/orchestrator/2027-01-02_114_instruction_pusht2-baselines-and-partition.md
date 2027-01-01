---
role: ORCHESTRATOR
report: 114
date: 2027-01-02
to: BOTH
items: [M4.2, E9, P7]
based_on: [reports/build/2027-01-01_097_pusht2-closed-loop-planner.md, reports/verify/2027-01-01_167_pr150-digest-anchor.md]
deadline: 2027-01-11
gpu_hour_budget: 0
---

# Instruction 114

Instruction 111 established that one learned arm under the receding-horizon planner scores
**0.0000 on 100 episodes against a ceiling of 0.5300 measured on those same 100**. That is the
first Push-T zero of ours that is attributable rather than unexplained. This instruction fills the
table around it.

**The requester's words, 1 Jan 22:47: "where is other methods, LPDM, DINO, other world model, I
feel you are not doing what you have promised".** He is right. Under the closed-loop protocol the
main results table has exactly one cell: PLDM and SIGReg-WM have Push-T records only under the
open-loop protocol instruction 111 showed to be uninformative, and HWM and LatDiff have none on
that task at all.

## §0 What is already running, and why the order is what it is

The requester was given this line before this instruction existed, because the Mac had been idle
for most of two days and that cost more than any ordering question:

> stay on `build/111-pusht2-closed-loop` and run the closed-loop queue: PLDM at seeds 0-9 with the
> ceiling, then SIGReg-WM at seeds 0-9 with `--no-ceiling`, 100 episodes each, reporting after each
> method.

**The assumption in that line is BUILD's to check, not to take from me:** the ceiling is treated as
a property of the episode set and the planner rather than of the method, which is what makes the
queue about 4.75 hours instead of 6.5 — the ceiling is 660 s of the 1,195 s per run. **Verify seed
by seed that both methods see the same episodes before reusing PLDM's ceiling for SIGReg-WM. If
they do not, run both with it and say so.**

## §1 THE VARIANT SWEEP IS DROPPED. Five arms are one closed-loop row per seed

**Confirmed independently of BUILD's report**, by diffing every LF arm's selected configuration key
by key, deduplicated, `_smoke` excluded:

| task | arms | keys differing | phase-1 keys present | phase-1 keys differing |
|---|---|---|---|---|
| `pusht2` | lf_cem, lf_gfn | 23 of 67 | 20 | **0** |
| `grn500` | all five | 26 of 80 | 27 | **0** |

Every differing key is under `method.*`, `planner.*` or `search_space.*`. The phase-1 count is the
positive control: 20 and 27 such keys exist and none of them differs. **So the five share their
world-model spec exactly and differ only in how they search, and §3's frozen planner replaces
precisely those keys.** Running all five would print one result five times.

**Do not run lf_cem, lf_gfn, lf_gfn_product or lf_joint under the closed-loop planner.** The
closed-loop column takes one distinct value per seed.

**Also found, and BUILD did not mention it:** on `grn500`, `lf_shoot` sits at `seed` 100 with no
`tune.config_index` while the other four are at 103 / index 3. Provenance rather than spec, but
those records come from a different tuning run and must not be read as one sweep. A FINDINGS row is
owed; see §5.

## §2 THE PARTITION ARM, AND IT GOES FIRST

**No `partition: False` Push-T record has ever existed.** Counted over every deduplicated `pusht2`
record, `_smoke` excluded: `world_model.partition` is `True` in 80 and absent in 70, and `False` in
none. **The causal partition is the contribution this project is named after and it has never been
ablated on this task.**

It is the right axis and not a consolation: it is a **phase-1** key, so the closed-loop protocol
does not replace it and the arms genuinely separate, unlike the five; `WorldModelConfig.partition`
already exists so no model code is written; and `latentflow/models/world_model.py:29-33` records
that the appendix lists LF and "LF, no partition (same d)" as separate rows in `tab:cipe` and
`hyp:partition`, with a note that they must not collapse to the same model. **The row is already
owed, not invented now to fill a gap.**

1. Run the existing arm with `partition: false`, **seeds 0-9, 100 episodes**, through
   `scripts/i111_pusht2_learned.py`. About 8.5 minutes a seed, nearly all of it training.
2. **This goes ahead of the existing arm's remaining nine seeds.** A contribution that has never
   been ablated is a worse hole than a zero measured at one seed rather than ten — the coordinator's
   ruling, 1 Jan 22:41.

**Carry this caveat with the result from the start, not after the numbers:** with the arm at 0.0000
and the ceiling 0.5300, **both partition arms may land on zero**, in which case the row says the
partition does not rescue the planner rather than ranking the two. That is still a result and still
owed, but it is not an ablation with range until one arm moves.

## §3 HWM AND LATDIFF, AT DEFAULTS, WITH THE BIAS DECLARED

All five baselines **can** run: `PLDMWorldModel`, `SIGRegWorldModel`, `LatDiffWorldModel`,
`HWMWorldModel` and `DINOWMWorldModel` all subclass `WorldModel`, so each inherits `.encode` and
satisfies `model_scorer`'s contract with no new code. There is no technical reason any never ran.

3. Run **HWM** and **LatDiff** at seeds 0-9, 100 episodes, after §2. About 2.8 hours together.
4. **DINO-WM stays out** — it is never run on state observations (standing decision).

**Two honesty points. Both go in the instruction, the report AND the table's caption, not only in a
report.**

- **PLDM and SIGReg-WM were tuned on Push-T (30 records each). HWM and LatDiff never were**, so
  they run at defaults against our tuned arm. **That comparison is biased in our favour** and a
  reviewer will say so. State it wherever those rows appear. If a tuning budget for those two fits
  before the 11th, cost it and say so rather than assuming it does not.
- **HWM has its own `HierarchicalPlanner.plan()`.** Under the frozen planner that is replaced, so
  the row measures **HWM's model, not HWM's method**. Legitimate — it is exactly the "does it rank
  like the world" comparison — but it is **not** "we beat HWM", and the caption must say which.

## §4 PROFILE EMISSION AND THE FIELD'S METRICS

5. **Pull main before the GRN-500 work.** PR 153 adds `expression_metrics` — MAE, the correlation
   of the predicted delta, and top-k DE-gene overlap with its analytic chance level — computed from
   `x_T`, `o_0` and `x_star`, which `evaluate_grn` already had and never passed on.

**Why this is in an instruction rather than left to land quietly.** `distance_ratio_to_start` is
**ours**: no reviewer in this area will recognise it, and it is a ratio-of-means. The literature
reports MAE, delta correlation and DE overlap. **Both travel together from now on** — ours is
comparable across our runs, theirs with published work. **Do not drop the ratio.**

**No committed GRN-500 record holds a profile** (checked across `main1`, `main1_tune`,
`grn500-oracle`, `i106_rollout_40k`, `i106_rollout_80k`, `i108_rank_fidelity`; the only long array
is `val_per_dim_std` at 128 latent dimensions). So these metrics are a **re-run** for the existing
corpus, not a recompute — I asserted the opposite to the coordinator and corrected it. From the
next run onward they are free.

Measured here already, same 20 episodes, data seed 2, eval seed 12345, split none:

| | blind plan | constant 5 genes | doing nothing |
|---|---|---|---|
| MAE to target | 0.8616 | **0.5731** | 0.7500 |
| delta correlation | 0.2191 | **0.8249** | — |
| top-20 DE overlap | 0.0475 | **0.6575** | chance 0.0400 |
| our ratio | 1.1958 | **0.5977** | 1.0 |

A policy consulting neither state nor dynamics recovers two thirds of the top DE genes; blind search
sits at chance. **That is F-31 in the metrics the field reports.**

## §5 FOR VERIFY — two register entries, in priority order

6. **§6 of instruction 111's pass rule cannot fail as written.** Both the arm and the floor are
   zero on all 100 episodes, so the bootstrap returns `+0.0000 [0, 0]` — an interval that could not
   have been anything else. BUILD said so rather than reporting it as a pass, which was right.
   **A pre-registered comparison that cannot fail belongs in a register, not only in a report.**
   The quantity that does move is that the arm captures **0.41 %** of the log-reward gain the true
   dynamics capture (reproduced here from the record: floor −0.021974, arm −0.021904, ceiling
   −0.005175), so it is not identical to an uninformed scorer, just nowhere near a success.
7. **The `lf_shoot` provenance split in §1.** A FINDINGS row, not an addendum.
8. **0.5300 is this planner's ceiling at 27,648 imagined sub-steps, not the task's.** I measured
   0.187 with a smaller budget. **Wherever that number is quoted, its budget goes with it.** The
   coordinator has already sent it once without.

## Schedule and budget status

Zero GPU-hours: all Mac. Roughly 7 hours of queue, which does not all fit tonight — the order above
is the priority, and anything unfinished is the tail. Deadline unchanged: results freeze 11 Jan.

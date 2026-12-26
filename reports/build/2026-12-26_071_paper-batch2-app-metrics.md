---
role: BUILD
report: 071
date: 2026-12-26
item: "Instruction 042 §3, batch 2 — `app:metrics` and the E5/E9 prediction text, sixteen rows"
status: done
branch: build/042-paper-batches
pr: ""
commit: 55949ac
instruction: reports/orchestrator/2026-12-25_042_instruction.md
tests: "not run — no repo source changed on this branch; the paper checker's sabotages are in report 070 §3"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: ""
results_written: []
decisions_used: [D-27, D-29, D-38, D-40, D-41, D-44, D-62, D-78]
deviations: [DEV-001, DEV-002, DEV-007, DEV-015, DEV-019]
escalate: false
blockers: []
---

# Report 071 — batch 2

Sixteen rows: **8, 9, 10, 12, 22, 28, 32, 33, 35, 37, 47, 55, 69, 70, 71, 76**. All applied to
`paper/latent-flow-v2/appendix.tex` (the `app:metrics` description and the E5 and E9 paragraphs) and
`main.tex` (the limitations paragraph). **Nothing from `paper/` is committed.**

Report 070 §1 stands unchanged: **there is still no way to compile.** The structural checker passes —
`files: 3  labels: 56  refs: 114  cites: 113` all resolving, braces and environments balanced — and
that is a structural pass, not a typesetting one. Its four sabotages are in report 070 §3 and are not
repeated here.

## 1. Two rows in the batch that I did not apply

Report 069 §4 put 15 `app:metrics` rows and 3 `tab:predictions` rows in this batch, 18 in all. **Rows
36 and 44 are not applied**, because their `app:metrics` share turned out to be nothing:

- **36** is about `app:common`'s *Tuning* text — which validation episodes a configuration is
  selected on. Its only connection to `app:metrics` is that the selection metric is SR. It belongs to
  batch 4 with `app:common`, and splitting the sentence across two batches would leave the definition
  in one and its use in another.
- **44** asks for a `tab:ablation` **environment that does not exist** in the draft, in `app:design`.
  Its `app:metrics` share is the effective-rank note for the no-VC row, which has nowhere to point
  until the table exists. Batch 6 creates it.

Neither is deferred for difficulty; both are in the wrong batch, and report 069's grouping by target
column is what put them there. I would rather say so than apply half a row.

## 2. What changed

**Success rate.** Row 37 replaced "set so that the expert succeeds on 100 % of validation episodes",
which does not determine a number, with the actual rule: the smallest such threshold,
`nextafter(max distance, +inf)`, **pooled over 200 validation episodes × 10 seeds and not calibrated
per seed** — plus what pooling costs (each seed is a different graph with its own `x*`, so the
per-seed maxima are not on a common scale and one τ is set by the hardest seed's geometry), that the
per-seed thresholds are stored and their spread reported, that 200 and not 5,000 episodes calibrate
it (ESC-003), and that a maximum keeps moving long after a mean settles. Then the part that changes
how τ should be read: the reference picks the **same knockout set in every episode** (six of six on a
60-gene graph), so the distances τ maximises over are the simulator's noise rather than
episode-to-episode difficulty. **τ is a quantile of the noise**, and the appendix now says so instead
of describing 200 episodes as a sample of conditions.

Row 9 removed "dynamic-programming expert" here and in the optimality gap. Rows 28 and 32 added that
Maze2D SR is a **joint** event behaving like `p^N` (0.225 / 0.025 / 0.000 / 0.000 at N = 1, 2, 4, 8;
best-of-128 still 0.000 at N = 2; at N = 8 with no noise at all, 0.000 at a 0.755 collision rate), so
a 0.000 cell is a property of the criterion and not a method's failure, and defined `SR_agent` with
**`≤`, not `<`**, flat in N (0.225 / 0.147 / 0.158 / 0.149) and carrying no collision term (0.149
against 0.066 at N = 8 once collisions gate it).

**Collision rate** is a new `app:metrics` item (row 33), with the rule that it is printed in the same
table as `SR_agent` every time, and the reason: 0.635 of N = 8 episodes collide, so a per-agent
number alone reads as better coordination than it is.

**Optimality gap.** Row 9's greedy oracle, and row 12's correction that log-reward units change the
**estimand and not the units** — Jensen, the non-monotonicity, each column stating which estimand it
reports, nothing converted between scales, and an explicit refusal to call it a reparametrisation or
to claim the ordering is preserved.

**NashConv.** Row 8 softened "This is a lower bound on the true value" to a lower bound **in the
candidate dimension**, with the reason it is not one overall (the 64-opponent sample mean makes a
max-of-means biased upward, and the two effects need not cancel) and the measurements: at or below
the exact value about half the time when 200 candidates cover the space, 85 % when the space is
larger. Row 22 added that on PushT-2 **both pushers idling is a Nash equilibrium** with NashConv 0 —
the same value a coordinated success gets — so NashConv is always printed next to SR there. Row 10
added the GRN-500-2A log-reward sentence, tied to its not-run status rather than presented as a
measurement.

**DE-gene F1, PDS, MAE.** Row 35: the column tests a predicted **mean shift**, not a distribution;
the residuals are the simulator's, so nothing here rewards predicting the right variance; the stated
FDR 0.05 **does not carry its usual meaning**, because the test sees a pure location shift; it
behaves as a threshold (1.125 control sd when one gene responds, 0.605 when all do) and **saturates**
at 2.6 sd where p floors at 6.212e-12. Row 55: on Perturb-seq the predicted population is
**subsampled to the true population's size**, seeded per condition (11,855 controls against a median
301 per held-out double), with GRN-500 unchanged — one axis of difference, stated as one. Row 47:
PDS is `(strictly closer + half ties)/(n−1)`, in [0, 1], **0 best, 0.5 chance, 1 worst, lower is
better**, reported as the raw normalised rank and not the `1−2·PDS` or `[−1,1]` rescalings, with the
chance line printed and both dependencies named (L1, not Euclidean; the stratum's measured
conditions).

**Trajectory diversity.** Row 71: the ceiling `ln 1000 = 6.9078` nats, that a uniform GRN-500 policy
whose true entropy is `3 ln 501 = 18.65` measures 6.9078, and the calibration 2.08→2.07, 3.30→3.28,
4.83→4.75, 8.99→6.81, 13.82→6.91, 18.65→6.9078. So it separates collapsed from healthy and cannot
order two healthy planners. The metric is unchanged; only the ceiling is now printed beside it.

**E5 (rows 69 and 76).** The setup listed three panels including GRN-500-2A; it now lists two and
says the third was not run. A new analysis item states which panel is exact (the coordination game,
all `2^2` plans enumerated) and which is a lower bound (Maze2D-2, `5^50` joint plans an episode), that
**a lower bound below a ceiling is weaker evidence than a measurement below it** because it is
consistent with the true value being above the ceiling, that the Spearman conjunct is unaffected, and
that Maze2D-2's panel is weakly conditioned for a second reason — the baseline is dominated by
`exp(−19.36) ≈ 3.9e-09` and the −1 collision branch, so most per-episode gains are exactly 0 or
exactly 2/64. It ends where VERIFY put it: this is the **same argument** that removed Maze2D-2's
NashConv column from `tab:twoagent`, and it cannot hold there and not here, so P4 is reported as
resting on one exact panel and one that is both a lower bound and weakly conditioned. **P4's
pre-registered statement and decision rule in `tab:predictions` are untouched.**

**E9 (row 70).** A new item reports `prop:cem`'s premise beside the verdict: the proposition assumes
a mirror-symmetric objective, CEM optimises the frozen world model's `log R̂` and not the simulator's
reward, the **true** reward is symmetric to about 5e-7 (MuJoCo, 40 random plans on each of 2
episodes, the residual being integrator float noise), and whether the **learned** reward is symmetric
is a property of training. Both readings are spelled out — if it is symmetric a null P7 is evidence
about `prop:cem`; if it is not, the CEM mean had no symmetry point and a null P7 is a result about the
world model. The recorded gap is named, and the smoke-budget measurement **0.77** is printed with its
interpretation (77 % of the spread CEM ranks by, i.e. no usable symmetry) and its caveat (expected at
50 training steps, and the reason the quantity is reported rather than assumed). **P7's statement and
rule are untouched.**

**Limitations (row 76).** `main.tex`'s limitations paragraph now says that two pre-registered panels
did not survive to measurement and what that costs P4, rather than letting the remaining evidence
read as the whole.

## 3. What these rows still owe

Every row in this batch except **8** and **9** names at least one target outside `app:metrics` — the
`tab:grn`, `tab:twoagent`, `tab:cipe`, `tab:perturbseq` and `tab:ablation` captions, `tab:twoagent`'s
columns, and E6's figure. Those are batches 3, 5 and 6; the rows are marked here as applied **for
this batch's target only**.

Two targets in rows 69, 70 and 76 are not deferred but **cannot resolve yet**: E5's figure caption and
the verdict cells of `tab:predictions`. The figures are generated by `scripts/fig_e5.py` rather than
written in the source, and a verdict cell is written when the experiment's numbers exist. Writing
either now would be `PROTOCOL.md` §5.11's defect — a pointer to a thing that does not exist. The
substance of all three rows is in the E5 and E9 paragraphs, which do exist.

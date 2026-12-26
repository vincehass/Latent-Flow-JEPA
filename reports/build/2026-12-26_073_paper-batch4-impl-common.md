---
role: BUILD
report: 073
date: 2026-12-26
item: "Instruction 042 §3, batch 4 — `app:common`, `app:impl`, `tab:hparams` and `app:notation`, thirteen rows; plus the README's licence section"
status: done
branch: build/042-paper-batches
pr: ""
commit: d44d64b
instruction: reports/orchestrator/2026-12-25_042_instruction.md
tests: "not run — no code changed; README.md is the only committed file edited"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: ""
results_written: []
decisions_used: [D-5, D-10, D-18, D-37, D-39, D-52]
deviations: [DEV-003, DEV-006]
escalate: false
blockers: []
---

# Report 073 — batch 4

Thirteen rows: **1, 4, 16, 17, 25, 26, 29, 30, 31, 34, 36, 43, 46**. Applied to `app:common`,
`app:impl`, `tab:hparams` and `app:notation` in the local paper source, and — this batch alone — to
**`README.md`, which is committed**, because row 1 names it. Still no compile; the structural checker
passes at `labels: 56  refs: 122  cites: 114`.

## 1. `app:common` — Seeds and Tuning

**Row 30** put the tuning exception in the Seeds bullet, which otherwise says a seed fixes the graph:
read literally, configuration *j* at seed 100+*j* would train on graph 100+*j* and selection would
partly reward graph luck. All 20 configurations share **one** tuning graph and dataset (seed 100)
while the run seed stays 100+*j*, and the tuning graph is **not** one of the ten evaluation seeds, so
no evaluation seed selected its own hyper-parameters.

**Row 29** made the budget honest: **at most** 20 configurations, drawn **without replacement**.
**Row 34** gives the reason it is "at most" — the five LF methods share one world model per (task,
seed) and the `world_model` block is tuned once, which is what lets `tab:grn` isolate the planner;
with those keys out of the search spaces, LF-GFN, LF-GFN-⊗, LF-Joint and LF-CEM have 4 configurations
each and **LF-Shoot has 1**, so the pre-registered "20 per (method, task)" is not literally true of
any LF row. The external baselines keep full per-method tuning. The appendix now says a reader who
takes 20 for a constant would read LF-Shoot as under-tuned when it has one configuration to choose
from.

**Row 36** defines what "selected on validation" means, which the appendix named without a metric: a
**validation episode set** of 50 episodes from a validation seed disjoint from the test seed, the ten
run seeds and the tuning seeds, scored by the true simulator on success rate with mean final distance
as tie-break — plus the three properties that are easy to miss: its target is an **admissible**
composition where the test target is a **held-out** one, so the sets differ in kind and not only in
seed; it is **half** the test set's size, which is a cost of the half-budget envelope and not a
convenience; and the metric is τ-dependent, so wherever a planner was selected on something else the
paper names what.

**Row 46** states the world-model metric as used — variance-normalised `Σ‖ẑ−y‖²/Σ‖y−ȳ‖²`, invariant
to a constant offset, `inf` for a target constant to floating-point precision so such a configuration
ranks last — the **validity floor that gates before ranking** (effective rank of `z_T` ≥ 0.1·d and
decoder gene-space R² ≥ 0.5), named as a filter on eligibility rather than a second criterion, and
two consequences stated plainly: this selects the best **predictor** and not the model the best plan
is found under, since no planner is in the loop; and **the first selection was withdrawn and the
sweep re-run**, because the earlier metric divided by `Σ‖y‖²` and so rewarded a large constant offset
— it chose a configuration with `E‖y‖² ≈ 86,485` against about 35 for the other nineteen, which ranked
9th of 20 on absolute end-point error and 2nd worst on the decoder loss.

## 2. `app:impl` and `tab:hparams`

**Row 4**: `tab:hparams`'s "K=64 negatives" now reads "K=64 candidates (63 negatives drawn from ϱ)",
agreeing with the main text's bound over K candidates with a ceiling of log K, which is what the code
implements.

**Row 17**: the sentence "tuned in ranges taken from the respective papers" was **not accurate**. It
now says which six ranges are ours because the papers state none — SIGReg-WM's λ grid, PLDM's four
loss coefficients and its exploration mixture, HWM's macro length and hierarchy depth, LatDiff's
guidance weight — and explicitly that SIGReg-WM's projection grid is **not** among them, since both
our values are published. **Row 16** adds LatDiff's denoising steps as the same kind of case: {10, 30}
sit inside that paper's own ablation but are not its published setting (5 training steps, 3 at
inference), so they are labelled as ours.

I did **not** list the ranges themselves. My first draft said "tuned in the ranges listed below" and
then listed nothing — a promise the text did not keep. The ranges are `PAPER_TODO` row 14, which is in
bucket (b) because they need reading off the source papers, so the sentence now points at the released
configuration files and keeps a `\TODO` naming what is still to be read.

**Row 26** (and **31**): a new paragraph gives the per-gene model log-reward
`log R̂ = −‖D ẑ_T − x*‖²/G`, G = 500, with the reason (the unnormalised reward spans ~380 nats, which
would make β ∈ [1,16] an argmax and `prop:tb`'s premise false here) and the statement that the
**environment** reward is untouched so no reported metric changes units. Then the part that is easy to
get wrong: the normalisation is a monotone transform, so every **rank-based** planner is bit-for-bit
unchanged, but **PLDM's MPPI is a softmax and is not rank-based**, so for that row the normalisation
acts as a 500× temperature change. PLDM's two published temperatures are kept and read per gene,
because measured over 500 plans both make the softmax an argmax under either reading (largest weight
1.000000 literal; 0.9988 and 0.9613 per gene; effective sample size 1.00–1.08 of 500) — so rescaling
would change no plan and would invent two numbers the source does not state. The consequence is in
print: **on GRN-500 PLDM plans by a 500-sample argmax, not by the softmax its paper describes**, at
every temperature in the grid, so the sweep cannot distinguish them. Row 26's `app:notation` half
puts the per-gene form beside `R̂` in the symbol table.

**Row 43**: a paragraph on what the DINO-WM row does and does not test — the **architecture is not
reproduced** (frozen DINOv2 ViT-B/14 with a transformer over patch tokens, against our shared ConvNet
to one 128-dimensional latent and shared 3×256 MLP, because equal treatment fixes the encoder size
across all nine methods), so the row tests DINO-WM's **objective** and not its representation and a
weak column is **not** evidence against pre-trained visual features; and that "pre-trained" has no
analogue at this size, so the encoder is frozen after a warm-up or from initialisation with the
validation rule picking. The asymmetry is named: a warm-up trains against a stop-gradiented target
with no anti-collapse term, which is the collapse mode InfoNCE and SIGReg exist to prevent and the
real DINO-WM never faces. Effective rank of the frozen features is reported beside the row.

**Row 25**: a reproducibility paragraph stating that Maze2D and PushT-2 depend on the MuJoCo version
— one minimum distance moved in the third decimal — that it is pinned at 4.1.0, and that every record
carries it alongside the pinned PyTorch version.

## 3. Row 1 touches a committed file

Row 1 asks for SERGIO's licence in the appendix **and the README**. The appendix now cites commit
`a6190b7` ("v1.0.0", 2020-07-29), GPL-3.0, used unmodified as an external dependency and not
distributed with our MIT code. `README.md` gets a matching **Licence and third-party code** section,
with the full commit hash and the point that matters for a redistribution question: the clone lives in
git-ignored `third_party/SERGIO/` and is never vendored or committed, so anyone reproducing GRN-500
clones it themselves and is bound by its licence and not by ours.

Both claims were checked rather than assumed: `LICENSE` is MIT, and the commit and GPL-3.0 come from
`docs/DATA.md`'s pin row, not from memory.

## 4. Still owed

- **26, 31, 34, 36, 43** owe `tab:grn`'s, `tab:cipe`'s and `tab:robust`'s captions and `tab:grn`'s
  PLDM row — batch 5.
- **31** also owes `app:baselines` — batch 6.
- **43** owes `sec:experiments`'s methods list; the substance is in `app:impl`, and the main-text
  sentence is a short pass I would rather do with the other main-text rows than alone.

Rows 1, 4, 16, 17, 25, 29, 30 and 46 are complete.

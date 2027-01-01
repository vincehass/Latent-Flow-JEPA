# The shared component, what the rank floor measures, and the one controlled test that follows

Written 2026-12-30 in the project thread that read SADL (arXiv:2611.21596v2) against this
repository. It records two findings and **pre-registers one measurement before it is built**, which
D-89 requires and which is the whole reason this file exists rather than a paragraph in a report
written afterwards. The register entries it implies (a FINDINGS number for §1, a DECISIONS number
for §3's rule) are left for the orchestrator to allocate on merge, because four pull requests are
open against the registers and a number chosen here would collide silently.

## 1. Two properties of our own instruments, measured

**Our anti-collapse term is blind to a component shared by every sample.** `WorldModel.vc_loss`
centers its input on its first line, so adding the same vector to every row cannot change its value
and cannot produce a gradient along that direction. Measured at d = 128 on 400 samples: the value is
identical to eight digits at offsets of 0, 1, 10 and 100, and the gradient's component along the
shared direction is at float32 noise (below 1e-9). The end-point term is blind to it for a different
reason — it is minimised by any two encoders that agree, including two that agree on a constant.
SADL's Section 3.1 attributes the same invariance to a batch-normalised projector. **We have no
projector and no `BatchNorm` anywhere in `latentflow/`, so its mechanism is not ours and no sentence
of ours may say it is; the invariance is ours, by the centering we perform ourselves.**

**`effective_rank` cannot see the latent's scale, and is lowered by a shared component.** Two
separate facts, and the first was misstated in the first draft of the audit (corrected from another
thread's F-27, which measured it independently the same hour):

- It normalises the singular values by their sum, so it is **scale-invariant by construction**: one
  fixed sample scaled by 1e-9, 1 and 1e9 returns the same number to six decimals. A rank of 111 at a
  per-dimension standard deviation of 3.3e-5 — the ten SIGReg-WM PushT-2 finals — therefore says
  that what variation exists is spread out, and says **nothing whatever** about its size. The size
  has to be read from `per_dim_std_*` or from the `mean_energy` field this change adds.
- It is computed on the matrix as it stands, so a component shared by every sample is a rank-one
  direction with a large singular value and **lowers** the score. Measured with the sample variation
  held fixed and perfectly isotropic, only the offset varying: 127.5, 127.4, 112.8, 25.7 at offsets
  0, 0.1, 1 and 10, where the centered form reads 127.5 throughout. **The bias is one-sided**: a
  shared component can make a healthy representation read as collapsed and can never do the reverse.

D-53(b)'s floor is applied to the uncentered form, so part of what it screens on is the latent's
offset rather than the number of directions in use. This sits beside F-15 (the floor is neither
necessary nor sufficient) and F-18 (one run cannot apply it) and replaces neither. **No floor moves
and no committed number moves**: `effective_rank` is untouched, `LATENT_FLOOR_KEYS` is unchanged, and
a test asserts both.

## 2. What this does to F-14, and which run would settle it

F-14 rests on two legs. The decoder leg — the same read-out scoring a median R² of 0.1807 on a real
embedding against 0.0118 on the predicted one, worse on the prediction in 46 of 49 runs — involves no
rank and is untouched by anything above. The rank leg compares two uncentered ranks, so a shared
component that differs between the rollout and the target would move it in either direction depending
on which side carries more, and nothing in §1 settles which.

**From the committed records, the question can be bounded but not answered.** Every one of the 79
GRN-500 `world_model` records carries the full per-dimension standard-deviation vector of the
rollout, and the spread of that vector constrains how concentrated the centered covariance can be: a
covariance of rank k with random directions gives a per-dimension max/min ratio of about 790 at k=1,
23.6 at k=2, 5.6 at k=5, 2.9 at k=12 and 1.5 at k=128, so a flat diagonal is evidence against a
genuinely low centered rank. Read that way, **23 of the 79 records have an implied centered rank at
least three times the rank they report**. Two limits on that estimate, both of which keep it from
being a finding: the ratio saturates above about k=12, so it can flag a disagreement and can never
confirm an agreement; and it assumes the covariance's directions are not aligned with the
coordinates. **And the target embedding's per-dimension spread is recorded nowhere**, so F-14's
paired comparison cannot be repaired from committed data at all.

**The run that settles it:** three runs at the stage-A control configuration on GRN-500 at data seed
100, with this change's instrumentation, which reports the centered rank of all three latents
(`centered_effective_rank`, `source_centered_effective_rank`, `target_centered_effective_rank`). At
the measured 975 s a run at 40,000 steps that is about **0.8 Mac-hours**, and it also restates F-14
for the arm that currently matters rather than for a vintage of records that no longer exists.
Nothing needs to be regenerated and no checkpoint is needed, because the checkpoints are gone and the
cache key carries the commit in any case.

## 3. PRE-REGISTERED, before the arm exists: does `info_lambda` remove the encoder's sample variation?

**The observation that prompts it.** Across both twenty-record tuning sweeps, the configuration
variable most strongly associated with a low share of energy in sample variation is `info_lambda`:
Spearman −0.83 on GRN-500 and −0.74 on PushT-2, where `vc_gamma`'s is 0.13 and −0.15. The six
GRN-500 records below f = 0.0016 are all at `info_lambda = 1.0`; the median f is 0.0009 at 1.0
against 0.149 at 0.001. **It is not a finding and must not be quoted as one**: those twenty records
differ in seed and in configuration at once, one seed per cell, which is the population F-18 forbids
reading a rank-derived ordering from. If it survives a controlled test it is a result about our own
objective rather than a borrowing from anyone's paper, which is why it is worth three runs.

**The design, amended once before the arm was built and the amendment recorded rather than made
silently.** `info_lambda` in {0.001, 0.01, 1.0}, nine runs, GRN-500 at data seed 100 (the sweep's own
data seed, and the only GRN-500 corpus on the machine). It first read *three model seeds at the
selected configuration*, which is the better design and **cannot run on that machine**:
`scripts/run.py:944` refuses a sampled configuration at any seed but `100 + index`, and outside the
tuning path `scripts/run.py:918` takes the data and graph seed from the run seed, so a final run there
can only be seed 100. What runs instead is three `info_lambda` values at each of the three tuned
configurations 7, 16 and 19, at seeds 107, 116 and 119 — **the pairing is within a configuration**,
with every other field held at that configuration's own value, and the three triples differing from
each other in `info_sigma`, `decoder_weight_eta` and `ema` as well as in seed. The pass rule below is
unchanged by this and is satisfiable as written, because it was already a within-seed paired rule.
A consequence worth stating where the arm is reported: stage A's three controls carry `info_lambda`
0.1, 0.01 and 0.1, so the quantity under test is *assigned by the seed* in that population and these
nine runs sit beside no existing record, **20,000 steps, which is the pre-registered budget
and is NOT the budget the hypothesis-generating records ran at**. Corrected here before anything was
built: the twenty `main1_tune` records carry `config.train.steps: 20000` and ran 10,000, which is
F-17 exactly — `extra.tune.wm_steps` reads 10000 and the last step in `wm_history_tail` is 9999 in
all twenty. The arm runs at the registered budget anyway rather than at the sweep's, because F-17 also
measured that a half-budget probe understates both rank and the rollout read-out, so a result there
could only ever say an arm does not clear a bar and never that a term does not work. **The cost of
that choice is stated rather than hidden: the test is not at the population's budget, so a
disagreement between the two can be the budget and not the term**, and that reading is available to
the result in advance. About 490 s a run at the measured GRN-500 rate, **≈1.2 Mac-hours**.

**`info_lambda = 0` is deliberately not in the ladder.** `WorldModel.loss` guards the term on
`!= 0.0`, so zero removes it from the graph entirely; a zero arm would answer "is the term present"
and the question here is "does more of it cost sample variation". Whether removing it altogether
helps is a separate arm with a separate rule.

**The pass rule, fixed now.** The primary quantity is `val_target_var_fraction`, the share of the
target embedding's energy carried by sample variation, which this change records. The hypothesis is
supported only if **at each of the three seeds, f at `info_lambda` = 1.0 is below f at 0.001**, and
the paired difference across the three seeds has a 95% bootstrap interval excluding zero. **A
difference, never a ratio** — f reaches 4e-5 in this corpus and a ratio against a denominator that
small is unbounded, which is the reason D-91 refused one for the rollout read-out.

**The second limb is arithmetic at n = 3 and is not a second instrument. Recorded here before the
arm runs, from VERIFY's review of instruction 110 and reproduced through the repository's own
function.** `iqm` trims `floor(3 × 0.25) = 0` values, so it is the plain mean, and
`stratified_bootstrap_ci`'s endpoints come out as exactly the smallest and the largest of the three
differences — checked at six effect sizes including `(0.2, 0.2, −0.0001)`, `(1e-5, 2e-5, 3e-5)` and
stage A's own `(0.064285, 0.174302, 0.116348)`, equal to min and max in 6 of 6. So all-positive
implies the interval excludes zero and one-negative implies it contains zero, with nothing in between
at any effect size. **The rule is unchanged and it is one condition, not two**: the interval must
never be written up as corroborating the per-seed result. This is report 143's finding reappearing in
a rule fixed after it, which is why it is written into the rule rather than left for the report.

**What a pass licenses, written before the result so it cannot grow afterwards:** *in our objective,
at matched seed and budget on GRN-500 at data seed 100, the intervention-information term removes
sample variation from the encoder's representation.* Nothing about the planner, nothing about
PushT-2, and nothing about whether removing the term helps.

**What it does not license.** `val_decoder_r2_rollout` and the rank columns are reported beside it
and are **not** the test. They are worth reporting because this arm is the first chance to ask within
one configuration what §5 of the audit asked across twenty: whether the quantity moves with the
planner's read-out at all, where the corpus-level correlation is −0.01.

**The failure reading, also fixed now.** If f does not fall at every seed, the corpus-level −0.83 is
a property of a sweep in which seed and configuration moved together, nothing in our objective is
indicted, and one candidate explanation for the rank column's seed instability is gone. That outcome
is worth the same 1.3 hours as the other one.

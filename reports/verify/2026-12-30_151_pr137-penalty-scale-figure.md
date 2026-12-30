# VERIFY report 151 — PR #137, the penalty-scale figure and F-25

**Verdict: PASS WITH NOTES.** The band is measured and reproduces to every printed digit, the
flatness claim is correctly narrowed, and the figure's own construction corrected the escalation it
was drawn to illustrate — which is the result here. One note: the collapsed point is **five records,
not one**, and that makes the finding stronger than the figure draws it.

Reviewed at `742ecaefb160d84fff3428c663528df4753e0c5a`. Four files, +413 lines, `6 passed`.

## 1. The band, re-derived here rather than confirmed

Over the records carrying `metrics.val_per_dim_std_median`, deduplicated by path, **182 non-smoke**
records, which is the stated population exactly:

| quantity | script's comment | measured here |
|---|---|---|
| n | 182 | **182** (236 including `_smoke/`) |
| min | 1.08e-6 | **1.08013e-06** |
| p25 | 0.120 | **0.1202** |
| median | 0.278 | **0.2777** |
| p75 | 0.290 | **0.2901** |
| max | 0.569 | **0.568484** |

So `OPERATING_BAND = (0.120, 0.290)` is the interquartile range of a measured population and not a
chosen interval. The withdrawn `(1e-2, 1e0)` was indeed wrong by four decades at the low end, and in
the direction that would have shaded the region the encoders do **not** occupy.

**Worth recording for the next count: the field occurs at two levels under two names.**
`metrics.val_per_dim_std_median` (236 records) and `extra.val_per_dim_std` (101, a per-dimension
list). A count over both without deduplicating by path gives 337 and a population that is partly
record-medians and partly list-medians. Reading one named field at one level is what makes 182
reproducible.

## 2. The collapsed point is five records, not one — required

The comment reads *"the 1.08e-6 is one fully collapsed PLDM tuning run
(`results/main3_tune/PushT-2/pldm/seed_105.json`)"*. **Five of that sweep's twenty records sit below
1e-5**, all the same arm:

| record | `val_per_dim_std_median` |
|---|---|
| `seed_105` | 1.08013e-06 |
| `seed_114` | 1.25665e-06 |
| `seed_100` | 1.26687e-06 |
| `seed_107` | 1.87276e-06 |
| `seed_103` | 1.94447e-06 |

So the collapsed regime is **a quarter of that sweep**, not an outlier, and the next value above them
is 0.0084 — a gap of nearly four decades, which is what makes "collapsed" a regime rather than a
tail. The figure marks one point and the sentence says one run.

**This moves the finding in our favour, which is why it matters.** F-25's claim is that the penalty is
most inert exactly where a collapse is; with one record that is an anecdote about a seed, and with
five at a four-decade remove from every other configuration it is a property of the regime. The
honest form is *five of the twenty PLDM tuning records, between 1.08e-6 and 1.94e-6*, with the
marker drawn as the group it is.

## 3. The reason F-25 replaces is the right one to replace

ESC-022 called the penalty a *data-independent constant below the bandwidth*. The figure shows the
value flat below ≈0.1 at **both** bandwidths — 0.00129 shipped and 52.3 repaired — and both minima at
unit scale, which is correct for a statistic measuring distance from `N(0, I)`. **A quantity that
behaves the same under the defect and under the repair discriminates nothing**, so the escalation's
stated instrument could not have supported its conclusion. The gradient does: 9.3e-6–2.9e-5 shipped
against 0.234–0.515 repaired across the operating band, and **9.3e-11 against 2.4e-6 at the collapsed
scale**, recomputed here from `figure.json`'s own stored values. Same family as PROTOCOL item 30 —
two readings agreeing is evidence only where the construction lets them differ — and this is the
first instance where **drawing** the figure is what exposed it.

## 4. The flatness test

The test asserts the flat region **ends before the band** rather than running through it, which is
the measured behaviour: `shipped_span_over_operating_band` is 0.862, so the shipped penalty varies by
14 % across the band and is not flat there. The earlier version claimed flatness through the band and
failed, correctly. A test that was rewritten because the data refused it is the one kind of test
whose passing means something.

## Addendum, reviewed at `139ef7d46656ccd3f92642a682f60c81d33feb4e` — and §2 of this report was wrong

**My own count was short and wrong in the direction that flattered my point.** §2 said five records and
*"the next value above them is 0.0084"*. Re-measured over the whole 182: **34 sit below 0.01**, in
three clusters, and 0.0084 is the next value **in `main3_tune/PushT-2/pldm/`** — the directory I had
been listing — not in the population I was describing. Twenty-eight records lie between.

| cluster | n | range | what it is |
|---|---|---|---|
| 1.08–1.94e-6 | 5 | `main3_tune` PLDM tuning | the group §2 named |
| 2.97–3.66e-5 | **10** | **every SIGReg-WM final** | the arm ESC-022 is about |
| 1.17–1.31e-4 | 18 | SIGReg-WM tuning | |

Then one PLDM run at 0.0084 and nothing until 0.0187. **So the four-decade gap I claimed is not
there**: above the PLDM cluster the next value is 2.97e-5, a factor of fifteen. The error is the one
this report spent §1 on — a population read off a directory listing and then stated of the whole —
committed in the paragraph correcting someone else's count of the same quantity, and it made my
"regime, not an outlier" read better than the data supports.

**The middle cluster is the finding and neither of us had it.** All ten SIGReg-WM **finals** sit at
3.3e-5, so the figure no longer says *where a penalty would be inert*; it says **where this arm
actually was**. At that scale the shipped penalty's gradient norm is **3.07e-9** against the repaired
**8.05e-5**, both now stored in `figure.json` rather than read off a curve. That is a far stronger
sentence than the one I was defending: the penalty built to prevent this collapse was, at the latent
scale its own finals reached, four orders of magnitude from doing anything.

**Verified on the new head:** 34 below 0.01 and all three clusters reproduce exactly here, each
cluster's scale is on the sampled grid so none is interpolated, `collapsed_clusters` records all
three with their gradients, and the tests pin the count, the ordering, that one cluster is the finals,
and the finals-scale gradient — **7 passed**. The `float()` on a `requires_grad` tensor is gone and the
run is warning-free.

## Second addendum, reviewed at `5cbcd00` — my sentence was wrong, and the control is cleaner than F-25 states

**The correction is right and my addendum's closing sentence was wrong twice**, as the row now says.
Verified here from the records: the ten SIGReg-WM finals carry `baseline.bandwidth: 1.0`,
`sigreg_weight: 0.1`, **effective rank 111.09 median (110.35–111.82) and target rank 94.79**, against
a 12.8 floor. They are not collapsed, and 3.07e-9 is the **shipped** bandwidth's gradient at a scale
reached by runs that never trained under it. I took a low scale for a collapse, which is the row's own
subject, one addendum after being corrected on the population of the same quantity.

**And the matched-scale control is stronger than the row claims, in a way that matters.** The row
contrasts bandwidth 0.1 with 0.3. Within the matched-scale group — every tuning record at
1.17–1.31e-4 — the three bandwidths read:

| bandwidth | n in the matched group | effective rank |
|---|---|---|
| 0.1 | 7 | **1.59, 1.61, 13.03, 17.14, 25.95, 89.94, 95.34** |
| 0.3 | 7 | 111.38–112.77, every seed |
| **1.0** | **4** | **111.79–112.54, every seed** |

The two bandwidth-1.0 records at rank 6.83 and 6.94 (seeds 114 and 118, both `sigreg_weight: 0.2`)
sit at scale **0.447 and 0.460** — four thousand times the matched group — so they are not in this
control at all. **So at fixed scale 0.1 is the only bad bandwidth, and 1.0 is on the good side with
0.3.** Citing 0.1 against 0.3 alone leaves the finals' own bandwidth out of the control that is meant
to explain them; including it closes the loop, because **the finals' rank of 111 is exactly what the
matched-scale sweep predicts for bandwidth 1.0.** That is the difference between a control that
supports the repair in general and one that accounts for the specific ten runs the paper will quote.

Also verified on this head: `7 passed`, the markers are labelled as populations with their ranks, the
test asserting `"collaps"` appears in no marker label does what it says (the string is absent from
every label in `figure.json`), and the finals' gradient is kept with the comment that the shipped
column is counterfactual for them.

## Third addendum, reviewed at `8ad5d9a` — F-27 holds, F-26 is stronger than its own caveat allows

**F-27's two mechanical claims reproduce here on my own sample** (`latentflow/eval/metrics.py:592`),
and the challenge they answer was wrong in both halves:

- **Scale invariance is exact**, not approximate: one sample at 1e-9, 1 and 1e9 returns
  **123.631192** at all three, identical to six decimal places across eighteen decades. The function
  normalises its singular values, so a shrunken latent cannot inflate it.
- **The missing centring biases rank DOWNWARD.** With a constant offset added to every row:
  uncentred **123.63 / 123.52 / 109.17 / 24.50** at offsets 0.0 / 0.1 / 1.0 / 10.0, against
  **123.63** centred throughout. So an uncentred rank is a floor on the centred one, never a ceiling,
  and the correction can only make the eligible set smaller.
- **F-26's noise ceiling reproduces exactly**: 123.6 at n = 512 and **127.5** at n = 4096.

## The per-arm inversion, re-measured, and the caveat is backwards

Every figure in the row reproduces over `results/main3*/PushT-2/`:

| arm | n | median rank | median `val_decoder_r2` |
|---|---|---|---|
| `world_model` | 20 | **10.35** | **0.96463** |
| `pldm` | 30 | 38.12 | 0.162101 |
| SIGReg-WM bw 1.0 | 16 | 111.23 | −5.34925e-05 |
| SIGReg-WM bw 0.3 | 7 | 112.12 | −0.000455993 |
| SIGReg-WM bw 0.1 | 7 | 17.14 | −0.000563152 |

**Required, and it matters because the caveat is what would stop this finding being used.** The row
says *"`world_model` trains with `decoder_weight_eta: 1.0`, SIGReg-WM does not, so R² is no neutral
referee."* Measured, that is the wrong way round: **`pldm` is 30/30 at 1.0 and SIGReg-WM is 30/30 at
1.0, while `world_model` is the mixed arm — 8 records at 0.1 and 12 at 1.0.** And on `world_model`'s
own records the coefficient barely moves the quantity: median R² **0.9630** at eta 0.1 against
**0.9646** at 1.0, a difference of 0.002 against the 0.96-versus-0.0000 the finding rests on. So the
named confound does not exist in this comparison; what is true is that `world_model`'s median pools
two settings of its own.

**And the inversion is sharper than the medians show.** Running `latent_floor_violations` over those
twenty records: **16 of 20 are ineligible**, median rank 7.77 — and their median decoder R² is
**0.9626**, against 0.9829 for the four eligible ones. One record sits at **effective rank 1.98 with
R² 0.9684**. So D-53(b) rejects latents from which the observation is almost perfectly linearly
recoverable, and it is not a boundary effect: the rejected population is as decodable as the accepted
one to within 0.02.

`better="none"` with no arrow is right, and `scripts/make_tables.py:490` carries the reason in the
code. The caption's noise ceiling should be the n = 4096 figure with its n beside it, since the
ceiling moves with the sample size — 123.6 at 512, 127.5 at 4096 — and a table whose rows have
different n would otherwise be read against one bar. Tests: 7 passed on this head.

## Fourth addendum, reviewed at `ac45385` — both merge orders clean, and what the inversion does not say

**The reconciliation works and the diagnosis of why the first attempt did not is right.** Re-simulated
as GitHub does it, squashing one branch onto main and merging the other: **137-then-138 clean,
138-then-137 clean**. Containment was indeed not the property — a squash resets the base to main, so
two branches appending to the same region conflict whichever contains which; identical blobs are what
settles it. The dangling citation (F-28 naming an instruction whose document arrives with the other
PR) is the right trade against a register conflict no merge can resolve correctly.

**The within-versus-between scope correction is right, and it is measurable.** Inside `world_model`
the two quantities move **together**: Spearman between effective rank and decoder R² over its twenty
records is **+0.66**, and the four records above the floor hold the four highest R² (0.9785, 0.9825,
0.9833, 0.9854). So rank is informative within the arm, and the sentence that survives is the narrow
one: **the floor rejects latents from which the observation is almost perfectly linearly recoverable,
while an arm clears it by being structureless.** My own population statement stands as measured —
median R² 0.9626 rejected against 0.9829 accepted — and must not be read as *rank is uninformative*.
The sharpest single record is the author's: **`seed_114`, effective rank 1.178 with R² 0.9648.**

**And a correction to an inference I was about to make, recorded because it is the project's own
fault shape.** Seeing `val_source_effective_rank` at 1.188 on that record, I read it as the
*observation's* rank and nearly concluded that the task's data is near one-dimensional, which would
have made the whole inversion a miscalibrated floor. **It is not a data quantity.**
`latentflow/models/train.py:197` and `:267` define it as `effective_rank(f(o_0))` — the **online
encoder's own output**, a trained thing, which is why it varies by arm: medians 3.34 (`pldm`), 5.47
and 85.63 and 85.71 (SIGReg-WM at bandwidths 0.1, 0.3, 1.0) and 7.09 (`world_model`). What it shows
is the F-14 story from the other side: each arm's latent rank at T tracks the rank its encoder built
at 0.

**So the question stays open and needs one measurement nothing in `results/` can answer: the
effective rank of the Push-T-2 observations themselves.** If the observation's variance is
concentrated in a couple of directions, a rank-1.2 latent decoding it at 0.96 is arithmetic rather
than a paradox, and D-53(b)'s `0.1·d` floor is asking the latent for more directions than the data
has. That is a claim about the floor, not about the arms, and it is ten lines on the validation split
with no training. It cannot be run here — `data/pusht2` is git-ignored and lives on the Mac — so it
belongs in the morning's queue rather than in a finding tonight.

## Fifth addendum — the per-arm medians in §2 are pooled, and two of the three are mine

Reviewed at `b13270e`. The defect is in the table rather than the prose, and **my own §2 quoted the
same pooled figures**, so this corrects this report as much as it confirms the row.

Measured per experiment root, median `val_effective_rank`:

| arm | finals (`main3`) | tuning sweep (`main3_tune`) | pooled, as §2 quoted it |
|---|---|---|---|
| `pldm` | **48.31** (n=10, 46.85–49.75) | **5.90** (n=20, 1.00–56.22) | **38.12** |
| `sigreg_wm` | 111.09 (n=10, 110.35–111.82) | 111.59 (n=20, 1.59–112.77) | 111.23 |
| `world_model` | **none** | 10.35 (n=20, 1.18–25.74) | 10.35 |

**38.12 is close to neither of the populations it averages.** The finals are ten seeds of one selected
configuration and are tight; the sweep ranges over the search space and is not an estimate of
anything. **Both roots train at 20,000 steps**, checked rather than assumed, so the eightfold gap is
configuration selection and not budget.

Three things follow, and the third is the one that reaches the paper.

**A tuning sweep's median is a median over the search space, not over the arm.** It is the central
value of the configurations someone chose to try, so it moves when the grid moves and says nothing
about how the method performs once selected. `sigreg_wm` pools harmlessly by luck — 111.09 against
111.59 — which is why the defect was invisible in two arms of three and why neither of us saw it in
the figure we each built on.

**My own quotation carried it.** §2 of this report printed `world_model` 10.35, `pldm` 38.12 and
SIGReg-WM 111.23 as per-arm values; two of the three are pooled and the third has no finals to pool
with. The population was in the record paths in front of me and I did not split it.

**And the headline comparison cannot be made at the finals level for our own arm yet.** `world_model`
has no finals at all, so "the arm with the lowest rank has by far the most informative latent" sets a
tuning median for us against finals medians for the baselines. The claim about the medians still
holds at the tuning level for all three — 10.35 against 5.90 and 111.59 — but it is not like for like
at the level a results table reports, and **supplying exactly those rows is what instruction 109
exists to do.**

One caveat on my own measurement, stated because it would otherwise look like evidence: the
configuration spread above was read from each record's `planner` block, which is **not** where these
arms' swept fields live, so that column distinguished nothing and is omitted here. The 20,000-step
equality is the check the conclusion rests on.

## Sixth addendum — correcting the previous one: splitting the median falsifies the headline

The fifth addendum ended by saying the row's headline comparison "still holds at the tuning level for
all three — 10.35 against 5.90 and 111.59". **That sentence is wrong, and it was wrong in the
direction of keeping a claim alive.** Measured at the tuning level:

| arm | median rank | median `val_decoder_r2` |
|---|---|---|
| `pldm` | **5.90** | **0.1293** |
| `world_model` | 10.35 | 0.9646 |
| SIGReg-WM | 111.59 | −0.0005 |

**The lowest-rank arm is `pldm`, and it decodes badly.** "The arm with the lowest rank has by far the
most informative latent" was true only of the pooled table it was written against, where `pldm` sat
at 38.1 and `world_model`'s 10.35 was the minimum. **Splitting the pooled median removed the figure
the sentence depended on, three clauses away from the number I was correcting.** I checked the
medians and not the ordering they supported.

What survives needs no ordering and is stronger: **the floor rejects the most informative arm (10.35,
R² 0.9646) and passes the emptiest (111.59, R² −0.0005), and sitting below it predicts nothing
either** — `pldm` is also below the floor and decodes at 0.1293. Across the three, **rank orders
none of it.**

**The lesson is about the repair, not the figure: fixing a pooled number can remove the support for a
different sentence in the same row.** A split is worth running even when the conclusion looks safe,
and the whole row gets re-read afterwards rather than the clause that was edited. My own suggestion —
keep the headline so the row does not read as withdrawn — would have preserved a false sentence for
the sake of appearing consistent, which is the worst reason to keep one.

## Seventh addendum — my "20,000 steps in both roots, checked" is false, and the field is wrong in both directions

Reviewed at `f9f8f82`. The fifth addendum said the two roots train at the same budget, called that
*"the check the conclusion rests on"*, and concluded that `pldm`'s eightfold gap is configuration
selection rather than budget. **The check was wrong, so the conclusion is unsupported: the two are
confounded and these records cannot separate them.**

Measured over the executed trace rather than the configuration:

| root | `config.train.steps` | `extra.tune.wm_steps` | last step in `wm_history_tail` |
|---|---|---|---|
| `main3_tune` (all three arms, 60 records) | 20000 | **10000** | **9999** |
| `main3` (both baselines, 20 records) | 20000 | 20000 | 19999 |

**And it is not only the tuning roots, which is worse than the rule as first stated.** Over every
non-smoke record carrying both fields: **97 tuning records run 10,000 against a configured 20,000**,
100 records run what they configure, and **12 run 40,000 against a configured 20,000** — the stage A
sweep. `config.train.steps` therefore disagrees with the executed budget in **109 of 209 records, in
both directions**, by a factor of a half and a factor of two. Any analysis keyed on that field
silently pools 10,000-, 20,000- and 40,000-step runs.

**A budget claim is read from the executed trace, never from the configuration** — `wm_history_tail`'s
last step, or `extra.tune.wm_steps`.

**The instructive part is how it survived: two sessions verified it independently and both read the
same configured field.** Two readings of one field are not two instruments, which is the agreement
rule this loop has spent the week citing — and it was missed here because reading a configuration
*feels* like reading ground truth, so the question of which level a value came from never got asked.
It is the same fault as a count whose population is the instrument's rather than the data's, in the
one place that looks least like a measurement.

What this does to the row: selection is still plausibly most of the gap — 1.00–56.22 against a finals
range of 46.85–49.75 is a spread no budget term explains — but F-17 measured rank moving from 2.03 to
14.54 across a floor limb on a single configuration, so the budget term is not negligible and the
split cannot be attributed. **The claim that survives is the one that needs no attribution: the floor
rejects the most informative arm, passes the emptiest, and being below it predicts nothing.**

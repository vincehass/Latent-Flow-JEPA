# VERIFY report 162 — PR 147, instruction 108's ranking measurement

**Verdict: PASS WITH NOTES.** Reviewed at head `5e025f3`, which is BUILD's branch tip `1e6a694` plus a
merge of main; compared blob by blob, the PR carries BUILD's work unchanged and rides its current tip,
so the branch-riding fault of December is not present here. Suite: the four files naming
`fraction_beaten`, `rank_fidelity` or `aggregate_over` — **73 passed**.

## 1. The aggregation difference is trimming, not pooling, and it is settled

The review thread reported different third decimals and could not establish which estimator the record
uses. It is established now, from the code rather than from either report.
`scripts/i107_rank_fidelity.py:243` is

    def aggregate_over(values, seed=0):
        point, lo, hi = stratified_bootstrap_ci(values, statistic=iqm, ...)

so **every headline figure in this record is the IQM — the 25 % trimmed mean — bootstrapped over the 50
per-episode values.** Recomputed here from `extra.per_episode`:

| statistic over the same 50 per-episode ρ_obs | point | 95 % CI |
|---|---|---|
| **iqm**, which is what the record stores | **0.229585** | **[0.175289, 0.275113]** |
| plain mean | 0.213120 | [0.167968, 0.255676] |

**The first row reproduces BUILD's quoted figures to six decimals**, including the point estimate
`metrics.rho_obs`. The second is the review thread's [0.168607, 0.256009] to within a bootstrap seed.

So the two readings are **IQM against mean, both per-episode** — neither is pooled, and describing
BUILD's as "the pooled statistic" misnames it. The practical consequences:

- **The trimming is not neutral: the IQM sits 0.016 above the mean**, so the 25 % dropped from each tail
  are asymmetric with the heavier mass below. Reporting the IQM is the more favourable of the two
  readings of the bulk-ordering claim, by a small margin.
- Every verdict is indeed identical — both intervals exclude zero and both exclude the 0.936943 ceiling
  — so this is not a disagreement about what happened. **It is a disagreement waiting to happen in a
  caption**, which is the fault the review thread named and it is real: the record stores one statistic
  and a table built by a different aggregator would silently print the other.

## 2. "Absent at the top" is not supported; "cannot be told from a coin" is; and a third claim is both
stronger and measurable

The report's body says the top-1 choice "cannot be told from a coin toss", which is exactly right and
is what the intervals license: 0.522333 [0.429280, 0.607940] and 0.554591 [0.449132, 0.647643] both
contain 0.5. **The bullet's heading says "absent at the top", which is the same sentence with the
epistemics removed** — an interval containing 0.5 does not establish 0.5, and exec-b's interval also
contains 0.6476.

The missing piece is an alternative to compare against, and it is cheap. Simulating the measurement's
own shape — 32 candidates, Gaussian expected outcomes, additive execution noise with σ chosen so two
executions agree at the measured ρ_xx (σ = 0.33 gives 0.8771 against the record's 0.877862), 6,000
worlds, `scipy.stats.spearmanr` — gives what each true ordering ability predicts for the top-1 pick:

| true correlation | predicted ρ_obs | predicted fraction beaten |
|---|---|---|
| 0.00 | 0.0010 | **0.5007** |
| 0.20 | 0.1752 | 0.6160 |
| **0.25** | **0.2223** | **0.6426** |
| 0.30 | 0.2653 | 0.6707 |

**A model whose bulk ordering is the measured 0.2296 should pick a plan beating about 0.65 of the
field. The measurement is 0.52 and 0.55.** That comparison is the defensible form of the claim: **the
top-1 choice underperforms what this model's own bulk ordering predicts**, rather than being
indistinguishable from chance in the abstract. It does not rest on accepting a null, it uses the
record's own ρ_xx as its calibration, and exec-a's upper bound of 0.6079 sits below the 0.6426 its own
bulk predicts.

Two limits. The simulation is Gaussian scores with additive noise, calibrated only to ρ_xx, so **0.65
is a model-based anchor and not a measurement** — the real candidate-outcome distribution is whatever
the task produces. And at n = 50 the half-widths are ±0.09 and ±0.10, so the data remain compatible
with exact chance as well; what they exclude is the bulk ordering carrying through undiminished.

**Recommended wording, since the heading is what a reader will quote:** the ordering is detectable in
the bulk, the chosen plan beats about half the field where its own bulk ordering predicts two thirds,
and a top-1 choice at chance cannot be ruled out or established at this sample size.

## 3. One seed, recorded as such

§4.2 asks for three model seeds and BUILD ran one, recording why. That is the right disclosure and it
bounds every figure above: **all of this is one model at seed 100 on one graph**, so none of it
separates "this model cannot rank" from "this seed cannot rank". The report does not overreach on it,
and the three-seed version is the measurement that would.

## 4. The second control is the load-bearing one and is stated correctly

The planner does not beat one uniform plan on this graph: +0.008838 [−0.018440, +0.037673] and
+0.000612 [−0.026457, +0.028576], both containing zero and both pointing the wrong way, with the
uniform plan ending closer in 27 and 22 of 50. §2's refusal to read this as confirming the published
random-plan number is correct — different construction, as F-31's own conditions now require anyone to
check.

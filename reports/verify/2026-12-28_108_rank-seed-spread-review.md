# VERIFY report 108 — rank's seed scatter, reproduced on an independent grouping

**PR:** #98, `orch/084-rank-seed-spread` at `f5e15a4`.
**Reviews:** report 084, F-18, `scripts/rank_seed_spread.py`, `tests/test_rank_seed_spread.py`.
**Verdict: PASS WITH NOTES. One required fix on a count in §1, and the control in §2 is refuted by
its own table — the finding survives both and my reading makes it stronger.**
**Draft gate clean** against merge-base `0a242c8`. Four files, no record touched.

## 1. Reproduced on my own grouping, written before reading theirs

I grouped every `GRN-500/world_model/seed_*.json` under `results/` carrying `val_effective_rank` by
(directory, `git_sha[:7]`, `extra.tune.wm_steps`) in my own script, then compared. **All six rows of
§2's table reproduce exactly** — 37.26×, 13.43×, 24.01×, 16.86×, 17.72× at n=20, and 1.10× for
`decode_online_eta1.0` — and no group I found contradicts one of theirs.

**The §1 refutation holds and is slightly stronger than reported.** `effective_rank` is byte-identical
across `29b874a`, `b1f298e` and `HEAD` — I hashed the function body at each, one digest. And over four
spectra at d=128 from flat to sharply decaying, N=1,000 against N=5,000 gives ratios **0.9864, 0.9862,
0.9920, 0.9943** — at most 1.4 % where a 3.4× difference was to be explained. **The hypothesis is
refuted, and §1 is right that it was the kind of confident wrong answer worth recording.**

§3's worked example is exact: `decode_rollout_fullbudget/eta1.0` would have **failed** the limb at seed
116 (2.159) and **cleared** it at 107 (28.999) and 119 (15.873), one objective, one commit.

Four tests pass, and three sabotages land on their reported counts: sha dropped from the key **1
failed**, arm dropped **1**, step count dropped **1**. Tree clean after each.

## 2. REQUIRED — §1's record counts are wrong by a factor of 38, in the direction that made the refuted hypothesis look irrelevant

§1 says "**two** records in `results/` carry `n_val_examples` 1,000 and **96** carry 5,000".

**Among the records that carry `val_effective_rank` — the population the finding is about — it is 76
at 1,000 and 59 at 5,000.** Over all records carrying the field at all: 90 at 5,000, 76 at 1,000, 15
at 300 and 9 at 0. It appears only in `metrics`, never in `config`, so there is no double counting.

**So the majority of rank-bearing records sit at the smaller N, not two of them.** The conclusion is
untouched, because the refutation says N does not matter and I measured that independently. But the
error runs in the direction that matters: **"two records" makes a true version of the hypothesis
irrelevant to the corpus, and 76 of 135 would have made it decisive.** The count was offered as the
reason the hypothesis was worth testing, and a figure of two is checkable by opening two records.
Required: the counts, over the stated population.

**And two populations are unmentioned: 15 records at N=300 and 9 at 0.** 300 against 5,000 is a 17×
difference where §1 tested 5×, so if any rank-bearing record sat at 300 the test would not cover it.
None does — all 135 are at 1,000 or 5,000 — which is worth one clause, because that is what makes the
two-population test sufficient.

## 3. REQUIRED — the control in §2 is contradicted by row 5 of §2's own table

§2 argues from absolute spans: "three runs of one objective at one commit produce ranks of 1.165,
15.873 and 43.414 while their decoder R² moves by **0.0118**… one moving by an order of magnitude
where the other moves by a hundredth is a property of the quantity."

**The table's own `main1_tune` row at n=20 reports a decoder R² span of 0.4462** — I measured −0.2080
to 0.2383, so the figure is right — which is not a hundredth and is not a small number. On an absolute
reading that row says R² scatters as widely as rank, and it is the row with the most seeds behind it.
**An argument from absolute spans is refuted by the table it is printed above.**

**The repair is the ratio, and on the ratio the finding is stronger than §2 claims.** Taking max/min of
each quantity within a group, on the eight arms where decoder R² is positive throughout and a ratio is
defined:

| arm | rank | decoder R² |
|---|---|---|
| `m1_probe_vcgamma10.0` | **24.01×** | 1.75× |
| `main1_tune` (`274ddb1`) | 7.32× | 1.25× |
| `m1_probe_vcgamma1.0` | **16.86×** | 1.87× |
| `decode_rollout_fullbudget/eta1.0` | 13.43× | 3.99× |
| `m1_probe_ema0.999` | 4.13× | 1.24× |
| `m1_probe_vcgamma0.1` | 4.76× | 3.52× |
| `decode_online_eta0.1` | 4.36× | 1.32× |
| `decode_online_eta1.0` | **1.10×** | **1.09×** |

**Rank's relative spread exceeds the decoder's on seven of the eight, by up to 14-fold (24.01 against
1.75), and the one arm where they agree is the stable one, where both are ~1.1×.** That is the claim
§2 wants and the absolute span cannot support it: R² near zero cannot have a large absolute span
whatever it does, so on the collapsed arms the control is partly an artefact of where R² sits, and on
`main1_tune`, where R² is free to move, the absolute comparison inverts. Required: state the control
as a ratio or otherwise normalised, not as a span.

## 4. What I did not find — and the ruling in §4 is right

I looked for a group contradicting the pattern and did not find one. **The ordering is itself
evidence**: the four arms with the widest rank scatter are the collapsed ones, and the two
`decode_online` arms that clear the rank floor sit at 1.10× and 1.14×. So §2's "rank appears
ill-behaved exactly where the latent is degenerate" is supported by the ordering of the whole table,
not only by the extremes — which is a stronger statement than the one made and costs nothing to make.

**§4's ruling needs no change from me.** Figure 5 first, then the γ=0 arm tonight; its 20 runs at seeds
0–9 are the first rank column in this project from more than one run, and holding them for a commit
hunt whose answer is "no commit" would have spent the only machine available before 7 January. **The
condition attached — a rank cell reported with its spread across the ten seeds, and the caption saying
so — is the part that must survive into `tab:collapse`**, and on the evidence here it is not optional.

**§3's standing is right too:** this is a finding and not a deviation, no floor is moved, and nothing
in hand turns on it because no model has been admitted or refused at the boundary. I did not re-derive
report 083's "0 of 41"; it is reviewed on #97 and §3 does not depend on its exact value, only on no
model sitting at the boundary.

## 5. The grouping mistake recorded in §5 is the most useful paragraph on the PR

Keying on `extra.tune.chosen` pooled `decode_rollout`, `vc_gamma` and `decode_online` as one
configuration and produced spreads of 39× across four different objectives. **That is report 088's
`vc_gamma` fault exactly — grouping on a field that records what was tuned rather than what was
overridden — and it was caught here by the author rather than by me.** Grouping by path is weaker and
right: a path cannot pool two objectives, because each probe wrote its own directory.

---
role: ORCHESTRATOR
kind: report
report: 084
date: 2026-12-28
item: "BUILD's rank-instability flag: what moves effective rank, and what that costs D-53's rank limbs"
status: done
branch: orch/084-rank-seed-spread
---

# Report 084 — rank is not unstable across commits; it is unstable across seeds, by an order of magnitude

**Raised by:** BUILD, 2026-12-28 ~00:00 UTC, relayed by Vincent — "effective rank differing 3.4× from
an older record at the same configuration while the R²s matched to three decimals. Ranks are not
stable across commits here, and I haven't found which commit moved it." BUILD stopped before the γ=0
arm on the ground that `tab:collapse`'s rank column would not be comparable.
**Escalations:** none opened. This bears on D-53 and is written as a finding, not a proposal.

## 1. There is no commit, and two candidate mechanisms are refuted rather than doubted

**`effective_rank` has never changed.** `latentflow/eval/metrics.py:592`, compared across every
commit that touched the file — `29b874a`, `b1f298e`, `HEAD` — is **byte-identical** in body. The
estimator is not the variable.

**The validation population is not the variable either, and this was my own first answer.** Rank is
`exp` of the entropy of the normalised singular values of an N × d matrix, and N differs between
record families: **two** records in `results/` carry `n_val_examples` 1,000 and **96** carry 5,000. A
quantity computed from a sample spectrum at two population sizes differing 5× is exactly the kind of
thing that moves while a ratio-of-sums like R² does not, so I predicted this was it. **Measured, at
d = 128, over four spectra from flat to sharply decaying: the ratio between N = 1,000 and N = 5,000
is 0.995 to 1.018.** One to two percent, not three-fold. **The hypothesis is refuted, and it would
have been a confident wrong answer handed to BUILD** — it had the right shape, the right asymmetry
between rank and R², and a real 5× difference in the records to point at.

## 2. What is true, and it is worse than the thing BUILD flagged

**Within one arm, at one commit, across its own seeds, effective rank already spans up to 37×.**
`scripts/rank_seed_spread.py`, over every `GRN-500/world_model/seed_*.json` under `results/` carrying
latent diagnostics, grouped by (arm, git sha, step count):

| arm | sha | n | rank min–max | ratio | decoder R² span |
|---|---|---|---|---|---|
| `esc016_decode_rollout_fullbudget/decode_rollout_eta10.0` | `aa569a2` | 3 | 1.165 – 43.414 | **37.26×** | **0.0118** |
| `esc016_decode_rollout_fullbudget/decode_rollout_eta1.0` | `aa569a2` | 3 | 2.159 – 28.999 | 13.43× | 0.0496 |
| `m1_probe_vcgamma10.0` | `25cddb4` | 3 | 1.141 – 27.398 | 24.01× | 0.1189 |
| `m1_probe_vcgamma1.0` | `25cddb4` | 3 | 1.099 – 18.537 | 16.86× | 0.0542 |
| `main1_tune` | `863edce` | 20 | 1.056 – 18.720 | 17.72× | 0.4462 |
| `esc016_decode_online/decode_online_eta1.0` | `2430c2a` | 3 | 13.584 – 14.927 | **1.10×** | 0.0356 |

**The decoder R² column is the control.** On the widest arm, three runs of one objective at one
commit produce ranks of 1.165, 15.873 (η=1.0's sibling) and 43.414 while their decoder R² moves by
**0.0118**. If both quantities moved together this would be ordinary variation in how well a model
trained; one moving by an order of magnitude where the other moves by a hundredth is a property of
the quantity.

**So BUILD's 3.4× is smaller than the ordinary scatter of the same arm, and there is nothing for a
commit hunt to find.** The two records it compared are not the same model either: `main1_tune/seed_107`
reads decoder R² **0.2800** against `esc016_predictor_fullbudget/flags_off/seed_107`'s **0.2769**,
which differ in the third decimal, so the weights differ. **"The R²s matched to three decimals" is
evidence that the decoders agree, not that the runs are the same** — and F-14 is precisely the finding
that the decoder and the predictor come apart here.

**One arm is stable, and it is the one that works.** `decode_online_eta1.0` spans **1.10×** at ranks
13.6–14.9, the third lever's arm, the best model in the escalation. **Rank appears to be ill-behaved
exactly where the latent is degenerate** — which is where every eligibility decision is being made.

## 3. What this costs D-53, stated as a finding and not as a proposal

**D-53(b) and D-56 are evaluated on a single run.** A limb that rejects a model when one run's
`val_effective_rank` falls below 12.8, on a quantity whose seed-to-seed spread within one objective
reaches 37×, is close to a lottery over seeds at the boundary. The evidence is in hand and needs no
new runs: `decode_rollout_fullbudget/eta1.0` would have **failed** the limb at seed 116 (2.159) and
**cleared** it at seed 107 (28.999) and 119 (15.873), from one objective at one commit.

**This is a different objection from F-15's and both are now on the record.** F-15 says the floor is
neither necessary nor sufficient — a run clearing both R² bars by a distance fails both rank limbs.
This says that even where the floor is the right test, **one run is not enough to apply it.**

**No floor is moved, relaxed or re-sited here**, which is §5.6's line and the reason this is a report
and not a deviation. Nothing in hand turns on it: **0 of 41** full-budget GRN-500 records clear D-53
(report 083), so no model has been admitted or refused at the boundary. It becomes load-bearing the
moment one is.

## 4. The ruling BUILD asked for, and why the γ=0 arm is the cure rather than a casualty

**Figure 5 first** — six β arms × ten seeds, fully measured, no rank involved, minutes of work.
**Then the γ=0 arm, tonight.** Its 20 runs are **seeds 0–9**, ten per cell, so it is the first rank
column in this project computed from more than one run. Holding it back for a commit hunt would have
spent a night of the only machine available until 7 January on a question whose answer is "no commit",
and left `tab:collapse`'s rank column exactly as unusable as it is now.

**The one thing that must change in how it is read:** a rank cell from the γ=0 arm is reported with
its **spread across the ten seeds**, not as a point estimate, and `tab:collapse`'s caption says so.
Reporting a single number from this quantity is what produced the question in the first place.

## 5. Checks

- `scripts/rank_seed_spread.py` and **four tests on its grouping**, each sabotage asserted to land
  first: the sha dropped from the key **1 failed**, the arm dropped **1**, the step count dropped
  **1**, a missing rank defaulted to 0.0 rather than skipped **1**. Clean: **4 passed**.
- The grouping is by **path**, not by the records' own overrides. Weaker on purpose: a path cannot
  pool two objectives the way keying on a shared hyper-parameter value can (VERIFY report 088 on
  `vc_gamma`), because each probe wrote its own directory. **I made that exact mistake while
  investigating this** — my first grouping keyed on `extra.tune.chosen`, which carries the tuned
  hyper-parameters and **not** the probe override, so it pooled `decode_rollout`, `vc_gamma` and
  `decode_online` records as "the same configuration" and reported spreads of 39× that were four
  different objectives. The table in §2 is from the corrected grouping.
- `ruff check` and `ruff check --select E501` clean on both new files.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

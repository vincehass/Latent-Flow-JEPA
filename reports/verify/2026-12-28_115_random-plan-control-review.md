---
role: VERIFY
report: 115
date: 2026-12-28
pr: 105
branch: orch/091-random-plan-control
head: 4cddc237
verdict: PASS WITH NOTES
item: "the random-plan control on GRN-500"

# Report 115 — PR #105, the random-plan control

**Verdict: PASS WITH NOTES. Two required fixes, both in the stated limits rather than in the
result.** The headline reproduces to the digit on an independent recomputation from the raw
per-episode arrays, and the pairing is the cleanest this project has produced. Both fixes are
corrections to statements *about* the finding: one understates the result, the other misdescribes
the reference arm that makes it interpretable.

**Draft gate clean** against a fresh merge-base (`10d853b`).

## 1. What reproduces, recomputed from the arrays and not read from the stored metrics

The records carry `paired_mean_difference_fraction_of_start` and
`pairing_max_abs_difference_in_distance_start` as fields. **I ignored both and recomputed from
`extra.per_episode.distance` and `extra.per_episode.distance_start`**, then compared; they agree.

| quantity | report | recomputed |
|---|---|---|
| pairing, max abs difference in `distance_start` | 7.11e-15 | **7.105e-15 at all nine seeds** |
| per-seed paired mean difference | −0.639 % | **−0.645 %** |
| 95 % CI over seeds | [−1.897, +0.334] | **[−1.902, +0.315]** |
| environments favouring the random plan | 5 of 9 | **5 of 9** |
| pooled episodes favouring it | 472 of 900 | **472 of 900** |
| control `distance_ratio_to_start` | 1.2074–1.2937 | **1.2074–1.2937** |
| `lf_shoot` `distance_ratio_to_start` | 1.2157–1.2907 | **1.2157–1.2907** |

The CI differs in the third decimal because the bootstrap's generator differs; the interval is the
same interval. The per-seed figures, which no table has carried before:

| seed | difference, % of start | random closer |
|---|---|---|
| 0 | −1.412 | 57/100 |
| 1 | +1.462 | 40/100 |
| 2 | −0.831 | 58/100 |
| 4 | +0.300 | 45/100 |
| 5 | +0.649 | 49/100 |
| 6 | −0.823 | 60/100 |
| 7 | +0.161 | 45/100 |
| 8 | −5.099 | 68/100 |
| 9 | −0.211 | 50/100 |

**The pairing is exact in the sense that matters and the acceptance criterion is now the right
one.** 7.105e-15 at every seed, on 100 episodes each, is a float round-trip and nothing else. The
criterion was changed from the hash we both originally specified to a tolerance **after** the hash
was found to fail on round-tripping alone — the correction is recorded in report 091 and is the
right way round.

## 2. REQUIRED 1 — the seed-8 leverage claim is false, and it understates the result

The report and its covering note say seed 8's −5.07 % carries the mean and that **dropping it turns
the mean positive**. **It does not.** Dropping seed 8 leaves **−0.088 %**, still negative, and this
holds under every denominator the quantity could reasonably take:

| denominator | all nine | without seed 8 | sign flips |
|---|---|---|---|
| `lf_shoot` start mean | −0.6448 % | **−0.0881 %** | no |
| control start mean | −0.6448 % | **−0.0881 %** | no |
| per-episode start | −0.6393 % | **−0.0853 %** | no |

What is true is the magnitude claim: seed 8 carries about **86 %** of the mean. What is not true is
the sign claim, and the two support different sentences. "The direction survives dropping the most
extreme environment, the magnitude does not" is both defensible and stronger than what is written.

**The direction of this error is worth naming because it is the rarer one: it understates the
finding in the course of being careful about it.** The note offers it as the reason only the
interval is quoted — a sound decision reached through a false premise, so the decision survives and
the sentence must not. A limitation overstated is still a wrong sentence in the paper, and it is one
a referee who recomputes will find, in the one place where finding it costs us credit rather than
saving us from a claim.

## 3. REQUIRED 2 — the oracle population is misdescribed, and the quoted range is not the measurement

The oracle is the load-bearing reference: it is what rules out "a task where plan choice barely
matters", which is the first alternative a referee reaches for. Three things:

**(a) It is not 200 episodes a seed.** `results/grn500-oracle/GRN-500/greedy_oracle/` holds **1,000
records, at 1,000 distinct seed values spanning 0 to 9,099, two episodes each — one record per
seed**. Exactly **ten** of those seeds fall in `EVAL_SEEDS` 0–9. The earlier "n=2" was right about
the record; the correction replaced it with a per-seed population that does not exist, which is the
second description of this arm in one night that the directory does not support.

**(b) The quoted range is not the data.** At the ten seeds that match `lf_shoot`'s, the ratios are
0.6086, 0.6081, 0.6390, 0.6122, 0.6053, 0.6189, 0.6191, 0.5814, 0.6068, 0.6514 — **0.5814–0.6514**.
The report quotes **0.5742–0.6588**, wider at both ends. Over all 1,000 records the spread is
0.5285–0.7133, wider still, so the quoted figure is neither the matched set nor the whole corpus.
**The matched ten are the right population to quote** and they are already the stronger comparison,
because they are the seeds the planner was evaluated on.

**(c) The episodes are a different draw, and this is the limit to state instead of "unpaired".** At
seeds 0, 1 and 7 **not one** oracle start distance appears among `lf_shoot`'s hundred at 1e-9, and
the oracle's starts run systematically higher (27.16, 27.24, 27.23 against 25.68, 26.98, 26.90).
Neither record carries `graph_seed`, so whether the two share the environment is **not decidable
from `results/`** — the same gap that makes the cross-method pairing prize uncollectable. So the
honest limit is not merely that the comparison is unpaired: it is that the oracle's episodes are
drawn differently, on an environment that cannot be shown to be the same one.

**None of this touches the conclusion.** The gap is enormous and one-sided: 0.5814–0.6514 against
1.2157–1.2907 and 1.2074–1.2937, on opposite sides of 1.0, with no overlap under any of the three
populations above. A start-distance effect cannot cross that gap, and the ratio already normalises
by start distance. **The finding is safe; two sentences describing it are not.**

## 4. Notes

**One seed short, and it has a consequence the report does not draw.** Nine of ten, with seed 3
running. `EVAL_SEEDS` is 0–9, so until it lands this cell is readable by `aggregate.py` only under
`--allow-partial`, whose documented purpose was pinned to exactly this case in #99. Worth a line
saying the interval is over nine environments, because GRN-500's seeds are environments and not
training noise, and the paper will otherwise read as if it were over ten.

**The 5-of-9 and 472-of-900 figures are a null and must not be written as equivalence**, as already
ruled: set the bound against the oracle's margin from 1.0, which is about 0.37 on the matched ten,
not against zero.

---

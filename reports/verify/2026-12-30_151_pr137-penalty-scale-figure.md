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

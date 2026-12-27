# Report 081 — the fourth lever misses, read from the twelve records

**Item:** D-71's rollout-decoder probe, report 065 §7 and report 079 §3, on
`build/065-decode-rollout-probe`.
**Reports it answers:** BUILD's report 080 (the runs), VERIFY's reading relayed 18:16 UTC.
**Escalations:** ESC-016, still open.

## 1. The verdict, read through the five limbs rather than through either report

Twelve records, six at half budget and six at the full budget BUILD re-ran under report 079 §3. Read
with `esc016_probe_violations` on this branch **after merging main**, so that the budget limb exists:

| record | steps | decoder R² | rollout R² | rank(`z_T`) | rank(target) | limbs violated |
|---|---|---|---|---|---|---|
| `eta1.0/seed_107` | 10,000 | 0.0477 | 0.0124 | 2.766 | 13.320 | 4 |
| `eta1.0/seed_116` | 10,000 | −0.0423 | 0.0242 | 2.461 | 12.662 | 5 |
| `eta1.0/seed_119` | 10,000 | 0.0404 | 0.0180 | 1.925 | 5.769 | 5 |
| `eta10.0/seed_107` | 10,000 | −0.2247 | 0.0397 | 11.889 | 13.410 | 4 |
| `eta10.0/seed_116` | 10,000 | −0.0603 | 0.0023 | 1.420 | 2.218 | 5 |
| `eta10.0/seed_119` | 10,000 | −0.0053 | 0.0021 | 1.155 | 1.418 | 5 |
| `fullbudget/eta1.0/seed_107` | 20,000 | 0.0494 | 0.1270 | 28.999 | 30.678 | **2** |
| `fullbudget/eta1.0/seed_116` | 20,000 | 0.0662 | 0.0464 | 2.159 | 6.682 | 4 |
| `fullbudget/eta1.0/seed_119` | 20,000 | 0.0166 | 0.0855 | 15.873 | 9.261 | 3 |
| `fullbudget/eta10.0/seed_107` | 20,000 | −0.0138 | **0.1453** | 43.414 | 6.605 | 3 |
| `fullbudget/eta10.0/seed_116` | 20,000 | −0.0105 | 0.0153 | 1.505 | 1.189 | 4 |
| `fullbudget/eta10.0/seed_119` | 20,000 | −0.0020 | 0.0103 | 1.165 | 1.233 | 4 |

**Nothing passes. The fewest limbs any record violates is two.** `full_budget_violations` is clean on
all six full-budget records and fires on all six half-budget ones, which is the fifth limb doing what
F-17 added it for.

**D-71 is the fourth lever to miss**, and the ruling pre-committed in report 079 §6 therefore binds:
the residual/normalised predictor probe runs **before** Vincent is asked to choose between a caveated
model and the null. That is already the standing paste line, so nothing new is owed to BUILD.

## 2. The three readings worth more than the verdict, two of them VERIFY's

**(a) The decoder is not below the limb, it is at zero.** Best `val_decoder_r2` in the twelve is
**0.0662**, and **seven of twelve are negative** — a decoder that does worse than predicting the
training mean. "Below 0.5" describes a model that explains some variance; **none of these explains
any.** (VERIFY's figure for the negatives was five; it is seven, counted over all twelve.)

**(b) The fourth lever did not improve on the third.** The best rollout read-out anywhere in the
twelve is **0.1453**. D-65's `decode_online` η grid already reached **0.1456**. Four levers into
ESC-016, the best rollout decodability measured in the whole escalation has not moved off ≈0.145
against a bar of **0.3** — and that is the number the paper's defence of the floor has to carry.

**(c) Full budget buys rank at some seeds and not others — which is weaker than "buys rank", and the
pairs are what say so.** Same seed, same η, half against full: 2.766 → 28.999, 2.461 → **2.159**,
1.925 → 15.873, 11.889 → 43.414, 1.420 → **1.505**, 1.155 → **1.165**. **Rank moves materially in
three of six pairs and is flat in three**, and the three that move are the three that cross the 12.8
floor (0 of 6 at half budget, 3 of 6 at full). Decoder R² stays ≈0 in **all twelve** either way. So
the separation to state is not that budget restores rank but that **rank is budget-sensitive and
seed-unstable while decodability is neither** — they are not one failure, which sharpens report 075's
reason for `source_effective_rank`.

## 3. My own field-name fault, caught by a crash rather than by reading

My first pass read `val_rollout_decoder_r2` and `target_effective_rank`. **Neither is a field**: the
record carries `val_decoder_r2_rollout` and `val_target_effective_rank`. It crashed on a `None`
format only because the figures were printed with a width; **a `.get` with a default would have
printed zeros and I would have read six collapsed records as twelve.** This is the same fault I
charged VERIFY with ninety minutes earlier on `sr_2_pushers`, in the opposite direction — **having
just written the rule down is no protection at all** — and the only thing that caught it was
formatting the number rather than defaulting it.

## 4. What is not claimed

These are **three tuning seeds at two η values on GRN-500 alone**. They refute the lever at this
budget on this task; they are not a statement about D-71's term in general, and `tab:collapse` reads
none of them (report 088 §2.1's three gates stand).

🤖 Generated with [Claude Code](https://claude.com/claude-code)

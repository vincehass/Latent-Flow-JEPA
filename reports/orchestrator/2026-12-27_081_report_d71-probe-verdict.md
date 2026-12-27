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

## 2. The three readings worth more than the verdict, two of them VERIFY's and both of mine
corrected by it

**(a) The decoder is not below the limb, it is at zero.** Best `val_decoder_r2` in the twelve is
**0.0662**, and **seven of twelve are negative** — a decoder that does worse than predicting the
training mean. "Below 0.5" describes a model that explains some variance; **none of these explains
any.** (VERIFY's figure for the negatives was five; it is seven, counted over all twelve.)

**(b) The fourth lever lost to the third at two of three seeds — and my first statement of this was
a maximum against a maximum, which VERIFY paired.** Both arms ran **the same three configurations at
the same full budget** (20,000 steps, `budget_fraction` 1.0 in each of the twelve and each of the
nine), so the comparison is paired and there is no reason to take maxima:

| seed | third lever (`decode_online`, η=1.0) | fourth lever (`decode_rollout`, best η) | ratio |
|---|---|---|---|
| 107 | 0.1429 | **0.1453** | 1.02 to the fourth |
| 116 | **0.1406** | 0.0464 | **3.03 to the third** |
| 119 | **0.1456** | 0.0855 | **1.70 to the third** |

**The third wins two of three, by 3.0× and 1.7×; the fourth's apparent parity rests on seed 107
alone.** A maximum against a maximum reports the best each arm ever did, which is a comparison of
best cases and not of arms — **and both maxima came out of my own table, with the seeds beside them.**
The budget-matching is worth stating rather than assuming, since F-17 exists because exactly that
assumption was wrong this morning.

So the honest form of the four-levers sentence is stronger than the one I wrote: the best rollout
read-out measured in the escalation is still **0.1456**, it belongs to the **third** lever, and
against a bar of **0.3** the fourth did not take it.

**(c) Full budget buys rank at some seeds and not others — which is weaker than "buys rank", and the
pairs are what say so.** Same seed, same η, half against full: 2.766 → 28.999, 2.461 → **2.159**,
1.925 → 15.873, 11.889 → 43.414, 1.420 → **1.505**, 1.155 → **1.165**. **Rank moves materially in
three of six pairs and is flat in three**, and the three that move are the three that cross the 12.8
floor (0 of 6 at half budget, 3 of 6 at full). `val_decoder_r2` stays ≈0 in **all twelve** either way.
So the separation is not that budget restores rank but that **rank is budget-sensitive and
seed-unstable where `val_decoder_r2` is neither** — they are not one failure, which sharpens report
075's reason for `source_effective_rank`.

**Narrowed to `val_decoder_r2` on VERIFY's required fix, because the limb the bar is actually on
behaves the other way.** `val_decoder_r2_rollout` — the quantity **D-64's 0.3 rules** — **rises in six
of six pairs** for a doubled budget: ×10.2, ×1.9, ×4.8, ×3.7, ×6.6, ×4.9, **median ≈4.8, with no sign
of saturation.** So these twelve **cannot separate "D-71's term fails" from "20,000 steps is not
enough for any arm on this task"**, and my §4 already said so while §2(c) as first written denied it.
**§4 is the one that is right.**
- **What survives the confound, stated exactly:** the budget is **pre-registered** (D-55, DEV-021),
  so what these records establish is that **the term does not clear the bar at the registered
  budget** — which is the only question the escalation asks. What they do **not** establish is that
  the term does not work, and no sentence of the paper may say the second.

## 3. My own field-name fault, caught by a crash rather than by reading

My first pass read `val_rollout_decoder_r2` and `target_effective_rank`. **Neither is a field**: the
record carries `val_decoder_r2_rollout` and `val_target_effective_rank`. It crashed on a `None`
format only because the figures were printed with a width; **a `.get` with a default would have
printed zeros and I would have read six collapsed records as twelve.** This is the same fault I
charged VERIFY with ninety minutes earlier on `sr_2_pushers`, in the opposite direction — **having
just written the rule down is no protection at all** — and the only thing that caught it was
formatting the number rather than defaulting it.

## 4. VERIFY's addition, which changes what Vincent is told if the fifth lever also misses

**A limb count says how many bars an arm is under. It never says how far.** My "the fewest limbs any
record violates is two" is matched at every seed by the **third** lever's η=1.0 arm at full budget —
and matched from a different place:

| | rank(`z_T`) | rank(target) | `val_decoder_r2` | `val_decoder_r2_rollout` | limbs |
|---|---|---|---|---|---|
| third lever, η=1.0, seeds 107/116/119 | 14.680 / 13.584 / 14.927 | 35.67 / 32.15 / 38.94 | 0.4189 / 0.4018 / 0.4374 | 0.1429 / 0.1406 / 0.1456 | **2 at every seed** |
| fourth lever, best record | 28.999 | 30.678 | 0.0494 | 0.1270 | 2 at one seed |

**The third lever clears both rank floors at all three seeds and carries 8.5× the fourth's decoder R²
at the shared seed** (0.4189 against 0.0494, seed 107, η=1.0 against η=1.0). **ESC-016's best model is
still `decode_online`**, and nothing here displaces it.

This is not against D-65. Its **"it clears neither"** was about the two **R²** bars, which remains
true — 0.4374 is under 0.5 and 0.1456 is under 0.3. **That the same arm clears both RANK limbs was
never stated**, and report 099's reading of the rank floors is what makes it worth stating now.

## 5. What is not claimed

These are **three tuning seeds at two η values on GRN-500 alone**. They refute the lever at this
budget on this task; they are not a statement about D-71's term in general, and `tab:collapse` reads
none of them (report 088 §2.1's three gates stand).

🤖 Generated with [Claude Code](https://claude.com/claude-code)

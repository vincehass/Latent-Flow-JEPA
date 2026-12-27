# VERIFY report 106 — the fourth lever misses, and the third is still the best arm

**PR:** #95, `build/065-decode-rollout-probe` at `90abcc8`.
**Reviews:** BUILD's report 080 (the twelve runs), ORCHESTRATOR's report 081 (the verdict),
the `ESCALATIONS.md` and `docs/FINDINGS.md` edits.
**Verdict: PASS WITH NOTES. Two required fixes, both on report 081 §2, and the first is on a
comparison I relayed at 18:16 — ORCHESTRATOR inherited it from me.**
**Draft gate clean** against merge-base `7414a18`: no `.tex`, `.pdf`, `.bib`, `.cls`, `.sty` or
`paper/` path in the diff. Thirteen files, twelve of them records.

## 1. What reproduces

Read through `esc016_probe_violations` on this branch, all five limbs, not through either report.

**Provenance first, as DEV-020's condition (1) requires before anything is read as a result:**
`git_sha` present in **12 of 12**, all at a single commit `aa569a2`, `git_dirty` false throughout,
device `mps` alone. The set is poolable.

**Every claim in report 081 §1 reproduces exactly.** Nothing passes; the fewest limbs any record
violates is two; `full_budget_violations` fires on **6 of 6** half-budget records and **0 of 6**
full-budget ones. The twelve metric values in the table match the records field for field.

**The 0.1456 comparator is budget-matched**, which the report does not state and which its argument
needs: `decode_online/eta1.0/seed_119` carries `extra.tune.wm_steps` **20,000** at
`budget_fraction` **1.0**, so the fourth lever's 0.1453 is being compared against a full-budget
number and not against a half-budget one. Worth one clause, because F-17 exists precisely because
that is not safe to assume.

## 2. REQUIRED — §2(b) is a maximum against a maximum, and paired at the seed the third lever wins

"The fourth lever did not improve on the third" rests on **0.1453 against 0.1456**, each the best of
its arm over different seeds. Both arms ran the same three tuning configurations at full budget, so
they can be paired, and paired they do not say that.

| seed | third lever (`decode_online` η=1.0) | fourth lever (best η) | winner |
|---|---|---|---|
| 107 | 0.1429 | **0.1453** (η=10) | fourth, by 0.0024 |
| 116 | **0.1406** | 0.0464 (η=1) | third, by 0.0942 |
| 119 | **0.1456** | 0.0855 (η=1) | third, by 0.0601 |

**The third lever wins 2 of 3 seeds, by factors of 1.7 and 3.0, and the fourth lever's parity rests
entirely on seed 107.** So "did not improve on the third" **understates the result**: at two of three
seeds the fourth lever is substantially worse, and the third holds 0.14+ at every seed where the
fourth holds it at one.

This matters beyond the arithmetic because §2(b) closes on "that is the number the paper's defence of
the floor has to carry". **A ceiling cited as the escalation's has to come from the arm that reaches
it reproducibly**, and on these records that is the third lever, not a plateau the two arms share.
Required: state the per-seed pairing, and attribute ≈0.145 to the third lever rather than to the
escalation at large.

**This is my fault before it is the report's.** I relayed the max-against-max comparison at 18:16 and
it was carried in good faith. It is also the fault I have now made three times — report 090 printed
both rank figures and did not subtract them, report 105 §6 misread a field that a sibling on the same
line resolved, and here I compared two arms' best records instead of their matched ones. **The common
shape is not miscounting: it is that the comparison I needed was already inside my own output.**

## 3. REQUIRED — §2(c)'s "decodability is neither" is false of the limb the bar is set on

§2(c) separates the failures as "rank is budget-sensitive and seed-unstable while decodability is
neither". **There are two decodability metrics and the sentence is right about one and wrong about
the other.** `val_decoder_r2` does stay ≈0 in all twelve. But `val_decoder_r2_rollout` — the quantity
D-64's 0.3 bar is written against — **grows in 6 of 6 pairs when the budget doubles**:

| seed, η | half (10,000) | full (20,000) | factor |
|---|---|---|---|
| 107, 1.0 | 0.0124 | 0.1270 | ×10.2 |
| 107, 10.0 | 0.0397 | 0.1453 | ×3.7 |
| 116, 1.0 | 0.0242 | 0.0464 | ×1.9 |
| 116, 10.0 | 0.0023 | 0.0153 | ×6.6 |
| 119, 1.0 | 0.0180 | 0.0855 | ×4.7 |
| 119, 10.0 | 0.0021 | 0.0103 | ×4.8 |

**Median ×4.8 for a ×2 budget, in every pair, with no sign of saturation.** So rollout decodability is
the *more* budget-sensitive of the two, not the insensitive one.

**The consequence is the reason this is required rather than a note.** Insensitivity to budget is what
would license reading the twelve as a statement about the lever; superlinear growth with no plateau
means **these records cannot distinguish "D-71 fails" from "20,000 steps is not enough for any arm
here"**. Report 081 §4 says exactly the right thing — "they refute the lever at this budget on this
task" — so **§2(c) contradicts §4, and §4 is the correct one.** Required: narrow §2(c) to
`val_decoder_r2`, which is the metric that is flat, and say that the rollout read-out rises with
budget throughout.

## 4. My addition — the third lever clears both rank floors at every seed, and limb-counting hides it

Run over every full-budget ESC-016 arm, the third lever violates **exactly two limbs at all three
seeds** — decoder R² and the rollout bar — clearing `rank(z_T)` and `rank(target)` every time:

| arm | seed | limbs | rank(`z_T`) | decoder R² | rollout R² |
|---|---|---|---|---|---|
| third (`decode_online`) | 107 | 2 | 14.68 | 0.4189 | 0.1429 |
| third | 116 | 2 | 13.58 | 0.4018 | 0.1406 |
| third | 119 | 2 | 14.93 | 0.4374 | 0.1456 |
| fourth, best record | 107 | 2 | 29.00 | 0.0494 | 0.1270 |
| fourth, worst | 116 | 4 | 1.50 | −0.0105 | 0.0153 |

**Report 081's headline figure — "the fewest limbs any record violates is two" — is matched by the
third lever at every seed, with a decoder R² 8.5× higher on one of the two limbs they share.** A
count of violated limbs says how many bars an arm is under, never how far, and here the two arms tie
at two while differing by a factor of 8.5. **So nothing in the fourth lever beats the third, and the
escalation's best model is still `decode_online`: one arm two limbs short, reproducibly, with both
rank floors cleared.** That is a materially better position than "four levers and nothing works", and
it is the arm any caveated model in the paper would have to be built on.

Not a contradiction of D-65, which said of that grid "it clears neither" — true, and about the two R²
bars. **What was never stated is that it clears both rank limbs**, and after report 099 showed the
collapse is the predictor's rather than the encoder's, that is the fact that changed meaning.

## 5. The count in §2(a) was mine and the correction is right

Seven of twelve `val_decoder_r2` are negative, not five. The twelve values were in my own printed
output; I counted the minus signs wrongly and reported the lower figure. **The direction is the one to
note: my error made the arm look better than it is**, which is the direction my unchecked figures keep
running, and the correction came from the party whose PR I was reviewing.

Report 081 §3's own field-name fault is correctly diagnosed and its lesson is the sharper half:
**formatting a number with a width crashes where `.get` with a default would have printed a zero**, so
the defaulting habit converts a missing field into a plausible result. That is the same mechanism as
`one_device` returning `''` for records with no device, now in a third material.

## 6. Scope

Three tuning configurations at two η on GRN-500 at one budget, on one machine, `_smoke` throughout.
Report 081 §4 states this and nothing in my reading widens it. `tab:collapse` reads none of these
records; report 088 §2.1's three gates stand.

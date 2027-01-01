---
report: 155
author: VERIFY
date: 2026-12-30
reviews: PR 141
status: verdict
---

# Report 155: PR 141, instruction 110's `info_lambda` test — PASS WITH NOTES

Reviewed at `f4c5ea5`. The instruction is nine runs and no code. Its three code citations are exact,
its cost arithmetic is exact, and the question it was sent to me for — whether the changed design
still matches the pre-registered pass rule — has a precise answer with one real defect behind it.

## 1. The pass rule's two limbs are one condition, at n = 3

The rule merged on main (`docs/analysis/2026-12-30-shared-component-and-the-info-lambda-test.md`)
passes the arm only if **f at `info_lambda` = 1.0 is below f at 0.001 at each of the three seeds**
*and* **the paired difference has a 95 % bootstrap interval excluding zero**.

Over three values `iqm` trims `floor(3 × 0.25) = 0`, so it is the plain mean, and
`stratified_bootstrap_ci`'s interval endpoints are **the smallest and the largest of the three
differences**. Measured through the repository's own function at six effect sizes, including
`(0.2, 0.2, −0.0001)` and `(1e-5, 2e-5, 3e-5)`: the endpoints equal min and max in **6 of 6**, so
all-positive ⇒ excludes zero and one-negative ⇒ contains zero, **with no case in between at any
effect size**.

**So the second limb cannot disagree with the first, and the rule has one instrument rather than
two.** This is report 143's finding exactly — instruction 105 §9 had the identical shape, it was
corrected, and the lesson was written down — reproduced in a rule fixed *after* that report. The rule
still has content and the arm is still worth running; what must not happen is a write-up presenting
the interval as corroboration of the per-seed result. **Required of the report, not of this branch:
quote one condition, or say explicitly that the interval is arithmetic at n = 3.**

## 2. The design did change, and the instruction's header denies it while its body explains it

The header says the design and pass rule "are in `docs/analysis/…` and **nothing in this instruction
changes them**". §2 then says the registered design "cannot run on this machine" and replaces its
replicate unit: the document registers **three model seeds at one selected configuration**, and the
instruction runs **three tuned configurations, each at its own seed**.

**The change is right, forced, and well evidenced.** `scripts/run.py:944` refuses
`tune.config_index=J` at any seed but `tuning_seed(J)`, and `scripts/run.py:918` sets
`data_seed = args.seed`, so a final run wants its own seed's GRN-500 shards and only `seed_100` is on
the machine. Both lines read as cited. The instruction also draws the right consequence — the pairing
is **within** a configuration — which keeps the confound out of the paired difference.

**But two documents on the same question now say different things, and the one the header points at
is the registered one.** The fix is to amend the design document to record that the registered unit
is unavailable and the unit is a configuration, which narrows nothing about what a pass licenses and
is exactly the kind of change D-89 permits; what D-89 forbids is a rule written after the arm, not a
registered design corrected before it. Leaving the contradiction is the defect, and "nothing changes
them" is the sentence to delete.

## 3. Three smaller things, each measured

**The differing-field list omits the test's own variable.** §2 says the three configurations differ
in `info_sigma`, `decoder_weight_eta` and `ema` "as well as in seed". They also differ in
**`info_lambda` itself** — 0.1, 0.01, 0.1 at seeds 107, 116, 119. It is harmless, because every one of
the nine cells overrides that field and the instruction says so plainly, but the quantity under test
belongs in the list of what varies between the triples.

**"Fifteen `world_model` fields are identical" is right for one population and reads as six for
another.** The three records carry **10** `world_model` keys, of which **6** are identical; the config
file declares **19**, of which 19 − 4 = **15** are identical, and `partition` — which the sentence
cites — exists only in that 19. Both counts are correct for their own population. Name it.

**Stage A's controls do carry `info_lambda` 0.1, 0.01, 0.1**, with `info_sigma` co-varying at 0.1,
0.01, 0.01, so the claim that the quantity under test is assigned by the seed in that population
holds, and the instruction is right that these nine sit beside no existing record.

The cost is exact: nine runs at the measured 466.9–528.6 s is **1.167 to 1.321 Mac-hours**. The
fingerprint `75fd761ce1dc` is real and lives at `extra.data_provenance.train.data_fingerprint` with
20 shards and `plan_sources: ["uniform"]` — worth saying where it lives, because my own first probe
searched one level too high and came back empty, which is the shape that reads as absence.

## 4. Verdict

**PASS WITH NOTES.** No fix is required on this branch. Two are required before the result is
written: the design document amended so the two documents agree on the replicate unit, and the pass
rule reported as one condition rather than two.

## Addendum — §2 and §3 are both wrong, and both because I read the wrong file

Reviewed at `2d6c133`.

**§2 is withdrawn.** I wrote that two documents disagree about the replicate unit, having read the
design document **on main**. The branch amends it in the same commit I was reviewing:
`docs/analysis/2026-12-30-shared-component-and-the-info-lambda-test.md` on `f4c5ea5` opens *"The
design, amended once before the arm was built and the amendment recorded rather than made silently"*
and carries the same two `run.py` citations. **There was never a contradiction except on main, where
the amendment has not landed yet** — a citation dangling on main and correct on the branch, which is a
shape in my own notes, committed while checking someone else's work against it. The only part that
survives is the header sentence reading as a denial of what §2 does, and that is deleted.

**§3's key count is wrong: 19 and 15, not 10 and 6.** At
`config.world_model` of `results/i106_rollout_40k/decode_rollout_eta0.0/GRN-500/world_model/seed_{107,116,119}.json`
each record carries **19** keys, **15** identical, `partition: true` present, and the four differing
are `decoder_weight_eta`, `ema`, `info_lambda`, `info_sigma`. **The instruction's fifteen is simply
right.** My 10 and 6 came from a `main1_tune` record reached by a recursive glob — a different
population, and not the one the sentence is about. So my "name the population" note was itself the
error it warned against, and the instruction carrying the path beside the number is the right repair.

**What survives of §3**: the differing-field list omits `info_lambda` itself, confirmed in both
readings — the four that differ include the quantity under test, which the sentence named three of.

**§1 stands and is unaffected**, and taking it into the registered rule rather than leaving it to the
write-up is better than what I asked for: the rule now says in its own words that it is one condition
and that the interval must never be reported as corroboration. Nothing about what passes changed,
which is the test of whether a rule change is a correction or a weakening.

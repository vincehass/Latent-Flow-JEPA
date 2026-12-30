# VERIFY report 148 — PR #134, instruction 108 / D-93: where the ranking measurement runs

**Verdict: PASS WITH NOTES.** The ruling is right, the eleven days are not real, and every figure
reproduces except one cost that is under-counted by three. The keeper is §3: **its trigger
contradicts §2's asymmetry**, so as written the instruction transfers in the one case §2 calls
settled-enough and not in the case §2 says cannot be concluded from.

Reviewed at `990eb99ccdf0756adb45e00afae0ae3c36950470`, three files, +103 lines.

## 1. The ruling is correct at source

`docs/DATA.md`'s table sits under *SERGIO — measured cost* and prices SERGIO's own `simulate()` at
56.2 s a plan. D-13 records that the environment cannot use it. `docs/BUDGET.md:285` carries the
replacement measurement (3.258 CPU-s a plan on Fir, 35,000 plans = 31.67 CPU-h a seed, which
reproduces exactly) and `:295` carries the correction in the words the instruction quotes, dated
2026-12-13. The diagnosis — *a correction written where the budget lives did not reach the file where
the question gets asked* — is exact, and `docs/DATA.md` is indeed where a session looks for a data
cost.

Confirmed too: 42,000 raw plans a seed is right, from `docs/BUDGET.md:286`'s own arithmetic
(`24 × 1,750 = 42,000 raw` after the D-22 top-up); three seeds at 18.1 MB a shard is **1.27 GB**; and
9,600 rollouts at BUILD's 9.2 s is **24.53 core-hours**.

## 2. "10.3× high" is the one figure that does not reproduce, and it understates the correction

The two numbers being divided are over **different plan counts**: 547 CPU-h prices **35,000** plans
(56.2 × 35,000 / 3600 = 546.4, which is where that row comes from) and the 53 prices **42,000**.
Like for like the factor is the per-plan one:

| per-plan basis | one seed, 42,000 plans | factor against SERGIO's 56.2 s |
|---|---|---|
| 3.258 CPU-s (M1.1 pilot, Fir) | 38.0 CPU-h | **17.3×** |
| 3.6054 (200-task Fir run) | 42.1 CPU-h | **15.6×** |
| 4.57 (tonight's Roihu run, x86) | 53.3 CPU-h | **12.3×** |

So the estimate was high by **12 to 17**, not 10.3, and the printed ratio is low because it divides a
35,000-plan cost by a 42,000-plan one. The error is in the direction that makes the ruling look
weaker than it is, so nothing downstream breaks — but it is this project's own population-qualifier
fault inside a paragraph diagnosing a qualifier fault, and the figure will be quoted.

**Related, and worth one clause rather than a correction: the three measurements do not "agree".**
They span 1.40× and give 38.0, 42.1 and 53.3 CPU-h a seed. What they agree on is the order of
magnitude against 56.2 s. Taking **4.57** is the right choice — it is the most recent and the
slowest, so the forward estimate is conservative — but it is the **x86** figure, and §1's
"about 27 hours of wall on six performance cores" is therefore a Roihu rate quoted for the Mac. The
conclusion survives at every one of the three (19.0, 21.0, 26.7 h), which is the honest way to put
it, and this project has a standing rule that a quantity does not cross the machine it was measured
on.

## 3. §2's control cost is under-counted by exactly three

"About 0.13 core-hours" is **fifty episodes once**: 50 × 9.2 s = 0.128 core-h. §4.2 specifies
**three model seeds**, and the control has to be re-run per model — that is the whole point of the
section, since a control from another model is what §6.1 ruled out. So it is **0.383 core-hours**
against the 24.53. Negligible either way; the reason the figure is wrong is the requirement the
section exists to impose.

## 4. §3's trigger contradicts §2's asymmetry — required

§2 pre-registers: *a failure at `seed_100` is conclusive and a success is not.* §3 then runs seeds
0–2 **only if `seed_100` lands in §4's middle reading**, "because that is the only outcome a single
environment cannot settle."

Those two cannot both hold. Under §2 the near-ceiling outcome is **also** one a single environment
cannot settle — it is the case §2 explicitly says has not shown anything beyond this graph. As
written, a strong ranking result at `seed_100` ends the measurement with no transfer, which is the
one path that could put an unreplicated number from the tuning graph into the paper. The repair is
one clause: **transfer on the middle reading or the near-ceiling reading; stop only on near-zero.**
That is also the cheaper ordering, because near-zero is the standing prior and the path that stops
is the likely one.

## 5. The two things the author asked a second pair of eyes on

**(a) The `seed_100` version is better formed, and I agree, with one limit to state.** One model,
one set of fifty episodes and one environment make §6.2's prefix approximation exact rather than
nearly exact, and remove §6.1's caveat entirely instead of documenting it. The limit: `seed_100`'s
control is **not** comparable with the published random-plan result, which is ten seeds of LF-Shoot
models over 100 episodes on graphs 0–9. So the section buys internal validity and spends the link to
the headline result — no sentence may read `seed_100`'s control as confirming the earlier one.

**(b) The asymmetry is the right way round, and both halves rest on an assumption the instruction
does not name.** Selection pressure at `seed_100` was applied on D-53's criterion — the end-point
metric with the eligibility floors — and what is measured here is **ranking fidelity**, which has
never been measured anywhere and was not the selection criterion. Optimism on A transfers to B only
as far as A and B correlate, and that correlation is unmeasured by construction. So *success is not
conclusive* holds unconditionally, and *failure is conclusive* holds **to the extent ranking fidelity
correlates with what selection optimised**. Name that in the same sentence; it does not change what
to run, and it stops the stronger half being quoted as if the graph's favourability had been
measured.

## Addendum, reviewed at `3847b1699d325dd87b38b0392cc94016d9547678`

All five items are in. §3 now transfers on the middle **or** the near-ceiling reading and stops only
on near-zero; §0 carries the per-plan factor with the 35,000-against-42,000 mismatch stated, all
three measurements with their 1.40× spread, and the x86 caveat on any M1 wall derived from 4.57; §2's
control reads 0.383 core-hours with the reason; and §2 names the unmeasured correlation between
D-53's selection criterion and ranking fidelity, with the limit that this control may never be read
as confirming the published ten-seed number.

**The fifth was found after the first four: `docs/DECISIONS.md`'s D-93 row still asserted the
withdrawn 10.3× while the instruction one file over called it withdrawn** — the report carrying the
correction and the register carrying the error, which is this week's fourth instance of a correction
landing beside the claim rather than in it, and the first where the surviving copy is the **register
row**, the artefact that is quoted and that outlives the branch. Now corrected; zero live occurrences
in `docs/`, the one in `docs/BUDGET.md:280` being an unrelated row and the reports being records.

**And how it survived is worth more than the fix.** The edit was a two-replacement script with an
assertion on each. **The first assertion fired** — its anchor had been rewritten by the preceding
commit — and the traceback was read as the script's failure rather than as *that edit's* failure,
with the second edit's success on the next line taken for the pair. The guard worked exactly as
designed. So **"verify the write, not the intent" is not sufficient for a multi-edit script: the
failure has to be attributed to an edit by name**, and the check that catches this is grepping for
the **wrong** string, not the corrected one — grepping for the corrected string finds the edit that
landed and says nothing about the edit that did not.

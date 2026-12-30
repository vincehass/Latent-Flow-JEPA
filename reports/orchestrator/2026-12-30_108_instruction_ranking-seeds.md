# Instruction 108 — ESC-023 ruled: where the ranking measurement runs

_Requested by **the requester** · ORCHESTRATOR, 2026-12-30_

Rules ESC-023, raised by BUILD before spending any compute, and amends instruction 107 §3. Nothing
here changes §4's three readings, which were fixed before the instrument existed and stay fixed.

## 0. The eleven days are not real, and the number that produced them prices a simulator we cannot use

BUILD priced regenerating one GRN-500 seed at **547 CPU-h** from `docs/DATA.md:67`, making three
seeds about eleven days on this machine. That row is correct about what it measures and is the wrong
basis for this question. Its section is headed *SERGIO — measured cost*, and it prices SERGIO's own
`simulate()`, which advances one gene at a time in Python. **D-13 records that the environment cannot
use `simulate()` at all** — it samples a stationary distribution and cannot express an intervention
followed by 1,000 micro-steps — so `scripts/gen_grn_data.py` imports `integrate` and `rollout_plan`
from `latentflow.envs.grn` and calls SERGIO once per graph, to build and calibrate it, which is the
33 seconds BUILD measured and correctly set aside.

The real per-plan cost has now been measured three times, on three machines, and the three agree:
**3.258 CPU-s** (the M1.1 pilot on Fir), **3.6054** (the 200-task Fir generation), **4.57** (tonight's
240-task Roihu run, x86). At 42,000 plans a seed that is **≈ 53 CPU-h a seed**, and the Roihu job
spent **≈ 533 CPU-h for all ten** — which is the arithmetic the coordinator did and it holds.

So the estimate was **10.3× high**, and in the direction that stops work rather than the direction
that burns an allocation. Two things follow, and the second is the one worth keeping.

`docs/BUDGET.md:295` has carried this exact correction since 2026-12-13, in the words *"The B0.3
number was not wrong about SERGIO; it was the wrong basis for the budget"*. `docs/DATA.md` kept the
superseded figure, under a heading naming SERGIO, with no pointer — and **`DATA.md` is the file a
session reaches for when it wants a data cost.** A correction written in the file where the budget
lives did not reach the file where the question gets asked. This is the week's own family one file
apart: **a correction that lands beside the claim rather than in it.** A pointer now sits under that
table and names this instance.

## 1. Nothing is regenerated on the Mac

Even at the true 53 CPU-h a seed, three seeds is about 27 hours of wall on six performance cores, on
the one machine that also has to run stage B, this measurement, and every figure between now and the
freeze. And the three seeds **already exist**: tonight's Roihu corpus is `seed_0` through `seed_9`,
24 shards each at about 18.1 MB, so three seeds is about 1.3 GB that has already been paid for.

A rebuild is also not free of consequence even when it is free of cost. VERIFY's ruling on the
nine-field identity gate stands: it licenses *the same environment* and says nothing about byte
identity, so a rebuild on the Mac would be a **fourth** corpus of these seeds, and no sentence could
pair its records with the published ones as the same bytes.

## 2. The measurement runs at `seed_100` first, with its own control

`seed_100` is on the Mac, needs no transfer and no human, and the version that runs there is
**better formed than the one instruction 107 §3 describes**, for a reason the amendment itself
supplies. §6.1 established that the model must be retrained and is therefore not the model that
produced the random-plan control, so no sentence may attribute the ranking number to that run. At
`seed_100` that caveat disappears: **run the random-plan control here too**, which costs about
0.13 core-hours against the 24.5 the rollouts cost anyway, and the control, the ranking and the
ceiling then share one model, one set of fifty episodes and one environment. The thing §6.2 went to
some trouble to approximate — the control measured on the same episodes — becomes exact.

What it gives up is breadth, and that must be stated wherever the number appears: this is **one
environment**, and the three seeds of §3 become three *model* seeds on one graph rather than three
environments. Each GRN-500 seed is its own environment, which the project has recorded since cycle
46, so three model seeds do not substitute for three graphs. The bootstrap stays over episodes.

**The asymmetry, pre-registered here before the run: `seed_100` is the graph every configuration was
tuned on (D-37), so a failure there is conclusive and a success there is not.** A configuration
selected on this graph has had whatever selection pressure exists applied in its favour here, so a
model that still cannot order plans at `seed_100` could not order them anywhere, while a model that
can has not yet shown it can elsewhere. The project's standing prior is failure, which is exactly
why this is the cheap test to run first and exactly why a good number here may not be reported as the
result.

## 3. Seeds 0–2 are a transfer, and they are conditional

Run them only if `seed_100` lands in §4's **middle** reading — the one where neither the near-zero nor
the near-ceiling interval is excluded — because that is the only outcome a single environment cannot
settle. If it does, three seeds come off Roihu as one archive rather than 72 files, and nothing is
rebuilt. The steps for that are in the thread, not here, because they need the requester's hands and
his time is not the repository's to spend.

## 4. What BUILD does next

1. Finish stage B and report it. Nothing in this instruction touches a tracked file on that machine
   before those runs end.
2. Run instruction 107's instrument at `seed_100`, three model seeds, fifty episodes, 32 candidates,
   two execution passes, **plus the random-plan control on the same fifty episodes and the same
   model**.
3. Report the ranking figure, the ceiling, ρ_xx, the pass count, both walls separately, and the
   control, with the one-environment limit and the tuning-graph asymmetry in the same paragraph as
   the headline number rather than in a limitations section.
4. The 9.2 s per true rollout and the 24.5 core-hours are BUILD's measurement and they correct §3's
   "small"; record them in `docs/BUDGET.md` with the walls, since §3's estimate is now known to have
   been low by more than an order of magnitude and nobody greps an instruction for a cost.

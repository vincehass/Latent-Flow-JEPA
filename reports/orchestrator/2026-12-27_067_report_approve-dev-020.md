---
kind: report
number: 067
date: 2026-12-27
agent: orchestrator
item: "DEV-020 approved — E9 may be read into a table and into P7"
branch: orch/071-approve-dev-020
---

## 0. Why this lands after reports 068-070, and keeps the number 067

Written for PR #80 on `orch/067-approve-dev-020`. Auto mode denied the commit that would have
completed it, twice, with the reason "Deception or Mistreatment of Humans" and no explanation
available; the denial was not routed around. Vincent was asked and chose **"Drop it, fold into a
later PR"** (decision card, 2026-12-27 13:50 UTC), so #80 was closed and the work was preserved
outside the repository. It comes back now, on `orch/071-approve-dev-020`, because **BUILD reports E9
about two hours from landing and is holding its records unread until this is answered** — which is
the case I said would not be left to wait for a convenient carrier.

**The number stays 067** under `PROTOCOL.md` §5.18's clause on renumbering: 067 has been cited in
#80's body, in its closure comment and in the preserved README, and a renumber makes real addresses
point at the wrong things. So the series reads 063-070, then 067, and that gap is the record of what
happened rather than an error in it. The branch is renamed because branch names are not cited.

## 1. Why

BUILD raised it and was right to. Instruction 063 §3 orders E9's runs but **approving DEV-020 is a
separate act**, and under `prompts/BUILD.md` rule 6 the records may be produced and may not be read
into a table or a verdict until ORCHESTRATOR or Vincent approves. BUILD stopped rather than run
against a pending entry, which is the behaviour the rule exists to produce.

It is mine rather than Vincent's: instruction 021 §6's delegation excludes lowering a floor or
dropping a pre-registered element, and a change of machine does neither.

## 2. The reason, which is narrower than the one the entry already gave

DEV-020 argued its own case as "no arm, seed count, population, execution mode or decision rule
changes". True, and not sufficient — VERIFY report 072 established that an **absolute floor is immune
to selection and not to measurement**, with `val_effective_rank` moving 14.54 → 10.17 across the ≥ 13
limb between the MI250X and the M1. If E9 had a floor, that finding would reach it.

**It has none, and the structural reason is that P7 is paired.**
`p7_cem_mean_vs_best_elite` takes best-elite **minus** mean over the **same seeds**
(`predictions.py:182`, through `_paired`), both arms produced by the same process on the same
machine, and the verdict is `lo > 0.0` — a **sign on a difference**, not a threshold on a level. A
machine's effect on absolute success rate cancels within each pair.

So report 072's finding stands, still binds on D-53's limbs, and does not bind here. The line worth
keeping: **a level measured on a new machine is exposed; a paired difference measured entirely on one
machine is not.** That distinction, not the absence of procedural change, is what makes this
approvable and the decoder floor not.

## 3. Conditions, which are part of the approval

1. **These 70 runs are one set.** No cluster re-run of E9 may be pooled with them — `mps` has no
   deterministic `embedding_dense_backward_mps`, so a later run differs in low-order digits. A
   cluster E9 is a separate measurement, reported as such.
2. The hardware is stated in the paper wherever the other experiments' is.
3. Three facts about the **cost** figure the entry quotes, written into the entry so E9's report
   carries them rather than a reviewer finding them: **2.08 wall-hours is a weighted mix, not a
   per-run rate** (ten `cem_mean_pop512` runs carry 77 %, so 2.08 ÷ 70 = 106.97 s is a mean over
   unlike arms); its inputs have **mixed provenance** (26.65 s and 573.42 s from `m1_cost_e9`,
   655.03 s from the full PushT-2 sweep); and the 655.03 s record is **`git_dirty: true`** — #65's
   forced-dirty record, which exists only because `run.py` had never been able to write a PushT-2
   record, so it falls under this entry rather than being a second problem.

## 4. Checks

Register only; no source file is touched and no test reads `docs/DEVIATIONS.md`. `grep` for
`Approved by: **pending**` in the file returns **0** — this was the last one.

Verified rather than recalled: `p7_cem_mean_vs_best_elite`'s argument order and its `_paired` call at
`predictions.py:182-193`, and that `RULES["P7"]` maps to E9, so the prediction this approval unblocks
is the one I checked.

## 5. Escalations

None.

## 6. Re-verified on this branch, not carried from the first attempt

Everything below was re-run at `origin/main` + this patch rather than quoted from the night the work
was written, because a figure quoted from a prior run is a figure nobody measured here.

| check | result |
|---|---|
| `tests/test_one_device.py` | **6 passed** |
| with `tests/test_prediction_verdicts.py` | **25 passed** |
| `grep -c 'Approved by: \*\*pending\*\*' docs/DEVIATIONS.md` | **0** — DEV-020 was the last one |
| `ruff check` and `--select E501` | clean |
| draft gate | clean |

**Sabotages, and one of them corrected a number I was about to repeat.** My first pass aimed the
empty-set sabotage at `if not devices:` and the file reads `if not records:` — it reported **6
passed**, i.e. no failure, which would have been a sabotage that sabotaged nothing. Re-aimed:

| | result |
|---|---|
| the device-count guard removed | **4 failed** |
| the empty-set check removed (`if not records:`) | 1 failed |
| a missing `device` key defaulted to `"mps"` | 1 failed |
| the threshold loosened to `len(devices) > 2` | 4 failed |

The near-miss is worth the line it costs: **a sabotage aimed at a line the file does not contain
passes, and reads exactly like a guard that is well defended.** That is `PROTOCOL.md` §5.15 and the
cycle's positive-control note arriving together — the instrument has to be shown failing before its
silence means anything, and "I edited the guard" is not evidence the edit landed on the guard.

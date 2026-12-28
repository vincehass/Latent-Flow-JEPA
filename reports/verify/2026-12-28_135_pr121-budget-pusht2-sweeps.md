# VERIFY report 135 — PR #121, the BUDGET row for instruction 089's three PushT-2 sweeps

- Branch `orch/107-budget-pusht2-sweeps`, reviewed at `7506d85`. One file, 27 added lines, no code.
- Verdict: **PASS WITH NOTES.** One required fix, in a sentence rather than a figure.

## 1. The figures

**The table is exact.** Counted over `results/` at `git_sha` `4bdc7f4` on PushT-2: **20 `world_model`,
20 `pldm`, 8 `sigreg_wm` = 48**, which is the table's three rows and its total. The hours
(1.323 / 1.525 / 1.167) and the provenance clause (`4bdc7f4`, `git_dirty=false`, `data/pusht2` and
never `data/pusht2_k192`) match ESC-021's carried table and BUILD's report 090.

**The ±0.001 note is right and is stated the right way round.** 1.323 + 1.525 + 1.167 = **4.015**
against the **4.014** recorded at run time, neither to be corrected to the other.

**The row's own reason for existing is the strongest line in it** — those figures lived only in report
090 and a closed escalation, and nobody looking for what an experiment cost greps `ESCALATIONS.md`.

## 2. REQUIRED — "identically 0.0 at all 48 configurations" is wrong for 20 of the 48

Measured, field by field, over the same 48 records:

| sweep | `n` | `success_rate` | `val_episode_success_rate` | `mean_log_reward` |
|---|---|---|---|---|
| `world_model` | 20 | **absent, 0 of 20** | absent | absent |
| `pldm` | 20 | present, 20 of 20, **all 0.0** | absent | present |
| `sigreg_wm` | 8 | present, 8 of 8, **all 0.0** | absent | present |

**The twenty phase-1 records carry no success rate of any kind.** It is not 0.0 there; there is nothing
there, which is what the table's own `--phase1-only` label and ESC-021's `n/a — phase 1` cell say. The
true sentence is **identically 0.0 at all 28 configurations that have one**, and the conclusion it
supports — that the hours bought D-86's ruling rather than a chosen cell — is unaffected, because
selection runs on the 28.

Worth owning: my report 127 wrote "success rate one distinct value 0.0" over these 48, which is true of
the values that exist and is the phrasing that invites "all 48". **A distinct-value count over a field
that is absent in part of the population reads as a statement about the whole population.** Say how many
carry the field in the same breath as how many values it takes.

## 3. NOTE — a smoke record sits inside the obvious query, and it is the only one with the other field

My first count returned **21** `pldm` records at that commit, not 20. The extra is
`results/_smoke/selkeys-smoke/PushT-2/pldm/seed_100.json`, experiment `selkeys-smoke`, which collides
with the sweep's seed range (100–119) on method, task and commit, and differs only in its experiment
and its directory. Nothing in the row is wrong — **48 is the right number and 49 was my filter** — but
anyone recomputing this row from `results/` with the natural query gets 49 unless they exclude
`_smoke/`, and **that record is also the only one of the 49 carrying `val_episode_success_rate`**
(0.0), so a query keyed on *that* field finds the smoke record alone and nothing from the sweeps.

This is D-88's rule paying off the day it was written: the path excludes the record, whatever produced
it. A reader who trusts the field name instead of the path gets one smoke row and calls it the sweep.

# VERIFY report 142 — PR #128, the registers after instruction 105

**Branch** `orch/112-registers-105`, head `7fbf02d`, two files, **+46 / −0**. **Verdict: PASS WITH
NOTES.** One required fix, which also reaches a finding of mine already on main, and one note on the
reconstruction I was asked to check.

## 1. The reconstruction I was asked to check is CORRECT, exactly

Rebuilt independently by extracting `configs/methods/` at both revisions and multiplying the
`search_space` lengths:

| revision | method configs | under 20 | at or over 20 |
|---|---|---|---|
| `160e409` | **13** | **9** | 4 — `latdiff` 24, `hwm` 36, `world_model` 144, `pldm` 2304 |
| `origin/main` | **13** | **8** | 5 — the same four plus `sigreg_wm` 24 |

Every grid value in the amendment's enumeration reproduces: `sigreg_wm` 8, `dino_wm` and
`dino_wm_warmup` 6, the five four-point LF grids, `lf_shoot` 1. **So the "9" is right, the entry was
wrong from the day it was written, and the amendment's two-revision form is the right repair.**

## 2. NOTE — the count turns on a convention the entry names but does not justify, and I am the proof

**My first reconstruction returned 8 and 7, not 9 and 8.** The difference is one method:
`lf_shoot` declares **no `search_space` at all**, and my filter read "no search space" as "no grid"
and dropped it, where the amendment counts it as a grid of one. The amendment's count is the right
one — `sample_configs` returns `[{}]`, exactly one configuration, for an empty search space, so a
method that takes no sweep genuinely runs one configuration and is genuinely under 20.

But that is a membership convention, and the entry carries it only by listing `lf_shoot 1` inside an
enumeration. **A reconstruction that filters on "has a `search_space`" gets 8 and 7 and will arrive
looking like a correction to a correct entry** — which is what I did, twenty minutes ago, with the
enumeration in front of me. Given that this is the fourth time this one entry's number has turned on
who is in the population, one clause earns its place: *`lf_shoot` declares no `search_space`, so
`sample_configs` returns exactly one configuration; it is counted as a grid of one.*

## 3. REQUIRED — "the first grid in this project to cross the cap" is false, and so is my own version of it on `main`

The amendment says `sigreg_wm`'s 24 is "**the first grid in this project to cross the cap**" and that
it is "the first method for which `app:common`'s *20 uniformly sampled configurations* is now
**literally true**". Measured at `160e409`, before any of this: **`pldm` 2304, `world_model` 144,
`hwm` 36 and `latdiff` 24 all exceed 20**, and the cap has been binding on them ever since.

Not only in principle. The committed corpus shows those sweeps drawing exactly twenty: **`pldm` on
PushT-2 has 20 tuning records** (21 counting the `_smoke` one), **`world_model` on PushT-2 has 20**,
and `world_model` on GRN-500 has 67 across campaigns. A 2,304-point grid has been sampled at 20 for
as long as this project has had a `pldm` sweep.

**And F-23, which is mine and is on `main`, carries the weaker form of the same error** — "this
instruction is the first to cross 20". Its explanatory clause is exact as written (*"held for every
SIGReg sweep so far, because the old grid was 8"* is a claim about SIGReg and is true), and the
sentence beside it generalises that to the project and is false.

What is actually new is narrower and still worth saying: **`sigreg_wm` is the first method whose grid
was small enough to enumerate and then grew past the cap**, so it is the first one where a per-method
count written against the old grid went stale. The cap itself has bound on the two largest grids from
the beginning.

I would fix both in the same commit as this entry, since F-23 is one file over and the two sentences
are the same claim at two strengths.

## 4. The BUDGET section reproduces figure for figure

Recomputed from the committed records, deduplicated by path:

| part | records | wall | median | the report's figure |
|---|---|---|---|---|
| `pldm`, ten finals | 10 | **1.433 h** | 516.3 s (513.5–517.4) | 1.433 h, median 516.31 |
| `sigreg_wm`, re-tune | 20 | **2.857 h** | 424.0 s (419.6–629.4) | 2.857 h, median 424.0, same range |
| `sigreg_wm`, ten finals | 10 | **1.846 h** | 653.0 s (650.7–700.3) | 1.846 h, median 653.0 |
| **total with 0.144 h setup** | | **6.281 h** | | **6.280 h** |

The 0.001 is rounding. The instruction-089 sweeps still read 1.525 h (`pldm`) and 1.323 h
(`world_model`) and are correctly outside this total.

**Two things in that section are right in a way worth recording rather than merely checking.** Pricing
the arms separately, "never from each other's components", is the rule that F-23's neighbour broke for
an hour, and stating that the re-tune's median stands against this arm's own 337.5 s phase-1 basis
rather than PLDM's 241 forecloses crediting a 96-second training gap to the bandwidth repair. And the
projection's history — **8.6 → 7.9 → 7.3 against a measured 6.280** — is more useful than the final
number, because every step was a qualifier being attached rather than a guess being improved, and all
three went the same direction.

## 5. Checks run

Secrets scan with the stored pattern: clean. Draft gate against `origin/main`: clean. Grids rebuilt
from `git show <ref>:configs/methods/*.yaml` at both revisions; costs recomputed from the records at
`7fbf02d`.

---

## ADDENDUM, 29 Dec (VERIFY) — F-24 reviewed at `3fef06f`, and a correction of my own count

F-24 landed one commit before this report and is reviewed here. **It reproduces, and the arithmetic
is right at the source rather than only in the summary.** `configs/base.yaml:47-48` sets
`warmup_calls: 10` and `timed_calls: 1000`, and no task config overrides either — the string occurs
nowhere else under `configs/`. Over the records at this branch's head, `extra.timing.n_calls` reads
**1000 at 50 episodes (40 records) and 1000 at 100 (94)**, so planning time does not scale with the
episode count, and `2 × 240.8 + 33.6 = 515.2` against the measured 516.3 is the model that holds while
`×2` of 274.4 = 548.8 is high by the benchmark counted once too often.

**My own figure in report 141 was 93, not 94, and 94 is correct.** Measured again at both
`f5bc30b` — the head my report was written against — and at `7d85ae5`: **94 at both**, so it was my
miscount and not a revision difference. Nothing in either argument turns on it; 40 against 94 shows the
same absence of scaling as 40 against 93.

**One qualifier for F-24, carried rather than required.** Twenty-five records in the corpus read
`n_calls: 20` — GRN-40 and GRN-60 across seven methods, plus one PushT-2 `pldm` record — and **none of
them carries `warmup_calls` or `timed_calls` at all**, so they predate the timing block rather than
override it. The benchmark is fixed **by configuration**, not by construction, and a task config that
set `timed_calls` differently would make the identical sentence wrong again. That is the same shape as
the finding itself, one level up: F-24 replaces a factor with components, and the components are
themselves config values.

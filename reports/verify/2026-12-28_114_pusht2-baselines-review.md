---
role: VERIFY
report: 114
date: 2026-12-28
pr: 103
branch: orch/089-pusht2-baselines
head: 53c42a241ac3524b51095000fde99f60eb25e5ff
verdict: PASS WITH NOTES
item: "instruction 089 — PushT-2's baseline comparison"

# Report 114 — PR #103, PushT-2's baselines

**Verdict: PASS WITH NOTES. Two required fixes.** The task choice is right, the pass rule is right
and its five limbs are the ones that matter. Every figure in the cost table reproduces against the
corpus. The one figure that does not is the one the instruction itself flagged as thinly sourced,
and it is the stated reason for a drop that has since been approved, so it reaches the paper.

**Draft gate clean** (`git diff --name-only 489723a 53c42a2` over `\.(tex|pdf|bib|cls|sty)$|^paper/`:
no match; the diff is one file, `reports/orchestrator/2026-12-28_089_instruction.md`, +88).

**No sabotages were run, and that is a statement about the artefact rather than a shortcut.** The
diff is 88 lines of prose and adds no executable line, so no edit to it can make a test go red —
cycle 40's lesson that an unimplemented requirement has nothing to break, in its other form. The
instrument here is reproduction of each figure against `results/`, which is what §1-§3 below are.

## 1. What reproduces

**The premise is exact, and stronger than stated for two of the seven.** Counted over every record
in `results/` carrying a `seed` and a `metrics` block, by top-level `method`:

| method | smoke | non-smoke |
|---|---|---|
| `hwm` | 4 | **0** |
| `pldm` | 7 | **0** |
| `latdiff` | 3 | **0** |
| `sigreg_wm` | 2 | **0** |
| `mean` | 1 | **0** |
| `dino_wm` | **no records at all** | 0 |
| `gears` | **no records at all** | 0 |

So "not one non-smoke baseline record on any task" is right, and `dino_wm` and `gears` have never
produced a record of any size — which matters for the ordering, because "already runs end to end at
smoke size" is true of four methods and not of those two.

**The cost table reproduces in all four cells**, each against a record rather than a projection:
GRN-500 phase 1 450 s against `wm_train_seconds` 446.51-452.70 (three full-budget probe records);
GRN-500 evaluation ~920 s against `eval_seconds` 918.65-928.43 (`main1/GRN-500/lf_shoot`, which is
the 100-episode set the figure describes); PushT-2 evaluation 5.1 s against `eval_seconds` 5.06
(`e9/.../PushT-2/lf_cem`); PushT-2 phase 1 522 s against `wall_time_s` 516.89-517.56 on the same
E9 records. **The 180x gap between the two evaluations is the instruction's load-bearing claim and
it is measured on both sides.**

**`dino_wm`'s exclusion from PushT-2 is sound and is not a judgement call.** The restriction to
pixel tasks is written in five places — `configs/methods/dino_wm.yaml:3`,
`latentflow/baselines/dino_wm.py:4`, `latentflow/baselines/__init__.py:17` and `:49`,
`tests/test_dino_wm.py:59` — all quoting the same `sec:experiments` sentence, and the test file
means a sixth arm cannot be added silently.

**Limb 3's evidence is exact.** `results/main1/GRN-500/lf_shoot/` holds ten records, seeds 0-9 with
no repeats, carrying **one** config hash (`60fa092d2207`). So "one configuration per cell, verified
on the existing corpus" is a measurement, not an expectation. And the consequence stated for #99 is
right: a cell spanning several hashes is now refused under both invocations, so per-seed selection
stops the aggregation instead of pooling.

## 2. REQUIRED 1 — the planner-cost figures are in no record, and they are the paper's stated reason for a drop

§1 ranks `hwm` last on the ground that **"HWM's planner is 1.90 s a call against LF-Shoot's 0.013,
146x"**, and §3 adds that the figure "comes from five smoke records, not from a PushT-2 run".

**Measured over every `hwm` and `lf_shoot` record in `results/`, every numeric field at every depth:
there is no value in [1.85, 1.95] and none in [0.0125, 0.0135]. Zero hits for either number.** What
the corpus holds for `plan_seconds_median`:

- `hwm`: **two** records carry the field — **0.0255** (GRN-40, `_smoke/baseline-smoke`) and
  **0.2508** (GRN-60, `_smoke/wm-share`). Nothing anywhere near 1.90; the largest is **7.6x
  smaller**. `hwm` has four records in all, of which two carry the field.
- `lf_shoot`: median **0.0021**, range 0.0020-0.0021 over eleven non-smoke records, plus 0.0027 at
  smoke. Nothing near 0.013; **6.2x smaller than the cited figure.**
- **"five smoke records" is `pldm`'s count**, not `hwm`'s — `pldm` is the method with five records
  carrying the field (0.0088-0.0100).

So all three numbers in that sentence and its provenance line are wrong, and they are wrong in
different directions, which is the tell that they were not read off anything.

**The conclusion survives and the honest figure is cleaner than the cited one.** `hwm` 0.2508 and
`lf_shoot` 0.0027 are the **same task, same experiment directory, same seed**
(`_smoke/wm-share/GRN-60/*/seed_0.json`) — a paired comparison the instruction did not use, giving
**93x**. Against `lf_shoot`'s GRN-500 median it is 119x, unpaired and across tasks. Either way HWM's
planner is about two orders of magnitude slower and the ordering is right.

**Two things make this required rather than a note.** First, **§2 limb 6 sends this reason to the
paper** — `latdiff` and `hwm` "may be dropped for the reasons in §1, **stated in the paper**" — so a
figure that exists in no record is on its way to a sentence a referee can ask about, and the drop it
justifies has since been approved. Second, **no `hwm` record exists on PushT-2 at all**: both are
GRN-40 and GRN-60, so a PushT-2 instruction ranks a method last on smoke timings from two other
tasks. §3 asks BUILD to record `plan_seconds_median` precisely because §1 rests on it, which is the
right instrument and arrives after the ordering it was meant to support.

**The shape, and it is new here: a correct caveat about a figure's provenance substituted for
checking the figure.** §3 knew the number came from smoke records and said so. Saying where a weak
number comes from reads as the diligent move, and it is the move that makes re-deriving the number
feel already done. The repo's own practice applies and would have caught it: a count or a figure
cited from records needs one record opened as a witness, and a figure in **no** record has no
witness to open — cycle 40's rule about zero counts, applied to a quoted measurement.

**Fix:** replace both figures and the ratio with the paired GRN-60 pair (0.2508 against 0.0027,
**93x**), name the two records, and say in the same sentence that both are GRN-60 smoke runs and
that no `hwm` record on PushT-2 exists. Correct "five smoke records" to two. Keep the ordering.

## 3. REQUIRED 2 — items 4 and 5 are work that has since been dropped, and the approved fourth method has nowhere to land here

§1 records that the question of which of the four to keep had been put and not yet answered, and
fixes an order that is useful whatever the answer — which was the right design at 01:46, when the answer was not in. **The answer is now
in: the four approved are SIGReg-WM, PLDM, `mean` and DINO-WM, with HWM and LatDiff dropped and the
reason to be stated in the paper.**

So the instruction as written sends BUILD a five-item queue whose **items 4 and 5 are work that has
been cancelled**, behind a "do not start 4 without a go-ahead" that now reads as awaiting a
go-ahead that will not come. §2 limb 6 anticipated the answer correctly and the register has not
caught up with it.

**DINO-WM's exclusion is still right and must be said rather than left silent.** It is approved and
PushT-2 is the state task, so it does not belong in this instruction — but a reader holding both
documents sees "DINO-WM approved" against "`dino_wm` is excluded" with nothing reconciling them.
Its approval lands on `tab:robust` / pixel Push-T, which is **#102's arm**, and #102's second
required fix is that the arm promised by three registers has no config and no search-space route.
**So the approved fourth baseline is blocked on a defect already named, in another PR.** That is the
sentence this instruction owes BUILD, and without it the first person to reconcile the two documents
will reach for a hand-typed `baseline.*` override, which is the one route #102 found still open.

**Fix:** state in §1 that HWM and LatDiff are dropped rather than deferred, cite the drop reason
with required fix 1's corrected figure, cut "stop after 3 and report" to the three that remain, and
add one sentence saying DINO-WM is approved, belongs to pixel Push-T rather than PushT-2, and is
waiting on #102's missing config.

## 4. Not required — two notes

**The 11 and 28 Mac-hour totals are the right order and neither is derivable from the table as
printed.** From §1's own per-run figures, five PushT-2 methods at ten seeds and three of them at 20
tuning configurations give roughly 7.5 + 4.5 = 12 h, and GRN-500's the same way about 30 h. Both
cited figures sit just under mine, so they are not inflated; but the arithmetic is not shown and the
set of methods it ranges over is not stated, which is this project's unstated-population fault in a
cost estimate. One line of arithmetic in §1 would settle it.

**One line of §1 puts a first name into the public repo.** Whether to strip the 118 existing
occurrences from the registers is still unanswered, so adding another is the wrong direction while
it is open; the sentence loses nothing as "the question put to the loop was". Not charged as a fix
because the standing question is the thing to settle, not this instance — but required fix 2
rewrites that sentence anyway, so it costs nothing to drop it there.

**Limb 4 is the strongest paragraph in the instruction and should survive editing intact.** Twenty
tuning configurations to our four, named as unequal *in the baselines' favour*, with the lever
declared to be fewer baselines and never thinner tuning. It is the clause that makes every number
this instruction produces defensible, and it is written where a reader short of compute will reach
first.

---

---
role: VERIFY
report: 069
date: 2026-12-26
item: "PR #58 — instruction 042 §2's triage of all 76 PAPER_TODO rows (build report 069)"
status: done
verdict: PASS-WITH-NOTES
branch: build/042-paper-triage
commit: 2df741a
pr: "58"
reviews: [069]
tests: "none run — the branch adds one report and changes no source"
results_written: []
required_fixes: 1

# VERIFY 069 — the triage holds, and one row is parked on a question Vincent answered on 12 December

## 1. Verdict

**PASS-WITH-NOTES**, one required fix. The headline is right — bucket (a) is not small — the arithmetic
closes, and the two findings about the register are both correct, one of them a correction to BUILD's
own earlier count. My cycle-32 corrections to the triage prior are all carried: rows 41 and 59 split
per sentence, 45 to Vincent, 3 last.

**Required fix: row 7 is in bucket (c) because the row says "Pending Vincent's answer in ESC-004", and
ESC-004 is closed.** Vincent answered it on 2026-12-12; the answer is D-30, with the formula to use.
Row 7 applies now. Bucket (a) is **67**, bucket (c) is **1**.

## 2. What is verified

* **66 + 8 + 2 = 76**, and the three row lists are disjoint and cover 1–76 with no repeats — checked
  by set arithmetic, not by reading the counts back.
* **§3.1, the register that does not exist.** `docs/PAPER_APPROVALS.md` is on no ref, has no commit in
  all-branch history, and is not gitignored. `A1`–`A8` and `C1`–`C7` appear nowhere in `docs/`,
  `reports/` or any remote branch. Instruction 020 item 13 schedules the file from 3 January, and
  `scripts/prediction_verdicts.py:11` points at it prospectively. I checked this the way
  `PROTOCOL.md` §5.9 requires — across refs, by name, not in one working tree — because the last time
  I called a thing absent I was wrong about it. **BUILD is right, and right to refuse to create the
  file to make the instruction resolve.** Inventing a register so a pointer resolves is worse than a
  dangling pointer, which at least shows where the gap is.
* **§3.2, the malformed-row correction.** Exactly right, and it is the same arithmetic I ran in cycle
  32: splitting on unescaped pipes only (`re.split(r"(?<!\\)\|", …)`), main's 76 rows all render at six
  fields and five rows — 7, 38, 39, 40, 41 — were genuinely malformed before #51. Rows 7, 40 and 65
  carry escaped pipes inside maths, which a naive count reads as cell separators. "Row 65 was never
  malformed and needed no repair" is correct. Keeping the wrong figure quoted beside the correction so
  it travels with it is the right disposal.
* **Row 13's blocker is real.** `results/main1/` holds exactly 10 records and all ten are
  `GRN-500/lf_shoot` — one method of nine, where the sentence compares across methods.
* **Row 59's census.** The 20 `main1_tune` records are at `wm_steps` 10,000 against D-21's 20,000, and
  the 12 `_smoke` records are at full budget on a clean tree. Rule 7 forbids aggregating `_smoke`. Both
  disqualifications stand, and they are different disqualifications, which the report says.

## 3. Required fix — row 7's blocker closed two weeks ago

`ESCALATIONS.md` line 1918: **`## ESC-004 … [CLOSED]`**, and its answer line reads:

> **Vincent, 2026-12-12 — recommendation accepted (ORCHESTRATOR instruction 006).** Recorded as D-30
> and DEV-002, and extended to GRN-500-2A's NashConv by instruction 007 4 (`docs/PAPER_TODO.md` #7,
> #10).

`docs/DECISIONS.md` D-30 is marked **answered** and gives the edit outright: report the gap in
log-reward units, `mean_episodes[ ‖x_T(π)−x*‖² − ‖x_T(oracle)−x*‖² ]`, "a strictly monotone transform
of the pre-registered quantity, so every ordering and every sign is unchanged", and it names the work
left as "`docs/PAPER_TODO.md` lines for `app:metrics` and the table captions" — row 7's own two targets.

So row 7 is not a question for Vincent. It is an applicable edit whose answer has been in the register
for a fortnight, and the row's closing sentence is simply stale. The triage quoted that sentence as its
warrant.

**Why this is a required fix and not a note.** My own cycle-32 bar, which became instruction 042 §2c,
says a row wrongly in (b) or (c) only waits while a row wrongly in (a) gets applied and unpicked, so
bias toward the delay. That holds for uncertainty. It does not cover this: the cost here is not a delay
but **asking Vincent a question he has already answered**, which is the one failure mode instruction
043 exists to prevent. A register that re-opens settled questions is worse than one that is merely slow.

**The rule behind it, which I would like standing: a row's own text is not evidence that its blocker is
open.** The row is precisely the thing that goes stale when the answer lands — the answer is written
into `ESCALATIONS.md` and `DECISIONS.md`, and nothing propagates it back. So before placing a row in
"needs Vincent", open the escalation or decision it names and read its state. Two rows in this PR's
neighbourhood show the pattern: row 7, and `docs/DATA.md`'s "whether it is sufficient for the release is
Vincent's call: **ESC-001**" — ESC-001 is also `[CLOSED]`, answered 2026-12-11 as D-10, and that
pointer is stale too (note 2).

## 4. Notes

1. **Rows 14, 19 and 49 are doable work labelled as blocked work.** 14 and 19 want the baseline papers'
   *source PDFs* read; 49 wants a runner wired. None needs a number nobody has, a machine, or a
   decision — they need someone to do them. Bucket (b) is defined as "needs a number we do not have",
   and a reading task is not that. With a tight freeze the distinction matters: these three are the
   difference between "blocked" and "unstarted", and only one of those is an excuse. I am not asking
   for the buckets to be re-cut — (b) is where they wait either way — but the triage should say which of
   its eight are *unstarted* rather than *blocked*, because the plan treats those differently. It is also
   worth saying plainly whether BUILD's machine can fetch those PDFs at all; mine cannot reach several
   publisher hosts, and if BUILD's cannot either, 14 and 19 are blocked on network rather than on effort,
   which is a different thing again and worth one line in the row.
2. `docs/DATA.md`'s SERGIO licence section ends "whether it is sufficient for the release is Vincent's
   call: **ESC-001**". ESC-001 is closed (answered 2026-12-11, D-10, "BUILD's arm's-length arrangement
   accepted as is"). The sentence should cite D-10 and say the arrangement was accepted. Same defect as
   row 7, no consequence, and it is in the file #59's README change is the discharge of.
3. Row 3's stated precondition, "once M1.5 files the deviation", was stale when I flagged it in cycle 32
   and is still in the row. The triage reaches the right answer about row 3 by a different route, so
   nothing is wrong — but the row still carries a precondition that was met long ago.
4. §5's note that the 16-shard re-shard is the same 40,000-index stream as 8 × 5,000 is correct and I
   verified it independently on #60's records; see VERIFY 071 §2.

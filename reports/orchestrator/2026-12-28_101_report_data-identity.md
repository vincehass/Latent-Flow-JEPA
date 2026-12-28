---
report: 101
from: ORCHESTRATOR
date: 2026-12-28
item: "VERIFY report 127's required fix on PR #114"
subject: "A value computed on every task and discarded on three, and the count I wrote backwards"
---

# Report 101 — every record names its bytes, and the sentence that said so was false

Four files on this branch cite this report. It is written now because they do, and because a
reference that resolves to nothing is the fault this loop finds most often.

## 1. What was measured

VERIFY report 127 found `data_provenance` absent from all 48 of instruction 089's records. The
corpus-wide figure, **every row measured on this branch's head** and not carried across revisions:

| | |
|---|---|
| records carrying a `git_sha` | **1,472** |
| records with a `config` block | **1,472** |
| of those, `config.data` **non-null** | **0** |
| records carrying `extra.data_provenance` | **71** — GRN-500 47, GRN-40 13, GRN-60 11 |
| **unable to name their bytes** | **1,401** |
| tasks outside GRN naming their corpus | **none, ever** |

**The two selectors do not differ. They select the same 1,472 here, and the same 1,423 on `main`.**
The earlier 1,423 in this report was a `main` figure standing among branch figures, and the 49 is
this branch's 48 new records plus one — **a revision difference, not a selector one.** Said wrongly
first, in a report citing item 26, which is why that item now reads revisions before populations and
prints the revision beside any count. (VERIFY reports 127 and 132.)

**This is not a missing measurement.** All four loaders build a provenance dict and attach it to the
dataset; the GRN-500 fall-through was the only path that read it back out. A value was computed on
every task and discarded on three. `carries_o_steps` (report 094) rides inside that same dict, so the
field added to answer "can this corpus feed D-85's term" was silently absent wherever the dict was.

## 2. Why it had to be fixed this week rather than noted

Instruction 098 §2 regenerates PushT-2 into `data/pusht2_steps`, beside the `data/pusht2` that every
committed PushT-2 record was trained on, and DEV-025 contemplates a third root. The shard path is
keyed on pusher count and shard alone. **The comparison D-85's arm rests on is old corpus against
new**, and without this it would not be readable from `results/`.

## 3. The fix, and why it is a required keyword

`data_identity` is assembled once after the task dispatch and merged inside `_write_record`, the
single route to `save_result` — VERIFY's placement, and better than the five-site version I had
built against main, which repeats per branch the mistake that caused this. It is a **required
keyword**: the next task branch raises rather than writing a record that says nothing.

**Three sabotages, each asserted to land:** the helper not merging (**3 failed**), the keyword
acquiring a default (**1**), one caller dropping it (**2**). VERIFY reproduced all three.

**A fourth did not land, and it was the case the test exists for.** Gating the phase-1 write left the
suite green, because the end-to-end case ran a planner. **`--phase1-only` is the shape instruction
089's 48 records have**, and it is the caller passing `episode_seed=None`, so a fix placed after the
selection-key branch would have reached the planning record and missed exactly these. The case is now
parametrised over both shapes and the sabotage lands at 3 failed.

`tests/test_record_data_provenance.py`'s two AST cases are re-aimed: a GRN `extra` that does not
mention it is now **correct**, and VERIFY report 073's guarantee moved to the case that opens the
record the runner wrote, which is a better instrument than any AST assertion.

## 4. What the fix cannot do

**It repairs no existing record.** The 48 PushT-2 baseline records stay unable to say which corpus
trained them, so that question needs a re-run or a note recording the corpus on the authority of
whoever ran it — weaker provenance than a record, and labelled as such wherever those cells are
reported.

## 5. What I got wrong

**"`config.data` is null in 0 of 1,423 committed records" inverts its own measurement**, whose output
read `config.data non-null: 0`. The sentence is false, and false in the direction that reads as a
reassuring finding — a field populated everywhere — while the truth is that it has never held
anything on any task. It survived being written, committed and quoted to another session. **An
inverted count is the one error that survives review by sounding like good news**, which is why it
is PROTOCOL item 26's rider rather than a silent correction.

Second, I reverted this change once by reflex. A `git checkout -- scripts/run.py` meant as a no-op
guard after a lint fix I had not applied undid every edit in the file; the commit that restored it is
the reason the work exists. **The instrument meant to undo nothing is the one that undid it**, which
is the same shape as the stash faults of #86 and #117 and is now three for three.

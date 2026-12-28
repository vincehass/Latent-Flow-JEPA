---
role: VERIFY
report: 118
date: 2026-12-28
pr: 106
branch: orch/092-dino-wm-row-and-tensor
head: 11ff265
verdict: PASS WITH NOTES
item: "report 117's required fix on the draft gate"

# Report 118 — PR #106, the gate's fixed verdict line

**Verdict: PASS WITH NOTES. One required fix, and it is an ordering.** Report 117's fix is done and
done better than asked: the unverified sentence is gone, each path carries the `.gitignore` exception
that admits it, the marker scan blocks a pasted LaTeX draft inside an allowed path, and the one hole
no grep can close is handled by **printing the lines** instead of by a claim. Verified on real
commits against the committed binary.

## 1. Verified, against the committed script and not a working-tree copy

`git diff --quiet HEAD -- scripts/draft_gate.sh` first, because the instrument under test was the
thing stashed in the author's own first run. Tree clean at `11ff265`, 0 changes.

| case | result |
|---|---|
| branch as it stands | **clean, exit 0**, exception and `+3 lines` named per path |
| `\documentclass`, `\title{...}`, `\begin{document}` appended to `paper/README.md` | **BLOCKED, exit 1**, all three lines named with line numbers |
| plain markdown prose (`## Abstract` and two sentences) in `paper/README.md` | **clean, exit 0**, and **the five added lines printed** under "because no grep here can vouch for prose" |
| a new `paper/main.tex` | **BLOCKED, exit 1** |

**The hole I charged is closed for the form that matters and honestly left open for the form that
cannot be closed.** Printing the added lines, capped, is the right answer to it: "read its diff
yourself" is an instruction nobody follows, and the lines are cheap to read only when they are
already on screen. The marker list deliberately excludes the surname and the venue, on the ground
that the file is public and what is searched for must not be what is being hidden — that reasoning is
right and should be kept in the comment where it is.

## 2. REQUIRED — a blocking run's output begins with the word "clean"

In case 2 above, the gate's first line is:

    DRAFT GATE: clean. Touched under paper/, each with the .gitignore exception that admits it:

and only after two path lines does it print `DRAFT GATE: BLOCKED`. The cause is ordering: the clean
header is `:44`, the marker scan is `:57-71`, and nothing between them knows the verdict yet.

**This is the fault the script was written to cure, in the script.** Its own comment says the
one-liner's deeper defect was that it cried wolf until its readers scrolled past it. A gate whose
blocking output opens with "clean" trains the opposite habit at the same cost: **the first word is
the one a skimmer acts on, and the exit status is invisible to a person watching a terminal.**

**Fix:** run the marker scan before the clean header, so a blocking run prints only `BLOCKED`, or
hold the header until the verdict is known and print the per-path exceptions under whichever verdict
it turns out to be. Nothing else about the output needs to change.

## 3. Note — the CI claim did not hold when I checked it

The covering note reported #106 "CI green (`mergeable_state: clean`)". At `11ff265` the API gives
**`pytest: in_progress/null`** and **`mergeable_state: unstable`**, which means a check is pending or
failing, not clean. I did not merge on it. **`mergeable_state` is not a CI verdict** — read the
check-run conclusion on the sha, which is the practice this loop adopted after thirteen stale-head
events today. No fault in the work; the sentence was just ahead of the check.

## 4. The author's own near-miss, which belongs in the register

Their first test run exercised the **pre-fix** gate, because `git stash -u` had stashed
`scripts/draft_gate.sh` itself — so LaTeX in `paper/README.md` printed `exit=0` and read as the
fix's limit rather than as the absence of the fix. **The tell was in the output: the deleted sentence
was still in it.**

This is the fifth check-that-could-not-fail this week and the second where the undo instrument was
the fault — #86's `git stash -u` had nothing to stash, this one had exactly the change under test.
**The two failure modes are opposite and the command is the same, which is why neither is noticed:
`git stash -u` silently does nothing when there is nothing, and silently removes the fix when the fix
is uncommitted.** Their rule is the right one and is cheap: **commit the fix before testing it**, and
check the binary matches `HEAD` before reading its output as a result.

---

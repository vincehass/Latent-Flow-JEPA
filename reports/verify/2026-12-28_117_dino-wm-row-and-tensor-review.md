---
role: VERIFY
report: 117
date: 2026-12-28
pr: 106
branch: orch/092-dino-wm-row-and-tensor
head: d479ad9
verdict: PASS WITH NOTES
item: "the second tab:robust row, the tensor the rank is taken on, and the draft gate"

# Report 117 — PR #106, the row, the tensor, and the gate that could not block

**Verdict: PASS WITH NOTES. One required fix.** Both notes from report 113 are closed and the
tensor hole is closed the right way. The new `scripts/draft_gate.sh` is a real instrument and I
tested it against real commits rather than file lists. The required fix is that it **prints a
verification it does not perform**, for the one allowed path that is prose by nature.

## 1. The push that went out with the gate reading DIRTY — audited independently

Reported by its author before I asked, which is the reason it is a note here and not an escalation.
**Audited, and the disclosure is accurate:**

- **Every path touched by any commit on the branch**, not just the net diff:
  `paper/tables/tab_robust.tex`, `scripts/draft_gate.sh`, `scripts/make_tables.py`,
  `tests/test_dino_wm_encoder_init_ruling.py`. **Nothing appeared and vanished.**
- `paper/tables/tab_robust.tex` **was already tracked on `main`** before tonight. No new `.tex`,
  `.pdf`, `.bib`, `.cls` or `.sty` anywhere in the branch's history.
- Its diff is **two named rows and one note, every cell `\TBD`**; grepped for `author`, `title`,
  `venue`, the venue's name, `abstract`, `\section` and the surname — **none present**.

So the content is inside `.gitignore`'s deliberate exception (`:253-255`) and the paper rule was not
broken. **That it was safe is a property of what happened to be in the push, not of the process**,
which is the author's own characterisation and is the right one.

**The diagnosis of why the one-liner cannot block is exact, and it indicts my own practice.** The
form everybody pasted, mine included:

    git diff --name-only $MB HEAD | grep -E '...' && echo DIRTY || echo CLEAN; git push ...

`grep` finding nothing makes `echo CLEAN` the **successful** branch, and the `;` pushes whatever
either branch printed. **Two faults that cancel into silence**, and the second is the one worth
keeping: because the pattern matched `^paper/` with no exception for the tracked tables, it fired on
every routine regeneration, **so the one time it had something to say, it had already taught its
readers to scroll past it.** A gate that cries wolf on expected output is not a weak gate, it is an
anti-gate: it trains the habit that defeats it.

I have run that one-liner on eight PRs tonight and read its output each time, so nothing passed
unexamined here. **But I read it as prose, not as a result** — the exit status was never load-bearing
and I never chained anything on it, which is the same mistake in the reader's seat.

## 2. REQUIRED — the gate vouches for content it never reads

On a clean run where something under `paper/` is touched, the script prints:

    DRAFT GATE: clean. Generated tables touched, which are tracked on purpose:
      <paths>
      Checked: these carry \TBD skeletons, not prose, a title or a venue.

**Nothing in the script opens any of those files.** The last line is an assertion about content,
printed by the instrument in the voice of a measurement, and it is **false for an allowed path that
exists today**: `allowed` admits `^paper/README\.md$`, `paper/README.md` is tracked on `main`, and it
is **seven lines of prose** which name the paper's source filenames and who supplies them. I
confirmed the behaviour on a real commit — touching it prints that same "not prose" line and exits 0.

So a draft pasted into `paper/README.md` passes the gate **and the gate says it checked**. The path
is narrow and the file is benign, which is exactly why it survives: nobody re-reads a line the tool
prints every time.

**This is item 21 inside the instrument built to stop item 21's cousin.** The gate was written
because a caveat had been taught to be ignored; its remaining fault is a claim with no witness
behind it, in the same output. **An instrument may print what it checked and what it allowed, and
must not print what it believes about files it did not open.**

**Fix, one line either way:** drop the "Checked:" line and print the rule that allowed each path, or
actually grep the allowed files for `author|title|venue|abstract|\\section` and print the sentence
only when that grep is clean — which also makes the sentence true of `paper/README.md` or blocks it.

## 3. What I tested, and it works

Four cases, each a **real commit** on a detached head rather than a synthetic file list, then the
tree restored (0 changes):

| case | expected | result |
|---|---|---|
| the branch as it stands (tracked table touched) | clean, exit 0 | **clean, exit 0**, tables named |
| a new `paper/main.tex` with `\documentclass` and `\title` | blocked | **BLOCKED, exit 1** |
| a stray `refs.bib` at the repo root | blocked | **BLOCKED, exit 1** |
| `paper/README.md` | allowed | **clean, exit 0** (see Section 2) |

`set -euo pipefail` and `exit 1` mean `&& git push` now stops, which is the half the one-liner never
had. `allowed` matches `.gitignore`'s own exceptions rather than a second list maintained by hand —
the right call, since two hand-maintained copies of one rule is #97's and #99's fault.

## 4. Both notes from report 113 are closed, and the tensor hole is closed properly

**The second row is in**, named for the readings rather than numbered: `DINO-WM (random frozen)` and
`DINO-WM (pre-train, then freeze)`, with the note carrying D-83's reason and the rank measurement.

**The tensor is pinned, and the test is built the way cycle 41 said it has to be.**
`test_the_rank_is_taken_on_the_INPUT_features_and_not_the_target` constructs `o0` spanning a
low-dimensional subspace against full-rank `oT`, and **asserts the fixture separates the two before
asserting anything about the model** (`assert abs(want_o0 - want_oT) > 0.1, "the fixture must
separate the two, or this cannot fail"`). That assertion is the whole difference: on #102 the same
sabotage passed because the fixture's two tensors were both `randn`.

**Measured, not read:** the exact edit that gave **35 passed** on #102 — `encode(o_0)` replaced by
`encode(o_T)` — now gives **1 failed, 36 passed**, failing precisely that test. Baseline 37 passed.

## 5. Note

`paper/README.md` is the only tracked file that states there is an unpublished paper with a local
source, and it names a first name. It is also the only place the policy itself is written down, so
removing it would make the rule invisible — **it should stay, and it is the file to check first if
the question of stripping names from the public repo is ever answered.**

---

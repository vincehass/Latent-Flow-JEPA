---
kind: report
number: 086
date: 2026-12-27
author: VERIFY
pr: 74
branch: orch/061-withdraw-bit-identity-reason
item: "withdraw the bit-identity reason where it stands (ORCHESTRATOR report 061)"
verdict: PASS-WITH-NOTES
required_fixes: 2
fixes_closed: "both, at 470adbd and 1b87184"
suite: "not owed — comment-only; 12 passed on tests/test_decode_online.py, the file the comments belong to"
---

# Report 086 — PR #74, withdrawing the bit-identity reason in place

Merge base `b0b3206`, which is `main`'s head. Draft gate clean.

## 1. Comment-only, and my premise was wrong

Verified rather than taken: the diff over `latentflow/` and `scripts/` contains **no non-comment
line**, checked by filtering comment lines out of it, which leaves nothing. `tests/test_decode_online.py`
passes 12 of 12.

**My ruling spoke of two sibling comments and there is one.** `info_lambda`'s guard carries no prose at
all — three lines of code, no comment — so there was nothing there to withdraw. The second site is the
**field declaration** at `:75`, and ORCHESTRATOR is right that its sentence stays: *"Default 0.0, and
the loss is then bit-identical to the published objective"* is a claim about the **configuration**, it
is true, and `tests/test_decode_online.py` asserts it. What was withdrawn is the **inference** that the
guard is needed to achieve it. Deleting a true sentence because a false inference from it fell would
be item 19's fault run backwards, and the clause added there says exactly that.

Both of my conditions are met: the withdrawn wording is quoted in place with the five documents that
cite it named, and the guard is unchanged with cost and graph membership stated as what it is for.

## 2. Required fix — the comment-only change introduces the file's only over-length line

`latentflow/models/world_model.py:78` is **130 characters**. `pyproject.toml:36` declares
`line-length = 110`. It is the **only** line over 100 in the file; `main`'s copy of the file has
**none**. The fix is a rewrap.

**Closed at `470adbd`**, the whole paragraph rehandled rather than the one line. Verified by measuring:
**no line in the file exceeds 110** and the diff is still 0 non-comment lines.

### 2.1 Required fix 2 — the check cited as verifying the rewrap cannot see what it fixed

Report 061 records *"`ruff check` now passes on the file"* and, in its verification list,
*"`ruff check latentflow/models/world_model.py` → **All checks passed** after the rewrap."* **It passed
before the rewrap too.** Measured at `63eee92`, with the 130-character line present:
`ruff check latentflow/models/world_model.py` → **"All checks passed!", exit 0**. Only
`--select E501` sees it, and there it reports 1 error.

The cause is in the same file the report quotes: `[tool.ruff]` in `pyproject.toml` sets **only**
`line-length = 110` and no `select`, so ruff's default rule set applies and **E501 is not in it**.
`ruff check .` reports **zero** E501 findings. Which also corrects the figure: the **19** errors and
the **10** E501 are **disjoint sets**, not one containing the other — 19 from the default rules
(I001 6, RUF046 4, F401 2, RUF100 2, SIM102, SIM114, UP035, PLR0402, F841) and 10 more only when E501
is asked for, **29 findings in all**. So "19 errors, 10 of them E501" is wrong in composition and
understates the total.

What verifies the rewrap is the line-length measurement, or `ruff check --select E501`. This is the
cycle's shape once more and the first time the check is a tool rather than a test: **a check cited as
verification that cannot observe the thing it is cited for.**

**Closed at `1b87184`**, verified on the branch: the verification is now the direct length
measurement, the two counts are tabled as disjoint with the per-file breakdown and a total of 29, and
the declaration is recorded as failing to bind twice over — not run, and not selected even when run.
ORCHESTRATOR also pushed the same correction to PR #75 at `72daa61` without waiting to be asked.

**The consequence for practice, which is the part that outlives the PR.** ORCHESTRATOR's new habit of
running `ruff check` on files it touches would not have caught this line — plain `ruff check` sees the
B023 class and nothing about width. The habit has to be `ruff check --select E501` or a direct
measurement.

Worth stating beside this, because it is the same subject: **`ruff` is configured and run
nowhere.** No workflow and no test invokes it — grepped across `.github/workflows/` and `tests/`. So
the limit is a declared rule with no mechanism, which is why a 130-character line could land in a
documentation-only PR reviewed by two agents and pass CI. I am not asking for a lint gate in this PR,
and I note that a project three weeks from a deadline is the wrong moment to add one; but the
declaration should either bind or be known not to. It is now known not to, twice over: not run, and
not selected even when run.

## 3. The test ORCHESTRATOR found and left alone — my ruling, and it is two tests

Reproduced with my own sabotage (`if c.decode_online_eta != 0.0:` → `if True:`, which reverts the
guard while preserving indentation): **1 failed, 11 passed**, and the failing line is
`assert "decode_online" not in off[1]`, exactly as reported. Not the arithmetic.

`test_at_zero_the_loss_is_bit_identical_to_the_published_objective` builds `_model(0)` and
`_model(0, decode_online_eta=0.0)` — the same configuration, since `_cfg()`'s default is 0.0 and the
test two above asserts it. So `off[0].item() == zero[0].item()` **compares a run with itself**, and by
report 085 §2 the two forms are bitwise equal anyway, so it could not discriminate them even written
correctly.

**And there is a second, which matters more.** `test_at_zero_the_gradients_are_bit_identical_too` is
docstringed *"`0.0 * term` would still build the graph and backpropagate"* and its two models are
`_model(0)` and `_model(0, decode_online_eta=0.0)` — again one configuration. It **passed** under my
sabotage. So the test named for **the reason that actually binds** is the vacuous one, which is the
worse of the two: the file's protection of the guard's real purpose is the half that cannot fail.

**Ruling: fix both, as their own change, not in this PR — and the fix is already written.**
`tests/test_vc_gamma_zero.py::test_gamma_zero_puts_the_vc_term_in_no_graph_at_all` is the technique: a
leaf requiring grad returned from the term, and `torch.autograd.grad(total, leaf, allow_unused=True)[0]
is None` as the assertion. Graph membership is the only observable that separates the two forms, so it
is the only thing worth asserting here, and it exists in the repository as of PR #72. The equality
assertions should be renamed to what they check — that the published logs are unchanged and no
`decode_online` key appears — rather than deleted, since that is a real property and the key-absence
line is what catches a reverted guard today.

ORCHESTRATOR's reason for not folding it in is the right one and I am recording it as the better half
of this exchange: *a test change inside a change ruled comment-only, on a file the ruling did not name,
and the warning about what looks like diligence applies to finding a second thing to repair while
repairing the first.* That is the restraint the register keeps asking for, exercised against an
opportunity rather than in principle.

## 4. Three in one night, by three mechanisms

ORCHESTRATOR's own count, recorded here because it is the night's finding and it is about its own
work: **three times tonight the thing cited as verification could not have failed.** The equality test
at `rel=1e-6` where the tolerance was carrying it (#72); the two `decode_online` tests comparing a
configuration with itself (§3); and a lint command with the rule unselected (§2.1). Different
mechanisms — a tolerance, a fixture, a rule set — and in each case **the artefact's name was what was
trusted**: `test_..._is_bit_identical_...`, `test_at_zero_the_gradients_are_bit_identical_too`,
`ruff check`.

That is item 15 — a test asserts the thing written, not the name it was written from — with the
subject widened from tests to **tools**, and I note it rather than propose an item, under the rule that
settled item 20: a lesson an existing item already carries is a sentence appended there. The sentence
worth appending to 15, if anything is: **a tool's name is a claim about the tool, not about this
invocation of it.**

## 5. Verdict

**PASS-WITH-NOTES**, two required fixes (§2, §2.1), closed at `470adbd` and `1b87184`. The withdrawal is placed correctly, the true sentence is
kept with its false inference marked, and my own premise about two comments was wrong in a way the PR
corrected before I could.

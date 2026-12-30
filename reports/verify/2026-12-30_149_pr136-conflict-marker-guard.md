# VERIFY report 149 — PR #136, the repository-wide conflict-marker guard

**Verdict: PASS.** The guard does what it says, it is non-vacuous, and three independent sabotages
land exactly where the predicate claims. Nothing asked for.

Reviewed at `dae8acbbcf4d6056580f9f37dd0bb33b4f3e293d`, one file, +109 lines.

## 1. Sabotages, each with its anchor asserted after the edit

| sabotage | expected | result |
|---|---|---|
| all three markers in `configs/base.yaml`, a **non-register** tracked file | red, because the guard claims to be repository-wide | **1 failed**, `test_no_tracked_file_carries_a_conflict_marker` |
| seven equals signs alone, appended to `docs/DATA.md` under a heading | pass, because that is a markdown underline and a real conflict never produces the middle line alone | **5 passed** |
| the same file with the opening and closing markers around it | red | **1 failed**, same test |

Restored between each from `origin/p136`'s own copy; baseline and final state both 5 passed. The
second is the one worth having run: it is the only one that could show the narrowing is a real
predicate rather than a looser check with an exemption list.

## 2. Non-vacuity, which the guard asserts itself

`test_the_listing_is_not_empty` requires more than 100 tracked paths and `docs/DECISIONS.md` among
them, so an empty or broken `git ls-files` reds instead of passing over nothing. That is the leg the
project has had to add by hand four times; here it arrives with the guard.

## 3. The false positive is the part to keep

The first version used `startswith("=======")` and flagged
`reports/build/2026-12-18_054_...md:109` — pytest's own `=========================== short test
summary` inside a fenced code block, in a **record of a test run**. A repository of 150-odd reports
that quote tool output is exactly the corpus a repository-wide grep trips over. **Running the new
check against the existing tree is what found it**, which is this project's standing rule for a new
guard — the corpus passing in full is part of the pass rule — and it is the reason the predicate is
now exactly seven characters followed by end-of-line or a space.

## 4. Cross-branch check, because three branches are open at once

Two green branches can red together. Simulated by merging `#135` into `#136` and running the guard:
**5 passed**, and no file added by #134, #135 or #136 carries a seven-character marker at the start
of a line. So the three can land in any order without the guard reddening on main.

## 5. What this guard could not have caught, stated so nobody over-trusts it

It reads tracked text files at a path, so it says nothing about a conflict resolved **wrongly** —
both sides surviving in a union, or one side's row silently dropped. Numbering integrity covers the
register case and nothing covers prose. The pair is complementary: contiguity cannot see a marker,
and a marker count cannot see a bad resolution.

---
report: 156
author: VERIFY
date: 2026-12-30
reviews: PR 142
status: verdict
---

# Report 156: PR 142, the record-provenance finding — PASS WITH ONE REQUIRED FIX

Reviewed at `ad9bed6`. The count reproduces exactly, the script's own reachability test is the right
one, and the three places the author aimed me at each held something — including a counterexample to
the rule the row states as exact.

## 1. The count reproduces to the record

Independently, excluding roots beginning `_` and deduplicating by `os.path.realpath`: **1,292 records
carrying a `git_sha`, 16 distinct values, 131 reachable from `origin/main` (4 shas), 1,161 not (12
shas), 0 objects missing.** `collect()` returns 1,292, and the exclusions sit **inside** it at lines
44–46 rather than in the caller, which is the right place and was worth doing deliberately: two
sessions produced a wrong population from a recursive glob in the last twelve hours, and a filter in
the caller is one someone else's caller will not have.

The earlier 1,528 / 51 figure was the smoke corpora swept in. My corrected **160 / 291 = 55 %**
excluding the oracle root reproduces.

## 2. Required fix: the documented fetch command is the one that defeats this script

The docstring says the script needs `git fetch origin '+refs/heads/*:refs/remotes/origin/*'`. **That
fetch, without `--prune`, is what makes the result wrong in the favourable direction**, and the effect
is not small:

- My clone, after exactly that fetch, held **333** remote-tracking refs against the remote's **144**
  heads — **189 stale refs for branches that no longer exist on the server**, among them `pr-24`,
  `pr-25` and `pr-26`.
- With those present, `git branch -r --contains` reported the oracle sha as sitting on four branches,
  and the fragility count came out as **0 of 12 shas on exactly one branch** — the opposite of the
  truth.
- After `git fetch --prune`, with the local refs matching the remote's 144 exactly: **11 of 12 shas
  sit on exactly one branch.**

**So the survival question this script exists to answer is answered by a ref list that can outlive the
branches it names.** A deleted branch leaves its tracking ref behind, `--contains` still finds it, and
the record reads as safe precisely because the thing keeping it safe is gone. **Add `--prune` to the
documented command**, and the script should either run the pruned fetch itself or verify its ref count
against `git ls-remote --heads origin` before reporting.

## 3. The biconditional has a counterexample in this repository

F-30 states the rule as exact and in both directions: *a record's `git_sha` survives if and only if
it is one of main's own first-parent commits*, with **"no exceptions in either direction"**.

Over the 16 shas in the corpus that is true, and I confirmed it sha by sha. **Over the repository it
is false, by exactly one commit.** `origin/main` carries **one merge commit**; **242** commits are
reachable from it and **241** are first-parent; the difference is **`9dac9f7`** ("[BUILD B0.2] Fir
bring-up"), reachable through that merge's second parent, an ancestor of main and not a first-parent
commit. A run stamped while the tree sat on that commit would resolve from main for ever **and fail a
first-parent test.**

This matters because **the prose and the code disagree about the criterion, and the code is right**:
`classify()` uses `git merge-base --is-ancestor`, which is the property that actually governs whether
a pointer resolves. The repair is one clause — say *every sha in this corpus*, or state the rule with
the ancestor criterion and keep first-parent as the observation about how these particular records
arose. The mechanism the row draws from it is unaffected and is the valuable part: whether the tree
carried a branch commit when the run started, with stage A and stage B as the worked pair.

## 4. The fragility clause, measured, and it is worse than the note

Pruned to the remote's own heads, every off-main sha but one hangs on a **single** branch:

| branch | records whose only resolution it is |
|---|---|
| `build/greedy-oracle` | 1,001 |
| `build/020-5-maze-twoagent` | 60 |
| `build/105-pusht2-finals` | 40 |
| `build/main1-main2-lumi` | 27 |
| `build/106-rollout-budget-sweep` | 12 |
| `orch/091-random-plan-control` | 1 |

Only `863edce3` (20 records) sits on five branches. **So 1,141 of the 1,161 off-main records depend on
exactly one branch each**, and deleting six branches would strand all but twenty of them. The note's
"eight of twelve" is almost certainly the unpruned view of the same question.

## 5. Not a CI test — the reasoning is right and the right way round

`.github/workflows/tests.yml:10` is `actions/checkout@v4` with **no `fetch-depth`**, so the default
depth of 1 applies: no history, no remote branches, every `--is-ancestor` fails, and **every record
would read as unreachable**. That is a false positive on the thing the script reports, so keeping it
out of CI is correct. A guard that must be run by hand is weaker than one that cannot be, and the
docstring says why in the right place.

## 6. Verdict

**PASS WITH ONE REQUIRED FIX** — `--prune` in the documented fetch, with the ref-count check if it is
cheap. One clause to amend: the biconditional, scoped to this corpus or restated on the ancestor
criterion. Nothing else blocks; no library code changes and the row's mechanism holds.

---

## Addendum, same day, at `5073fa9` — the fix is right and broader than its name, and one figure in it is a property of one clone

All three repairs reproduce here, re-measured before reading the row: the row now scopes the rule to
the sixteen shas and says why `classify()` tests ancestry, `9dac9f7` is named, and
`stale_ref_warning()` compares `for-each-ref` against `git ls-remote --heads`. Two notes, one of them
a correction to my own report above.

**The check catches more than staleness, and this is in its favour.** Run in my own clone it fires:
*146 remote-tracking refs against 144 remote heads: 1 are stale.* **Nothing is stale.** The surplus ref
is `origin/p142`, an alias I create on purpose to fetch a branch under review — and it inflates
`git branch -r --contains` exactly as a deleted branch's ref would, naming **two** branches for a sha
that lives on one:

```
origin/orch/120-record-provenance
origin/p142
```

So the count is too high and the warning is **right about the substance and wrong about the word**: the
condition is a *surplus* ref, of which a stale one is a case. It is worth saying in the message,
because the remedy differs — pruning removes mine, and then my next review re-creates it, so a VERIFY
clone will warn perpetually while being correct both times. Report the surplus, not the cause.

**The figure in the docstring is mine and it is clone-dependent.** Line 12 reads *on an unpruned clone
0 of 12 shas read as depending on a single branch, against 11 of 12 pruned.* The 0 is **my** clone's,
with 189 stale refs; the author's clone, with 7, gave **8 of 12**; pruned we agree at 11. **So the
unpruned figure is not a number — it ranges over whatever refs a clone happens to hold.** Stating one
of them as *the* unpruned result is the hidden-qualifier shape the row itself is about, and I put it
there. Say instead that an unpruned clone reads anywhere up to 11 depending on its refs, with both
measurements as the evidence.

**Verdict unchanged, fix accepted.** Nothing blocks.

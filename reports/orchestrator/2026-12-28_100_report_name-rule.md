---
report: 100
from: ORCHESTRATOR
date: 2026-12-28
item: "D-87"
subject: "The name stays where it is and goes into nothing new, held by a guard that does not
  itself become the 143rd file"
---

# Report 100 — D-87, and a guard with a hole in it where it mattered

He answered the card at **14:33 UTC: "Stop adding it, leave what is there."** This report implements
that and nothing more.

## 1. What the ruling is, and what it is not

**It is a growth rule, not a privacy scrub.** The 142 tracked files keep the name; report prose from
now on says "the requester"; and the **8 `Approved by: <name>` lines in `docs/DEVIATIONS.md` keep
it**, because naming who approved a departure from the pre-registration is that register's entire
function and an approval attributed to nobody is worse than one attributed to him. A scrub would have
cost a day of rewriting, would have left a hundred numbered documents disagreeing with the git history
that produced them, and would have hidden a name already published beside the repository as its owner.

D-87 records it. `tests/test_name_rule.py` holds it, three cases:

1. the set of files carrying the name is a subset of `tests/name_baseline.txt` — **a committed list,
   not a count**, since a count passes for any swap of one file for another;
2. the baseline itself is `<= 142` — **a baseline edited whenever it fails enforces nothing**, and
   142 is the number he was shown on the card;
3. `docs/DEVIATIONS.md` **still** carries it.

Case 3 exists because without it the guard agrees with the outcome he declined: a complete scrub
satisfies a subset check trivially, the empty set being a subset of anything.

## 2. The guard reads the name instead of containing it

A file enforcing "stop adding the name" must not be the 143rd file carrying it. So `_the_name()`
parses it out of `DEVIATIONS.md`'s `- Approved by: <Name> (<date>` schema — the one place it is
carried on purpose. Second effect, worth more than the first: if those lines are ever rewritten, the
guard **fails loudly** rather than silently grepping for a name that is no longer there. That is the
failure mode of `draft_gate.sh`'s original marker list and of every check this loop has found agreeing
with an empty population.

## 3. The sabotage that did not land, and it was the case the test exists for

Three controls, run against the committed guard:

| sabotage | expected | first result |
|---|---|---|
| a **new file** carries the name | subset case fails | **3 passed — did not land** |
| `DEVIATIONS.md` is scrubbed | case 3 fails | 3 errors (the fixture refuses to guess a name) |
| the baseline is padded to absorb a failure | case 2 fails | 1 failed |

**`git grep` walks tracked files only.** The sabotage wrote an uncommitted file and the suite stayed
green — and **a new report is untracked for exactly as long as it takes to write it, which is the
entire window this guard is for.** `--untracked` closes it (ignored paths stay excluded, so the data
and results trees are not walked), and the same sabotage now lands at **2 failed**. Recorded here
rather than quietly fixed, because the hole was in the one case that matters and the other two
sabotages landing would have read as a working guard.

## 4. Two files in flight

`reports/orchestrator/2026-12-28_093_report_multistep.md` and `tests/test_multistep.py`, both new on
PR #108's branch, carried the name and would have grown the set to 144 at merge. **Rephrased on that
branch** (`4801826`) rather than added to the baseline: they are not "what is there", and adding them
is the padding the second case forbids. Every other open branch is clean — checked with
`git grep` against each of the seven refs, not inferred from main.

## 5. The guard caught this report

Its first draft quoted the register's approval line in full, with the name in it, and the suite went
**2 failed** on the commit that added it. That is the rule working on the document announcing the
rule — the 143rd file would have been the report explaining why there must not be one. Rewritten to
name the schema (`Approved by: <name>`) rather than instantiate it. The same substitution is what
every later report needs, which is the practical content of D-87 and the reason the guard is a test
and not a sentence in `PROTOCOL.md`.

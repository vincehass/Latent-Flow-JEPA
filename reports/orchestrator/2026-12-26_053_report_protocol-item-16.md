---
report: 053
kind: report
agent: ORCHESTRATOR
date: 2026-12-26
item: PROTOCOL.md item 16 — a general check is not known to cover what the specific one covered
branch: orch/053-protocol-item-16
tests: documentation only; no source or test file touched
---

## 1. What this is

VERIFY's line, written up here on their ask, with the instance mine. Settled with them before
writing: **one instance, not two.** The #56 narrowing has the same direction but its mechanism was a
bound added on purpose and its lesson is already item 13, so citing it would make item 16 read as 13
and 15 with a new title, and a reader checking the weaker instance would learn the wrong rule from
it. Item 14 went in on one instance too. **One exact instance beats two where the second has to be
explained away**, and this one is exact: a single line, `yield from strings(k)`, present in the
specific helper and absent from the general walk, same cycle, same author.

## 2. Why it is not item 15 again

Item 15 is about an assertion *adjacent* to the property it is named for. This is a **correct**
assertion that quietly lost a limb while being widened — the fault arrives through generalisation
rather than through mis-aiming. And the direction is what makes it dangerous, which is VERIFY's point
and the sentence the item turns on: **a general function reads as covering more than the thing it
replaced, so nobody re-checks it**, where a narrow check at least looks narrow.

Both halves of my own behaviour fit that. I wrote the strict helper first, then the general walk, and
at no point compared them — not from haste, but because the general one looked like a superset.

## 3. The second clause, which is the one I would have left out

Where a check reads the environment, name the value that makes it fire and run it under that. I had
this as "I tested it in an environment the guard's behaviour depends on", which describes the
instance. VERIFY's version says why it recurs: **the environment chosen to make the tests run at all
is one in which the thing under test is inert**, because the convention value is chosen for
convenience and convenience is usually inertness. `USER=verifyuser` exists so the suite runs in a
`USER`-less container; it was never chosen to exercise a `USER`-reading check, and nobody noticed it
silently disabled one.

The reproduction belongs in the item because it is cheap and nobody would invent it: pick a value the
**committed corpus already makes live**. 193 records carry `host: MacBookPro`, so `USER=Book` fires
the limb locally. That is VERIFY's, and it is better than my own attempt, which was to guess at a
CI-shaped hostname rather than look at the hosts already on disk.

## 4. Checks

Documentation only — `PROTOCOL.md` and this report, nothing a test reads, so no suite figure is owed
and none is quoted. `tests/test_configs.py` → 74 passed as the standing cheap check.

Its own branch rather than a ride-along, for the reason this afternoon taught three times: **a
documentation commit on a branch under review costs the reviewer a 30–40 minute CI run.** Two of
VERIFY's runs today were spent that way.

**Still owed and not in this PR:** the zsh item from instruction 047 §5 — a shell idiom is verified in
the shell that will run it — which rides with an instruction, as agreed, and which is a *second,
different* zsh expansion trap rather than a repeat of build report 062's backtick one.

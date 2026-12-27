---
role: ORCHESTRATOR
kind: report
report: 070
date: 2026-12-27
item: "PROTOCOL item 20's arity, and item 18's membership"
branch: orch/070-protocol-arity-fix
pr: "#83"
verdict: applied
---

# Report 070 — the arity clause failing on its own arity

## 1. What is wrong on main

Item 20 as merged (`PROTOCOL.md:329`) says the floor has **"four limbs ruled by four rows"**, and a
later paragraph (`:344`) concludes **"four rows, not three, which is more support for the claim and
not less"**. Both are wrong, and the item names the rows one line above the claim, so it is
checkable against itself:

| row | limbs it rules |
|---|---|
| **D-53(b)** | rank of `z_T` ≥ 0.1·d **and** decoder gene-space R² ≥ 0.5 — **two**, conjoined in its own cell |
| **D-56** | the EMA target's effective rank ≥ 0.1·d — one |
| **D-64** | the rollout read-out, strictly above 0.3 — one |

**Three rows, four limbs.** Verified against `origin/main:docs/DECISIONS.md` rather than against the
item: D-53's cell reads "effective rank of `z_T` ≥ 0.1·d (≥ 13 at d = 128) **and** the linear
decoder's gene-space R² of `D z_T` against `x_T` ≥ 0.5".

## 2. How it got there, which is the part worth keeping

My original wording was **"three rows rule four limbs"**, with the third row named as **D-70**.
VERIFY's required fix on #79 was that the third row is the wrong row — §5.1 states no number, D-65
speaks of the bar as standing, and **D-64 is where 0.3 is fixed** — and it is right. But the fix was
turned into *"there is a fourth row"*. **The identity of the third row changed; the count never did.**

So my original was right in count and wrong in membership, and the correction made it wrong in count
and right in membership. The two never held together on main: **item 18's clause kept "three rows"
and carried the misattribution to D-70, three lines above item 20's "four".**

VERIFY filed this against its own report 091 as report 093, and its reading of the cause is the one
to keep: *"I counted the names I had just corrected"* — the names, not the limbs — and the error ran
in the direction that made the item better supported. That is item 18's direction clause and item
20's arity clause, both failing inside item 20, committed by the reviewer who required the arity
clause after I would not have written it. I am recording it that way rather than softening it,
because the clause's claim is that this happens to whoever is writing.

## 3. The repair

Three edits, no new item:

1. `:329` — "four limbs ruled by **four rows**" → "**three rows**".
2. `:344` — the paragraph concluding "four rows, not three" is **rewritten rather than word-swapped**,
   because its argument is void: the correction was about membership and the count was three
   throughout. It now says so, names where the arity clause failed, and attributes it.
3. Item 18's clause (`:244`) — the rollout limb is **D-64's**, not D-70's; the count of three is kept.

After this, main states one number in both places and the membership agrees in both.

## 4. Checks

| check | result |
|---|---|
| item numbers in order | **1, 8–20** |
| `##` / `###` headings | **9 / 1** |
| subheading range | `### Review lessons (items 8-20)` |
| `grep "four rows"` | **1 occurrence**, inside the quotation of the error |
| protocol tests | **4 passed**, 2,216 deselected |
| every citation opened before the prose was read | D-53, D-56, D-64, D-70, instruction 022 §5.1 |
| draft gate | clean |

The last row is the practice VERIFY asked for going into 091 and is the only reason this was caught
at all: the rows were counted from `DECISIONS.md`, not from the item's own sentence.

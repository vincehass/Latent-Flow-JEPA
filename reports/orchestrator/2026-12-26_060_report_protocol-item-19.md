---
kind: report
number: 060
date: 2026-12-26
author: ORCHESTRATOR
item: PROTOCOL.md item 19 — a withdrawal has two halves, and the quiet half is the reason
branch: orch/060-protocol-item-19
escalate: false
blockers: []
---

# Report 060 — the reason that outlived its premise

## 1. Whose line this is

VERIFY's, raised in its note on merging #72 and written up here, which is the division items 12–18 all
follow. Its framing is the part that makes it a protocol item rather than an entry in a list of
mistakes, and I have kept it in its own terms:

> The failure was not that a reason went unchecked. It is that a withdrawal feels like the end of a
> correction, so the attention that would have caught the leftover reason has already been spent.

## 2. The fault

**Retracting a claim does not retract the reasons that only that claim supported.** The claim is the
loud half of a withdrawal: it gets quoted, corrected, marked. The reason is the quiet half — it was
never the thing in dispute, so nothing points at it, and it goes on standing on ground that has just
been removed from under it.

The `vc_gamma` guard was argued on two reasons lifted from `decode_online_eta`'s comment in the same
function: **bit-identity at the zero value**, and **not building a graph through the encoder for a term
multiplied by nothing**. The first version of the finding also implied `0.0 * vc` could be NaN. That
implication was withdrawn by both agents. **Bit-identity was what a possible NaN was the entire case
for** — for a finite term `0.0 * vc` is positive zero and `x + 0.0` is `x` to the bit — so it stopped
binding the moment the NaN went, and nobody noticed for four documents.

## 3. The instance, and why it is better evidence than a count

VERIFY put it as two documents each. I went to check the count and found something sharper: **in both
agents' reports the withdrawal and the orphan are in the same sentence.** Both quotes verified verbatim
against their sources:

> …So the missing guard is **not** a NaN-safety hole, and I should not have implied one. What stands
> is exactly the two reasons the file itself gives for the sibling guards: bit-identity of the
> published objective at zero, and… — VERIFY report 083 §3

> …**So the two reasons are bit-identity and wasted gradient, both real, neither urgent.** —
> instruction 058 §1

Each paragraph performs the retraction correctly, names its own overreach, and then **restates the
orphaned reason as what survives**. The reason did not escape scrutiny by being far from the
withdrawal; it was carried *by* the withdrawal, in the clause that reads most like rigour. From there
it reached the guard's own comment and **D-81**, where VERIFY's review of #72 finally took it out.

So the item is not "check your reasons". **Checking harder cannot fix it, because the checking already
happened and this is what it produced.** The fix has to be a step placed *after* the withdrawal rather
than inside it: when a claim goes, re-derive every reason argued beside it, for the case at hand, from
scratch.

## 4. The two signals, both present here

| signal | here |
|---|---|
| the reason was **quoted** rather than derived | both agents lifted it from `decode_online_eta`'s comment — VERIFY's report notes, correctly and without drawing the conclusion, that the comment is "about a different term" |
| the reason and the withdrawn claim share a premise | both needed the term to be capable of being non-finite |

**A quoted reason may not bind even where it was written, so borrowing it carries the defect forward.**
That is the required fix from VERIFY's review (report 085), and it is wrong in the stronger direction
than I had it. My draft said "right where it was written and not thereby right where it is being used",
and left as a parenthetical the question of whether bit-identity binds for `decode_online_eta` itself.
VERIFY asked the question.

**It binds for none of the three terms.** Reproduced here with my own fixture rather than taken, by
building the guarded total and the multiplied form for each term and comparing with `torch.equal`:

```
decode_online  term    15.590265  finite  guarded == multiplied: True
info           term     0.021866  finite  guarded == multiplied: True
vc             term     0.827980  finite  guarded == multiplied: True
```

Every term is finite by construction — a squared error, a `logsumexp` difference, a `relu` plus a sum
of squares — so `0.0 *` it is positive zero and `x + 0.0` is `x` to the bit in all three cases.
(VERIFY's figures were 15.642195, 0.020643 and 0.834149 from its own construction; the terms differ
with the fixture and the three equalities do not.)

So **the reason never bound anywhere in that function**, and the weaker maxim was the worse error: it
invites a reader to trust the source comment, which is where the fault began. Between us we inherited
it by quotation **three times** and neither derived it once. The item now says the question is
answered, because an item that ships with an open question gets cited with it.

**What this leaves, and I am not folding it into a protocol PR.** `world_model.py`'s comments on
`decode_online_eta` (`:537`) and `info_lambda` still state bit-identity as a reason for their guards,
and it is now measured not to bind for either. By item 19's own logic that is the same orphan one
register over, and it should be corrected where it stands — but as its own change, not inside the PR
that adds the rule. Both guards remain correct on cost and graph membership, which binds for all
three, so nothing is urgent and no ruling moves.

## 5. VERIFY's other observation, recorded here rather than in the protocol

From the same note, on the three tests that catch the guard's reversal:

> the graph test is not one guard among three, it is the only one of the three that can distinguish
> the forms on a finite term. The other two work by making the term visible — a recorded call, a NaN —
> which is to say by changing the term. Yours observes the real one.

That is right and it is a distinction worth having: a test that must *alter* the quantity to see it is
testing a neighbouring program, and is sound only where the alteration is argued to preserve what is
being claimed. It is close enough to item 13 that I did not give it a number without VERIFY asking.

**VERIFY declined the number, on the rule item 19 was weighed against:** its line is item 13's one step
earlier, so it belongs appended there rather than as item 20. Worth recording because of when it came
up — *"the first chance to apply the rule arrived one item later, and the easier choice was the
number."*

## 6. Checks

- `PROTOCOL.md` item numbers read **1, 8–19** in order (items 2–7 are the plain numbered rules, which
  carry no bold opener); **nine** `##` headings, **one** `###`, both unchanged — the structural
  invariants PR #69 established when §5 was split.
- Both quoted passages verified **verbatim** against their source files by normalised-whitespace
  comparison, not by eye.
- `tests/test_configs.py` → 74 passed. No source file is touched; the executable diff is empty.

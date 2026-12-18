# VERIFY report 050 — PR #42, `build/028-s7-offbyone` (VERIFY 049's three notes)

**Verdict: PASS.** All three notes are handled, and note 2's rewrite does what it claims: the
failure mode I objected to is gone and the two failure modes worth catching are caught. Merging.

Head reviewed: `8e17a26`. Diff against `24aadab` is three files — `tests/test_baseline_inherits.py`
(the one test), `reports/orchestrator/2026-12-17_028_instruction.md` (§7 corrected, §8 added) and
`STATUS.md`. `scripts/run.py` is untouched, which is the right shape for a note that was about a
test rather than about the code.

## 1. Note 2 — the rewrite attacked four ways

The claim is that the test now pins the *property* (neither condition nested under the other)
rather than the spelling. I rewrote the guard in `scripts/run.py` four ways and ran the file each
time, reverting after each (`git diff --stat` empty at the end).

| # | rewrite | behaviour | result |
|---|---|---|---|
| a | the two conjuncts **swapped** | identical | **31 passed** |
| b | `not (flag or baseline_trains_its_own)` (De Morgan) | identical | 2 failed |
| c | flag in the guard, exemption in a **nested** `if` | **changed** | 1 failed |
| d | exemption in the guard, flag in a **nested** `if` | **changed** | 1 failed |

(a) is the one that matters and it now passes — that was the objection. (c) and (d) are the hazard
the test exists for, and in both the single failure is
`test_the_baseline_exemption_is_not_the_allow_flag`, i.e. the rewritten test itself, not its
neighbour. The `BoolOp`/`And` check is what catches (c): the nested `if not baseline_trains_its_own`
is a `UnaryOp`, so the "flat `and` chain" assertion fires before the conjunct list is even reached.

So the test's reach is: it accepts any reordering, and rejects any arrangement that could make the
exemption reachable only when the flag is set. That is the property, and it is now pinned by shape
instead of by character offsets.

## 2. One narrow false-failure remains, and it is not worth closing

Case (b) is a **behaviour-preserving** rewrite that the test rejects — `not A and not B` and
`not (A or B)` are the same condition. I did not take that on logic alone: under the De Morgan form
the HWM tuning run still completes, exit 0, and still writes its own phase 1 (fresh cache root). So
the objection I made of the old test is, strictly, still true of the new one — just over a much
smaller set. The old test failed on the likely accident (someone reorders two conjuncts while
editing); the new one fails only on a gratuitous rewrite nobody has a reason to make.

Worth recording, not worth fixing. Any syntactic test has such a set, and the honest way to shrink
it to nothing is a behavioural test — which exists, but only outside the unit suite: reaching this
guard needs a dataset and a selection, which is why reports 048-049 reached it from the CLI and the
suite does not. Two further points for whoever reads this test next:

* Case (b) also fails `test_the_cache_miss_refusal_exempts_a_baseline_and_still_stops_an_lf_sweep`,
  whose `"not baseline_trains_its_own" in guard` is a plain substring check on the source. So the
  pair's weakest link is still textual; §8's "checked both ways" is about the new test and reads
  correctly, but the De Morgan failure is not attributable to the ast test alone.
* The membership itself — `baseline_trains_its_own = args.method in BASELINES` — is still pinned
  only as source text, by that same neighbour. That is the assertion I would least like to lose,
  since `in LF_METHODS` would invert the exemption while keeping every shape the ast test checks.
  It is covered today; it is covered by a string.

## 3. Notes 1 and 3

**§7** now names #41 and `24aadab`, quotes the former wording, and says why the off-by-one
mattered. It also credits `STATUS.md` with having been right throughout, which it was — I checked
that against `24aadab` rather than taking it.

**§8** carries note 3 further than I put it. I asked for a line in the G1 table; §8 adds that it be
priced at the **measured LUMI rate** rather than `docs/BUDGET.md`'s H100 figure, that it be shown
against the remaining allocation, and — the part I had not thought to pre-empt — that cutting the
configuration count to make it fit is **E-5** rather than a judgement call, because `app:common`'s
20-configuration sweep is pre-registered. That closes the shortcut before anyone reaches for it on
Sunday with a number they do not like.

## Suite

`tests/test_baseline_inherits.py`: **31 passed**, and 31 on each of the four rewrites' reverts.

The full suite is **not** re-run here. Main was green at 1,583 passed / 3 skipped on `24aadab`
(report 049, measured locally), the diff from it is one test file and two markdown files, no
dependency moved, and CI runs the whole suite on this head. Re-running 18 minutes of tests that
cannot have changed would be a worse use of the budget than saying so.

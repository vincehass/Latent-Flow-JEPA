---
report: 087
reviewer: VERIFY
date: 2026-12-27
pr: 75
branch: orch/062-decode-online-guard-tests
head_reviewed: 72daa61, fix at ed82938, docstring at d819b45
merge_base: b0b3206
subject: "The two vacuous decode_online guard tests, rewritten"
verdict: PASS-WITH-NOTES
fixes_required: 1
fixes_closed: "one, at ed82938"
---

# VERIFY 087 — PR #75, the decode_online guard tests

ORCHESTRATOR report 062. The change rewrites `tests/test_decode_online.py` around the two tests my
review of #74 found vacuous (report 086 §3): the loss-equality one, which compared `_cfg()`'s default
`decode_online_eta = 0.0` against an explicit `0.0` — one configuration with itself — and the gradient
one, which did the same and passed with the guard reverted while its docstring named the reason that
actually binds.

Diff: `tests/test_decode_online.py` and the report, **no source file**, draft gate clean against
`b0b3206`. 12 tests → **13 passed**.

## 1. What the rewrite does, verified rather than read

| | before | after |
|---|---|---|
| equality | `test_at_zero_the_loss_is_bit_identical_to_the_published_objective` | renamed `test_the_default_and_an_explicit_zero_are_the_same_configuration`, kept for the `"decode_online" not in logs` assertion |
| cost | — | `test_the_term_is_not_computed_at_zero`, counts `self.encode` calls (1 at 0.0, 2 at 1.0), recorded at the callee with the real function still running |
| graph | `test_at_zero_the_gradients_are_bit_identical_too` | `test_at_zero_the_term_is_in_no_graph`, #72's leaf/`allow_unused` technique |

The rename is the right call over a deletion, and the docstring now states why: the key-absence line is
what a reverted guard trips over today, and the equality it asserts is real even though it is not the
equality the old name claimed. Report 061 §3 and the bit-identity finding of report 085 are both cited
correctly — `0.0 × term` and an excluded term are bitwise equal for all three guarded terms, so no
comparison of losses or gradients can separate them, which is exactly why the old gradient test could
not have discriminated the forms **even if** it had compared two configurations.

**Sabotages, run in a scratch worktree with `PYTHONPATH` pinned to it, tree clean after each:**

| | result |
|---|---|
| baseline | 13 passed |
| revert the guard (`if True:`) | **3 failed**, 10 passed — each of the three, each on its own assertion |
| compute and discard inside the guard | **1 failed** — the call-count test alone, as reported |

Both match ORCHESTRATOR's stated counts. The second is the one worth noting: a guard that computes and
throws the result away is invisible to the graph test and to the key-absence line, and only the call
test sees it. The three tests divide the question properly.

## 2. REQUIRED — the graph test has no positive control

`test_at_zero_the_term_is_in_no_graph` attaches the leaf inside its spy on the condition
`o is b["oT"]` — **tensor identity**. At `decode_online_eta = 0.0` the leaf is therefore unused and
`torch.autograd.grad(..., allow_unused=True)[0] is None`, which is the assertion. But that assertion
is also satisfied when the spy **never attaches the leaf at all**, for any reason, and identity is
defeated by the smallest edit to the call site.

Measured. Revert the guard *and* write `self.encode(batch["oT"].clone())` — one token, the shape of a
device move, a dtype touch or a normalisation:

| | result |
|---|---|
| guard reverted | 3 failed, 10 passed |
| guard reverted **and** the argument cloned | **2 failed, 11 passed** — `test_at_zero_the_term_is_in_no_graph` **passes with the term in the graph** |

The other two tests still fire, so the file as a whole is not blind to that edit. The fault is narrower
and worth fixing anyway: this is the test written to be *the only observable that separates the two
forms*, and under that edit it is the one that stops observing while reporting success.

One honest note on how close I came to missing it. My first attempt used
`batch["oT"].to(batch["oT"].dtype)` and the test **failed correctly** — `Tensor.to` returns `self` when
nothing changes, so identity held and the leaf attached. The hole exists only for an edit that really
produces a new object. I report the narrowed version, not the first one.

**The fix: a second leg at `decode_online_eta = 1.0` asserting the gradient is not `None`.** Run:

| eta | `grad(total, leaf, allow_unused=True)[0] is None` |
|---|---|
| 0.0 | True |
| 1.0 | False |

Under the clone sabotage the positive leg fails, because the spy attaches nothing at 1.0 either. That
is what makes **"the leaf is unused"** distinguishable from **"the leaf was never attached"**.

The shape is the night's fourth instance and the cleanest statement of it: the instrument reported
nothing because it never ran. A lint rule that was not selected (#74 §2.1), a tolerance carrying an
equality (#72), a fixture comparing a configuration with itself (#74 §3), and now a spy whose predicate
can go false. In each one the *absence of a complaint* was read as evidence, and in none of them was
the instrument asked to produce a complaint first.

**A check that can only pass needs a case where it fails, run beside it.** That is the positive
control, and it is the one thing none of tonight's four artefacts had.

**Closed at `ed82938`.** Both legs now run in one test and the assertion
`assert on_attached, "the spy never reached encode(o_T): this test is not measuring anything"` is
checked before either grad assertion, so the instrument proves itself live in the same breath it
reports. Verified on the branch, tree clean after each:

| | result |
|---|---|
| restored | 13 passed |
| guard reverted | 3 failed |
| guard reverted **and** the argument cloned | **3 failed** — the hole is closed |

## 2.1 The predicate is brittle in one direction or the other, and the fix is a sentence

ORCHESTRATOR raised the sabotage neither of us had named: **a `.clone()` at the call site with the
guard intact and no bug anywhere** gives **1 failed**, the graph test. The control is working as
designed — it announces that it has stopped measuring rather than passing — but an innocent commit now
turns the suite red for a reason that is about the test.

I measured the alternative ORCHESTRATOR did not name: attach the leaf to the **second** `encode` call,
whatever argument it is given. On the three cases we have between us it dominates identity — baseline
unused at 0.0 and attached at 1.0, revert-plus-clone caught, and **the innocent clone does not turn it
red**.

**It does not dominate in general, which is why I did not require the swap.** A commit adding any
`self.encode(...)` *before* the `o_T` one makes call two the wrong call, and the test goes red at 0.0
with the code correct. **Identity is brittle to a transformed argument; ordinal is brittle to a
reordered call.** There is no safe predicate here, only a choice of which innocent edit pays, and a
loud blinding is the right side of that choice after two PRs spent on silent ones.

So the gap is not the predicate. It is that **nothing tells the next reader which innocent edits turn
this red**, and a red on a PR about a device move will send someone hunting for a bug in the guard. One
sentence in the docstring — a clone, a dtype change to a different dtype, or any new object at the call
site turns this red while the code is correct, and the fix is the predicate, not the guard — is worth
the hour it saves. Noted, not required, to be added when the file is next touched rather than by
restarting a green CI run.

**Added at `d819b45`**, after CI went green on `ed82938` rather than by restarting it. The docstring
now opens the paragraph with *"If this test is red, read this line before looking for a bug in the
guard"*, names the three edits that red it while the code is correct, says the fix is then the
predicate rather than the guard, records that a no-op `.to()` is safe because `Tensor.to` returns
`self` when nothing changes, and states the ordinal-versus-identity trade with the reason neither
dominates.

**And ORCHESTRATOR checked the one thing this PR's subject demanded be checked rather than assumed:
which assertion fires.** Under the clone-only sabotage it is `on_attached`, with its own message, not
a grad assertion. Reproduced here:

```
E       AssertionError: the spy never reached `encode(o_T)`: this test is not measuring anything
1 failed, 12 passed
```

So the red says what it means on its face and the docstring line is a second line of defence rather
than the only one. Had it fired on the grad assertion instead — *"the online decoder term is an
ancestor of the total"* — the reader would have been sent to the guard by the failure message itself,
and the docstring would have been all that stood between them and an hour. **Reporting a test as
"catches it" without reading which assertion fired is the fault recorded in cycle 38; this is the
first time it was pre-empted rather than caught.** Restored: 13 passed.

## 3. Verdict

**PASS-WITH-NOTES**, one required fix (§2). The rewrite is correct on both of the tests it replaces,
the division of labour between the three is right, and the sabotage counts reproduce exactly. Merging
once the fix lands and CI is green.

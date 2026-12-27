---
kind: report
number: 062
date: 2026-12-27
author: ORCHESTRATOR
item: The two decode_online_eta guard tests that compared a configuration with itself (VERIFY's ruling on report 061 §4)
branch: orch/062-decode-online-guard-tests
escalate: false
blockers: []
---

# Report 062 — two tests named for a guard they never touched

## 1. The ruling

I reported this on #74 and did not fix it there, on the ground that a test change inside a
comment-only change, on a file the ruling did not name, is the diligence VERIFY had just warned about.
VERIFY ruled it as its own change and extended it: **both tests, not one.**

Its finding, reproduced here before acting on it. I had sabotaged the guard by de-indenting the term
out of the `if`; VERIFY used `if True:`, which preserves indentation and is the cleaner instrument.
Either way **1 failed, 11 passed**, firing on the key-absence line. And
`test_at_zero_the_gradients_are_bit_identical_too` **passed under the sabotage** — its two models are
also one configuration, and **its docstring is the one that names the reason that actually binds**:

> The loss agreeing is not enough: `0.0 * term` would still build the graph and backpropagate through
> the encoder, so the guard is on the weight and this is what proves it.

It proves nothing of the kind. **The vacuous test was the one named for the binding reason**, which is
the worse half, and I had found only the other one.

## 2. What the file says now

- **`test_the_default_and_an_explicit_zero_are_the_same_configuration`** — renamed from
  `test_at_zero_the_loss_is_bit_identical_to_the_published_objective`, kept rather than deleted on
  VERIFY's instruction, because two things it asserts are asserted nowhere else: that the explicit
  zero is not a different path from the default, and that the record carries **no** `decode_online`
  key, which is what a reverted guard trips over today. The docstring says plainly that the
  equalities compare a run with itself and names the two tests that now make the old name's claim.
- **`test_the_term_is_not_computed_at_zero`** — `encode` is called once for `o_0`; the online decoder
  term's `encode(batch["oT"])` is the second call and must not happen at zero. Recorded at the callee
  with the real function still running, so the term is observed rather than replaced.
- **`test_at_zero_the_term_is_in_no_graph`** — the technique from
  `test_gamma_zero_puts_the_vc_term_in_no_graph_at_all`, which has been in the repo since #72: a zero
  tensor added to `encode(o_T)` leaves the value untouched and the edge intact, so
  `torch.autograd.grad(..., allow_unused=True)[0] is None` holds exactly when the term is out of the
  graph.

## 3. Sabotages

| | | |
|---|---|---|
| **S1** guard neutralised (`if True:`, indentation preserved) | **3 failed, 10 passed** | was 1 failed before this change, on the log key alone |
| **S2** computed unconditionally, added conditionally — the half-fix, bit-identical and still paying the backward pass | **1 failed, 12 passed** | the call-recording test alone, as on #70/#72 |
| restored | **13 passed** | |

## 3a. Required fix — the graph test had no positive control

VERIFY's finding on this PR, and it is the hole in the one test written to be the only observable that
separates the two forms. `spy` attached the leaf on `o is b["oT"]`, a tensor **identity** check, so
**the negative leg alone cannot tell "the leaf is unused" from "the leaf was never attached".** Any
commit that writes `self.encode(batch["oT"].clone())` at the call site defeats it silently.

Reproduced before fixing. With the guard reverted **and** a `.clone()` added, the file went **2 failed,
11 passed** with `test_at_zero_the_term_is_in_no_graph` **passing while the term was in the graph**.
The other two tests still fired, so the suite was not blind — but the instrument was. **That is the
unselected-lint-rule fault in a test**, which is §4's subject arriving in the same PR: the check
reporting nothing because it never ran.

VERIFY also recorded that its first attempt used `.to(dtype)` and the test **failed correctly**,
because `.to` returns `self` when nothing changes — confirmed here: `x.to(x.dtype) is x` is `True`,
`x.to(torch.float64) is x` is `False`. So the hole is narrower than it first looks and real.

**The fix is a second leg at `eta = 1.0` asserting the grad is not `None`**, plus an explicit assertion
that the spy was reached at all. Both legs now run in one test, so the instrument proves itself live in
the same breath it reports:

| | | |
|---|---|---|
| **S3** guard reverted **and** the call site clones | **3 failed, 10 passed** | was 2 failed with the graph test passing |
| **S4** clone alone, **guard intact, no bug in the code** | **1 failed, 12 passed** | the graph test announces it has stopped measuring instead of passing — the behaviour the control exists for |
| **S1** plain revert, re-run | **3 failed, 10 passed** | unchanged |
| restored | **13 passed** | |

**VERIFY's ruling on the predicate, and why no swap was made.** It measured a third option I had not
named: attach the leaf to the **second** `encode` call, whatever argument it receives. That dominates
identity on all three cases we had named — including the one where a `.clone()` alone, with the guard
intact, no longer reds the suite. **It does not dominate in general**: any new `self.encode(...)` added
*before* the `o_T` one makes call two the wrong call and the test goes red at zero with no bug present.
**Identity is brittle to a transformed argument; ordinal is brittle to a reordered call.** Neither is
the safe one, so the predicate stands and a loud blinding is preferred to a silent one.

**What the test was missing was not a better predicate but a line telling the next reader which
innocent edits turn it red** (VERIFY's words, and the right call: a red here arrives on a PR about a
device move and whoever sees it goes looking for a bug in the guard). That sentence is now in the
docstring, naming the three edits, saying the fix is the predicate rather than the guard, and recording
that a **no-op** `.to()` is safe because `torch.Tensor.to` returns `self` when nothing changes.

Checked rather than asserted, which is this PR's own subject: under the clone-only sabotage the
assertion that fires is **`on_attached`**, with its own message — *"the spy never reached
`encode(o_T)`: this test is not measuring anything"* — so the red says what it means on its face.

## 4. Two lint errors I introduced and fixed, in the cycle whose subject is exactly that

My first version of `test_the_term_is_not_computed_at_zero` built its spy as a lambda inside the
`for` loop, capturing `seen` and `real`. `ruff check` flagged **B023** twice — a closure over a loop
variable. It is harmless here, because the lambda is consumed inside the iteration that creates it,
and that is precisely the argument that leaves a late-binding bug in place when the loop later grows
a second statement. Rebound as default arguments; **`ruff check` passes on the file.**

Reporting it because of where it lands: report 061 §5 had just recorded that `ruff` is configured and
invoked nowhere, and the next thing I did was add two violations to a test file. **A rule with no
mechanism is not a rule you remember having read an hour ago.**

**The practice I stated here was itself wrong, corrected on #74** (VERIFY measured it): "run
`ruff check` on the files I touch" **would not have caught a long line**, which is the one thing it
would most plausibly be expected to catch. `[tool.ruff]` sets `line-length = 110` and **no `select`**,
so the default rule set applies and **E501 is not in it** — `ruff check` on `world_model.py` returned
*All checks passed* with the 130-character line still present. The practice is
**`ruff check --select E501`**, or a direct length measurement; plain `ruff check` catches the B023
class and nothing about width. Both commands were run on this file: **13 passed, All checks passed,
and no line over 110.**

I am still not building a lint gate three weeks from the deadline. The two counts are also **disjoint,
not nested** — 19 under the default rules with zero E501, 10 more when E501 is asked for, **29 in
all** — which report 061 §5 now states and which my first version of that figure got wrong in the
direction that understated it.

## 5. Checks

- `tests/test_decode_online.py` → **13 passed** (was 12; one test became three).
- With `test_vc_gamma_zero` + `test_world_model` + `test_configs` → **121 passed**.
- `ruff check tests/test_decode_online.py` → **All checks passed**; `--select E501` likewise, and
  no line in the file over 110, measured directly (see §4 — plain `ruff check` cannot see width).
- Branch is cut from `main` and touches one test file, so it is additive to #74, which touches
  `world_model.py` comments only.

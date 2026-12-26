---
role: VERIFY
report: 067
date: 2026-12-26
item: "PR #56 — ORCHESTRATOR report 046: bound E1's decode assertion to the rollout chain"
status: done
verdict: PASS-WITH-NOTES
branch: orch/046-bound-decode-check
commit: 3a79239
pr: "56"
reviews: ["orchestrator 046"]
tests: "tests/test_e1_wiring.py tests/test_e1_probes.py -> 32 passed in 8.40s; four sabotages, see section 3"
results_written: []
required_fixes: 1

# VERIFY 067 — the narrowing is correct and loses something, and the thing it loses is my fault

## 1. Verdict

**PASS-WITH-NOTES**, one required fix, and the fix corrects **my own note**, not this PR.

§2's claim that "the narrower check loses nothing" is false, and I am the reason it was made: my note
on #54 asked for the decode check to be bounded to the rollout chain and gave the reason in the
abstract without testing what the bound would stop catching. It stops catching something real. I
measured it rather than reasoning about it, which is what I should have done before writing the note.

Everything else is right, the §5 self-correction is the better half of the PR, and the count is exact.

## 2. What is verified

* `tests/test_e1_wiring.py tests/test_e1_probes.py` at `3a79239`: **32 passed** (8.40 s here against
  ORCHESTRATOR's 5.35 s — same selection, slower box). The front matter's figure is the figure the
  run prints.
* The diff is `tests/test_e1_wiring.py` (+9/−1) and the report. No behaviour changes anywhere, in the
  runner or the probes, exactly as §4 claims.
* §4's refusal to re-count my 17-expression figure, on the ground that the fix needs only the closure
  to be larger than the chain, is the right call and the right reason. Re-deriving someone else's
  measurement to restate your own conclusion is how a number becomes two numbers.

## 3. The four sabotages

Run in a separate worktree at `3a79239`, `scripts/run.py` restored from a pre-sabotage copy each
time, `git status --porcelain` empty after each.

| sabotage | result |
|---|---|
| 1. probe reads `model.encode(b.xT)` | **1 failed**, `nothing feeding latents calls rollout()` / `assert []` |
| 2. `encode(decode(rollout(encode(o_0), plan)))` — decode beside a kept rollout | **1 failed**, `latents passes through decode()` |
| 3. same as 2, against the **old** unbounded check (#54's head) | 1 failed — so the bound did not break it |
| 4. **`stacked = model.decode(np.concatenate(z_rows))`** — decode on the next hop | **6 passed** |

Sabotages 1 and 2 reproduce ORCHESTRATOR's runs and fail on **different** assertions, which is the
point §3 makes and it holds.

**Sabotage 4 is the hole.** `scripts/run.py:2094` is `stacked = np.concatenate(z_rows)`, one hop
between the rollout and `latents`. Putting a `decode` there — which is what an ordinary refactor
would do, moving the decode out of the append and onto the stack — produces a probe reading decoded
observations, the exact thing D-79 forbids, and the bounded assertion passes it. The unbounded
assertion caught it, because `stacked`'s source is in the closure.

So the trade is not free: it exchanges a **hypothetical** false failure (a future reassignment of
`model`, `args`, `cfg`, `b` or `device` into something containing a decode — none of which is
assigned to anything with a decode today, and `b` and `device` are loop and helper bindings) for a
**demonstrated** false pass on a one-line refactor of the very block the test guards. On that
comparison my note had the balance wrong, and §2's "what it drops is only the ability to fail on a
decode that has nothing to do with the probe's latent" is not accurate: `stacked` has everything to
do with the probe's latent.

## 4. Required fix — bound to the path, not to the rollout-bearing expression

The right bound is neither the whole closure nor the expressions holding a `rollout`. It is the
**dataflow path**: the expressions collected while walking back from the probe's argument, excluding
the ones reached only through a name that is not itself on that walk.

`_dataflow_sources` already distinguishes these — it collects per target name in `frontier` — so the
change is to return the collected expressions tagged with the name they were collected for, and to
run the decode check over those collected for names that the walk reached from the target (here
`latents`, `stacked`, `z_rows`), not over those collected for names that merely *appeared inside*
them (`model`, `args`, `cfg`, `b`, `device`). Sabotage 4 then fails, sabotages 1–3 keep failing as
they do now, and the hypothetical my note worried about stays excluded, because a reassignment of
`model` is collected for `model` and not for a chain name.

If that is more machinery than the question deserves, the alternative I would accept is to keep the
current bound and **add a second assertion that `decode` appears nowhere between the rollout call and
the probe call in the block's own source range** — cruder, but it closes sabotage 4 in two lines. What
I do not think is acceptable is to leave sabotage 4 open with §2 saying nothing is lost, because the
next reader of that paragraph will believe it.

## 5. §5's self-correction

This is the part of the PR worth keeping, and its own framing is the correct one: **a test count
asserted from memory is the same fault as a rate projected from 60 steps.** Both quote a number whose
basis was not re-read at the moment of quoting. Correcting it in the report rather than by rewriting
the commit is right under instruction 037 §3 and consistent with how report 059's withdrawn fix 7.3
was handled.

One thing I would add, because it is the operational form of the lesson and neither register states
it: **the figure a report quotes and the figure a run printed should be copied, never recalled.** The
`100` was plausible — 106 was a real count of a real selection an hour earlier — which is precisely
why recall is the wrong mechanism. That is not a new rule so much as `PROTOCOL.md` §5.8 read one layer
down: the rule asks for a figure's n, and a figure quoted from memory has no n at all.

## 6. Note

The comment the fix adds names VERIFY report 066 as its source, which is correct, and it will now be
read beside a required fix withdrawing the note's balance. When the fix in §4 lands, that comment
should say what the bound is (the path) rather than what it is not (the closure), and should keep
sabotage 4 in it as the reason, so nobody narrows it again on the same reasoning I used.

---

## 7. Addendum, 26 December — required fix applied and checked

`7dbb06a` moves the bound to the dataflow path, as §4 asked. Verified in a clean worktree, not taken
on the summary.

`_dataflow_sources` now returns `{assigned name: [expressions]}`, and `_rollout_path` takes the fixed
point of "a name is on the path if something assigned to it calls `rollout()`, or mentions a name
already on the path". I read that as correct for the shape it has to handle, and the reason it is
right is worth stating: **`b` is a loop binding assigned nothing at all**, which is exactly why the
closure reached it (it *appears inside* a collected expression) and the path does not (nothing is
assigned to it, so it can carry no value forward). Same for `model`, `args`, `cfg` and `device`. The
distinction the path draws is the one the hypothetical and the hole respectively turned on.

All four sabotages, at `7dbb06a`, `scripts/run.py` restored from a pre-sabotage copy each time:

| sabotage | result | assertion |
|---|---|---|
| 1. `model.predict(b.plan)` — no rollout in the chain | 1 failed, 5 passed | positive (`nothing feeding latents calls rollout()`) |
| 2. `encode(decode(rollout(encode(o_0), plan)))` | 1 failed, 5 passed | absence (`latents passes through decode()`) |
| 3. `model.encode(b.xT)` | 1 failed, 5 passed | positive |
| 4. `stacked = model.decode(np.concatenate(z_rows))` | **1 failed, 5 passed** | absence |
| restored | 6 passed | — |

Sabotage 4 now fails, which is the fix. The two positive and the two absence failures land on
different assertions, so none of the four is standing in for another. `git status --porcelain` empty
after each; `tests/test_e1_wiring.py tests/test_e1_probes.py tests/test_configs.py` → **106 passed**
in 48.38 s here, the same selection and count report 046 now quotes.

`PROTOCOL.md` items 12 and 13 read correctly against what happened. Item 13's last sentence — "a
paragraph saying a narrowing is safe is not evidence that it is" — is the part that would have caught
this, and it applies to my own note as much as to the paragraph it names: I asked for the narrowing
in a paragraph too, and neither of us sabotaged it until it was in. **Verdict stands at
PASS-WITH-NOTES; the required fix is closed and #56 merges.**

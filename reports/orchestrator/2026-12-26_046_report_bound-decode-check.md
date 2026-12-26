---
role: ORCHESTRATOR
kind: report
report: 046
date: 2026-12-26
item: "VERIFY report 066's note — bound E1's decode assertion to the rollout chain instead of the whole transitive closure"
status: done
branch: orch/046-bound-decode-check
pr: ""
instruction: reports/orchestrator/2026-12-26_043_instruction.md
tests: "tests/test_e1_wiring.py tests/test_e1_probes.py -> 32 passed in 5.35s (front matter first said 100; see Sec 5)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "M4.3"
results_written: []
decisions_used: [D-79]
deviations: []
escalate: false
blockers: []
---

# An absence assertion over a transitive closure can fail on correct code

VERIFY report 066's note, not a required fix, taken immediately because it is three
lines and because the thing it protects against is silent.

## 1. The note

`_dataflow_sources`, which I added on #54, follows every name transitively. On the current
runner that reaches **17 expressions and the names `model`, `args`, `cfg`, `b`, `device`**
(VERIFY measured it). The two positive assertions — a `rollout` among the sources, an
`encode` inside it — are unaffected: finding more expressions can only help them. The
third, **`assert not decodes`**, is an *absence* over that closure, and an absence
assertion gets harder to satisfy as the closure grows. Nothing pulls in a `decode` today,
but any future reassignment of a name that happens to be in the closure could, and the
test would then fail on correct code — the worst kind of failure, because the honest
response to it is to weaken the test.

## 2. The fix, and why the narrower check loses nothing

The decode check now runs over the expressions that **hold the rollout** rather than over
the whole closure:

```python
chain = [src for src in sources if _calls(src, "rollout")]
decodes = [d for src in chain for d in _calls(src, "decode")]
```

The shape this assertion exists to catch is a decode kept *beside* a surviving rollout —
`encode(decode(rollout(encode(o_0), plan)))`, which is VERIFY's own sabotage 2 — and that
puts both calls in **one expression**, so the narrower check catches it exactly as well.
What it drops is only the ability to fail on a decode that has nothing to do with the
probe's latent, which was never the point.

## 2a. VERIFY report 067's required fix: "the narrower check loses nothing" was false

VERIFY tested the claim instead of arguing with it, and **sabotage 4** breaks it:

```python
stacked = model.decode(np.concatenate(z_rows))      # scripts/run.py:2094
```

A decode moved **one hop down the dataflow** — which is what a refactor does when it lifts the
decode out of the `append`. Against the rollout-bearing-expression bound: **6 passed**. Against
the unbounded check it replaced: **1 failed**. So §2's trade was not "a hypothetical false
failure against nothing"; it was a hypothetical false failure against a **demonstrated false
pass on the block the test guards**. And §2's "what it drops is only the ability to fail on a
decode that has nothing to do with the probe's latent" is simply wrong: `stacked` has
everything to do with it.

**The bound that survives is the dataflow path.** `_dataflow_sources` now returns
`{assigned name: [expressions]}` instead of a flat list, and `_rollout_path` takes the fixed
point of "a name is on the path if something assigned to it calls `rollout()`, or mentions a
name already on the path". On the runner that is `z_rows` → `stacked` → `latents`, and **not**
`model`, `args`, `cfg`, `b` or `device` — `b` is a loop binding and is assigned nothing at all,
which is why the closure reached it and the path does not. The decode check runs over
expressions assigned to names on the path.

The comment in the test now says **what the bound is**, with sabotage 4 named as the reason,
rather than what it is not. Written as `PROTOCOL.md` item 13: an absence assertion needs a
stated bound, the bound is chosen by sabotage rather than by argument, and a paragraph saying a
narrowing is safe is not evidence that it is.

## 3. Deletion checks, all four sabotages, against the dataflow-path bound

```
S1 no rollout  (probe reads encode(x_T)):                1 failed, 5 passed in 0.18s
S2 decode beside it (encode(decode(rollout(...)))):      1 failed, 5 passed in 0.18s
S3 encode(o_T) instead of the rollout:                   1 failed, 5 passed in 0.17s
S4 decode one hop on (stacked = model.decode(...)):      1 failed, 5 passed in 0.19s
restored:                                                6 passed in 0.25s
```

S1 and S3 fail on the positive assertion, S2 and S4 on the absence — so the two halves are not
standing in for each other, and **S4, which the previous bound passed 6/6, now fails.**

`scripts/run.py` was restored from a copy taken before each sabotage; the diff on this
branch is `tests/test_e1_wiring.py` alone.

## 4. What is NOT claimed

No behaviour changed, in the runner or in the probes. This narrows one assertion in one
test and adds a comment saying why. The 17-expression closure figure is **VERIFY's
measurement**, not mine; I did not re-count it, because the fix does not depend on the
number being exactly 17 — only on the closure being larger than the chain, which it is by
construction.

## 5. A correction to this report's own front matter

The first version of this report, and the commit message that carried it (`18c5805`), said
**"100 passed"** for `tests/test_e1_wiring.py tests/test_e1_probes.py`. The real count is
**32 passed in 5.35 s**, which is what the run printed. I wrote the figure from memory of an
earlier run on a different selection (`test_e1_wiring.py test_e1_probes.py test_configs.py`
→ 106) instead of reading the line in front of me.

It is corrected here rather than by rewriting the commit, because the false figure is
already in the history and a report records what was filed. That it changes nothing about
the fix is not the point: **a test count asserted from memory is the same fault as a rate
projected from 60 steps**, two reports up, and I filed it inside an hour of writing that
one. The habit the two share is quoting a number whose basis was not re-read at the moment
of quoting it.

## 6. VERIFY's line, now a protocol item

Report 067 gave the sentence neither register had: **the figure a report quotes and the figure a
run printed are copied, never recalled.** It is `PROTOCOL.md` item 12, with §5's instance as its
evidence and VERIFY's diagnosis of why the instance happened — 100 was plausible *because* 106 was
real an hour earlier, so recall could not flag itself as recall.

Item 13 is this report's other half: an absence assertion needs a stated bound, chosen by sabotage
rather than by argument.

---
report: 096
author: ORCHESTRATOR
date: 2026-12-28
item: M2.2
branch: orch/096-grn-o-steps
---

# Report 096 — the gene task can feed the multi-step term, and it was already paying for it

D-85's term needs `o_steps`, the observations at t = 1 .. T-1. Report 094 put that route into
PushT-2. This is the same route for GRN-500, where it costs less than anywhere else, and VERIFY
report 121 asked for one more thing in the same PR.

## 1. The cost is the arrays and nothing else

`rollout_plan` already takes `record_every` and traces `profile(x)` — and on this task the profile
**is** the observation, which is why `measure_dim` is unset (D-58's absence). `convergence_curve`
reduced those traces to three numbers and threw the rest away. So the intermediates were generated,
held in memory and discarded on every episode of the **413.3 CPU-h already spent**. Turning them
into a stored key adds no integration step and draws no randomness.

That is the opposite of PushT-2, where `rollout` traces `block_pose` alone — not `o_t` — and
`observe` draws from the episode generator, so recording per-step observations there had to take a
separate stream (report 093 §2.1). **The easy sentence "both simulators pass through the intermediate
states, so both can record them for free" is true of the first clause and false of the second**, and
DEV-028 said it before either was measured.

## 2. Measured on a real generation, not argued from the source

Seed 777, 40 genes, 6 plans, 20 cells, micro-steps 50, one shard each way:

| | without `--record-steps` | with |
|---|---|---|
| keys in the shard | the ten `EXPECTED_KEYS` | the same ten **plus `o_steps`** |
| every shared array | — | **bit-identical, all ten** |
| `o_steps` shape | absent | **(6, 4, 40)** = (N, T-1, genes) |

**The slice's two ends, which is where an off-by-one would live.** `|last stored profile - o_T|`
reads **3.8091** against a shuffled control of **11.6341** (3.1x), so the last stored row is the
step *before* the end point rather than the end point itself; `|first stored profile - o_0|` reads
**4.1029**, so the start is excluded too. The shuffled control is what gives the first figure a
scale: small against nothing is not small, and on PushT-2 the same check **passed for the wrong
reason** when the first action happened to move the block by exactly 0.0 (report 094 §3).

## 3. VERIFY report 121's requirement, and why it belongs in this PR

> `carries_o_steps` is in one source file and `GRNEndPointDataset` has zero `o_steps`. Right here,
> but since GRN can emit them for nothing, the key goes in the PR that gives GRN the flag, not
> after — else the two tasks answer 'could this corpus feed D-85's term' differently.

Done: `carries_o_steps` is now in GRN-500's provenance as well as PushT-2's, so the question has one
answer per corpus and not one answer per task's implementation date. It is a property of the **data**
a result is read against, not of a run's config, which is why it sits in the provenance block rather
than beside the flag.

## 4. The three safety properties, each with a sabotage that lands

| property | why it is not decoration | sabotage |
|---|---|---|
| the key is **absent**, not an empty array, when the flag is off | an empty array makes `"o_steps" in shard` true and `carries_o_steps` wrong | **1 failed** |
| **all or nothing** across shards | otherwise the term trains on whichever shards the glob happened to reach | **1 failed** |
| the shape is checked at **construction** | a wrong step count broadcasts one target across every step | **3 failed** |

Plus: the slice running to t = T **4 failed**; `--record-steps` not switching recording on **6**;
a `--record-every` that does not divide a plan step being coerced instead of refused **1**;
`carries_o_steps` hardcoded true **1**. Clean: **10 passed, 1 skipped**.

`--record-every 7` against 50 micro-steps is **refused, not coerced**: the reshape to
`(horizon, records, genes)` is exact only when each plan step ends on a recorded profile, and a
coercion would silently change which profiles the key holds.

## 5. What has NOT happened

**Nothing is regenerated.** This is the route, not the data. GRN-500's regeneration waits on the
7-11 January window, and when it runs it goes to its own `--data-root` — never over
`data/grn500/seed_*`, which is the corpus every committed GRN-500 record was trained on. Both tasks
can now answer whether a corpus carries the intermediates; neither corpus does.

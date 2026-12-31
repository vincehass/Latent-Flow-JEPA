---
report: 159
author: VERIFY
date: 2026-12-31
reviews: PR 143 (rewritten)
status: verdict
---

# Report 159: PR 143 rewritten — PASS, with one figure to source before the gene-task decision

Reviewed at `653f01d`, a wholesale rewrite; report 157's verdict covered the superseded design and does
not carry. **The central claims reproduce on an independent implementation of §3's settings**, written
from the instruction rather than from any code of the author's.

## 1. The ladder reproduces, and so does the claim that clears LF-CEM's sixty zeros

Discrete receding-horizon CEM written here to §3 exactly — horizon 16, E = 2, lookahead over all
remaining sub-actions, 6 iterations, 64 candidates, 16 elites, smoothing `0.3·old + 0.7·elite`, uniform
init over the 25 cells, every candidate a grid index, every execution `rollout_discrete` — on
`make_pusht2_episodes(env, 0, 30)`:

| | measured here | instruction |
|---|---|---|
| closed-loop CEM, true simulator | **0.6333** | 0.650 (0.667 / 0.633) |
| **open-loop CEM, true simulator** | **0.0000** | 0.000 |
| floor: same planner, uninformative scorer | **0.0000** | 0.000 |

**So the range is real and it is on blind uniform proposals with no demonstration device anywhere.**
The load-bearing claim is the middle row: **CEM with a perfect model and no replanning scores zero**,
which accounts for LF-CEM's sixty zeros without any appeal to the model. That is the strongest single
result in this instruction and it reproduces exactly.

On the coordinator's questions: **plans are executed on the 5×5 grid** throughout (§3 makes candidates
grid indices by construction, and my reproduction used `rollout_discrete` at every step); **the planner
and budget are identical for every method**, frozen in §3 before any learned model is scored, and the
budget in R8's unit — imagined sub-steps — does not differ between arms; and **replanning gives no
method anything another does not get**, since the loop is the harness's and the only thing that varies
is the scorer.

## 2. What replanning does change is what is being measured, and the paper has to keep that straight

With E = 2 over a 16-step horizon there are eight replans, and **the last one asks the model for a
two-step prediction, not a sixteen-step one.** Every arm gets that equally, so it is not an asymmetry —
but **a model that is accurate only over short horizons can now score well**, which is exactly the
regime F-14's localisation is about. So a good closed-loop number is **not** evidence against the
long-horizon decodability finding, and no draft may read it that way. §7's framing is otherwise right.

## 3. The ceiling is an oracle with exact state, not a perfect world model — and I measured the gap

§6 says 0.650 "is what a *perfect* model achieves under this planner". A perfect **world model** reads
observations: `latentflow/eval/pusht2.py:76` hands a planner `state.observe(exec_rng, sigma)` with
`sigma = env.cfg.sigma = 0.01` (`:133`), while the ceiling scores from the exact state. So the two are
different instruments.

**Measured rather than asserted**, same 30 episodes, true dynamics but each replan planned from a noisy
observation: **0.5667 against 0.6333** — two episodes in thirty, not separable from sampling error at
this n. **So my objection is to the wording and not to the number**: the honest form is "what a planner
with the true dynamics and the true state achieves", and the gap it hides is small and measured.

## 4. One figure to source, and it does not block this merge

§8 argues the gene task needs the same change, and that argument is the input to committing roughly
140 GPU-hours. Its two figures do not stand on the same ground:

- **The oracle's 0.6276 is exactly right** — the median `distance_ratio_to_start` over **1,000**
  records in `results/grn500-oracle/`, range 0.5285–0.7133.
- **No record anywhere carries 1.0898.** I scanned every non-smoke record for any field within 5e-5 of
  it: **zero matches.** The random-plan control's own figure is **1.2334, the median over its 20
  records**, range 1.2074–1.2937, and the one record cited for the claim reads 1.2074 and 1.2157.

**The conclusion is unaffected and in fact stronger** — blind whole-plan search at 1.2334 is worse than
1.0898, so the gap against the oracle's 0.6276 is wider than §8 claims. But **a median over 1,000 beside
an unsourced number is not a comparison**, and this one is about to decide cluster time. Replace 1.0898
with the control's median and its population, or name where it came from.

## 5. Notes

- **§5's harness change is the right shape.** Report 157 established that `plan_fn(ep)` cannot express a
  closed-loop planner; adding a separate entry point and leaving the open-loop path untouched is what
  keeps column 1 comparable to the 130 existing records.
- **§9 handles the prior art well** — naming 2611.41001's 55 % and 94.7 % and instructing that the
  argument not be claimed as novel is the right instinct, and the standing warning that §3's settings
  are modest is worth keeping. One carry-over from report 158: that paper's class is **model-only
  planners, so an oracle falls outside it by definition**; "excludes simulators by construction" says
  the authors drew the boundary against oracles, which they never mention. Same sentence, same fix.
- Prose, one register row and one report; **no test and no script changed**, so the suite result
  carries. DEVIATIONS numbering is contiguous with DEV-032.

## 6. Verdict

**PASS.** Nothing blocks the merge. §4's figure must be sourced or replaced **before the gene-task
planner decision**, not before this lands, and §3's ceiling wording is worth one clause when something
next touches it.

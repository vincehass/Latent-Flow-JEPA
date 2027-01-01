# Instruction 111 — give Push-T-2 the planner the literature uses

**Supersedes this instruction's own first version**, which fixed the *proposal distribution* by seeding
it from the demonstration device. That was the right response to the evidence of 30 December and is the
wrong one now. The requester pushed back on the zeros and said to find what published pipelines do and
transfer it. **They were right, and the fix is the planner.**

## 1. What we do that nobody else does

**Our Push-T-2 protocol commits to one 16-step plan and executes it blind.** `evaluate_pusht2` calls
`plan_fn(ep)` once and runs the whole plan (`latentflow/eval/pusht2.py:326`); nothing in the repository
replans on this task. Every published pipeline replans — JEPath §3.1 (arXiv:2612.29746): *"The planner
executes the first `T_e ≤ T_h` actions, observes again and replans until the budget is spent or the goal
reached."* arXiv:2611.41001 runs model-predictive control with up to three replanning rounds throughout.

## 2. The measurements that establish it, all with the TRUE simulator and BLIND uniform proposals

| planner, true simulator scoring | success |
|---|---|
| open-loop, random best-of-128 | 0.000 |
| open-loop, random best-of-1000 | 0.000 |
| **open-loop CEM — what LF-CEM already does** | **0.000** (3 seeds, through `evaluate_pusht2`) |
| receding horizon, random scorer, no CEM | 0.020 |
| receding horizon + CEM, light settings | 0.187 |
| **receding horizon + CEM, §3's settings** | **0.650** (0.667 / 0.633) |

**Replanning is the missing ingredient, not CEM.** We already have CEM — LF-CEM is an arm with 60
records at zero — and **open-loop CEM scores 0.000 with a perfect model**, which clears those 60 zeros
completely. CEM only pays once you replan.

**The gain is the algorithm, not the budget.** The light setting spent **6,912** imagined sub-steps an
episode against best-of-1000's **16,000**, and scored 0.187 against 0.000.

## 3. The planner, fixed here on the true simulator before any learned model is scored (RULES R5)

Receding-horizon planning with discrete CEM, the form JEPath describes (per-step categorical logits
refit on the elites, de Boer et al.). **These settings are frozen and identical for every method:**

- horizon 16, **execute `E = 2`** sub-actions per replan, lookahead = all remaining sub-actions
- **6 CEM iterations**, **64 candidates**, **16 elites**, smoothing `0.3·old + 0.7·elite-empirical`
- proposals initialised **uniform** over the 25-cell grid — **no demonstration device anywhere**
- every candidate quantised to grid indices by construction, executed with `rollout_discrete`

## 4. The ladder, measured under exactly those settings

- **Floor — scorer carrying no information** (same planner, candidate chosen at random): **0.000**
  at both eval seeds, 30 episodes each.
- **Ceiling — the true simulator as scorer**: **0.650** (0.667 at eval seed 0, 0.633 at eval seed 1).

**So the measurement has 65 points of range, on blind proposals.** The superseded design had 2 to 38
and required near-expert proposals, which forced the caveat that we were only ordering near-expert
plans. **That caveat is now gone: with uniform proposals this is planning.**

## 5. What BUILD runs

Train the six variants **once** and score each under **both** planners:

1. **The old open-loop column**, exactly as today. Expected 0.000 throughout. **It is reported, not
   dropped** (RULES R7) — it is the evidence that the new protocol was needed.
2. **The new closed-loop column** under §3's frozen settings, with the arm's own world model as the
   scorer, plus the floor and ceiling above as reference rows.

**One harness change is required and it is the only code in this instruction.** `evaluate_pusht2`'s
`plan_fn(ep) -> (horizon, n_pushers)` contract **cannot express a closed-loop planner** — it asks for a
whole plan up front. Add a closed-loop entry point that takes `act_fn(state, goal, remaining)` and
drives the replanning loop, leaving the existing open-loop path untouched so column 1 is unaffected.

**Cost is small and must not be estimated from the oracle's.** The ceiling is expensive because the
*true simulator* rolls out 27,648 times an episode. A learned model's rollouts are **latent and
batched**: 64 candidates are one batched forward, so an episode is ~48 batched forwards of at most
64 × 16 steps. Measure it on the first arm and report it (RULES R8) rather than projecting.

## 6. Pass rule, fixed before any model is scored (D-89, RULES R6)

- **A model ranks usefully** only if its closed-loop success exceeds the **floor at every seed**,
  paired on episode, with differences and intervals reported and no magnitude threshold.
- **A model beats a baseline** only if it exceeds it **at every seed**, paired on episode.
- **Ranking usefully is not eligibility**: D-53(b), D-56 and D-64 are untouched.
- **The ceiling is a bound, not a target**; 0.650 is what a *perfect* model achieves under this planner.

## 7. What each outcome means, written before the run

- **Every arm at 0.000 again:** the predictors carry no usable information for control, and the paper's
  claim is the evaluation result plus the diagnosis — now much better evidenced, because the task is
  demonstrably solvable at 0.650 under the same planner.
- **Arms above the floor, ours above the baselines:** the predicted advantage, on a protocol the
  literature recognises and with blind proposals.
- **Baselines above ours:** the diagnosis is wrong in its ordering, and that goes in the paper.

**Stated explicitly because it is the easiest thing to forget: no learned model has yet been run under
this planner.** 0.650 is the perfect-model figure. **It does not show that ours, or any baseline, rises
above zero**, and no draft may imply that it does.

## 8. Scope note for GRN-500, to settle before the LUMI runs are written

The same lesson probably applies there and **the evidence is already in our own records**: the greedy
oracle decides **gene by gene, re-deciding at each step** (501 candidates per step, ~500 rollouts an
episode) and reaches **0.6276**, while blind search over whole plans reaches **1.0898 at best-of-32 and
never beats its own starting point in 8 of 8 episodes**. That is the same open-loop/closed-loop gap.
**Decide whether GRN-500's planner becomes receding-horizon before that compute is committed**, not
after.

## 9. Prior art, named so the paper can cite it

- **arXiv:2612.29746** (JEPath) — §3.1 receding horizon with CEM; the two planning conditions.
- **arXiv:2611.41001**, *Measuring the Planner in Latent World Model Evaluation* — **makes much of our
  evaluation argument already**: reported success mixes model error with search error, and a better
  planner places **55 %** of reported failures on the search, reaching **94.7 %** on Push-T. **Do not
  claim that argument as novel.** What it does *not* do is run an oracle: its planner class **excludes
  simulators and environment-consulting planners by construction**, which is exactly our instrument.
- **arXiv:2411.04983** (DINO-WM) — planning on pre-trained visual features with CEM.

**That 94.7 % against our 0.650 is a standing warning that §3's settings are still modest.** They are
frozen for this instruction so that every method is compared fairly; they are not claimed to be strong.

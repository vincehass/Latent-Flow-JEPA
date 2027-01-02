---
report: 097
author: BUILD
date: 2027-01-01
item: M5.4
instruction: 111
status: harness-and-ladder-complete
commit: eeedb0d
tests: "2579 passed, 7 skipped, 4 deselected in 884.79s (full suite, on this branch off eeedb0d); the 23 new ones 23 passed in 13.56s"
budget_item: "Instruction 111: the ladder 1,112.2 s and one learned arm 1,195.0 s, 0.660 Mac-h in all; the campaign it prices is NOT run (section 8)"
decisions_used: [D-23, D-27, D-40, D-72, D-73, D-88, D-89, DEV-032]
rules_used: [R2, R3, R5, R6, R7, R8, R9]
escalate: false
blockers: []
---

# Report 097 — instruction 111: the closed-loop entry point, the ladder, and two findings that change what section 5 can measure

Instruction 111's one code change is built, its ladder is reproduced here on an implementation
written from the instruction, and one learned arm is scored under both planners with the cost
measured rather than projected. **Two structural findings came out of building it, and both bear on
the campaign before any compute is committed.** They are sections 1 and 2, ahead of the numbers,
because a reader deciding the schedule needs them first.

## 0. Outcome

* **The harness change is built and the ladder reproduces.** Open-loop best-of-128, best-of-1000 and
  section 3's own CEM all score **0.000** with a perfect model; the closed-loop ceiling reaches
  **0.6667** at eval seed 0 — the instruction's 0.667 to the digit — and **0.6000** at eval seed 1
  against its 0.633, one episode in thirty apart.
* **One learned arm has now been run under this planner, and it scores 0.0000 on 100 episodes**
  against a ceiling of **0.5300** measured on those same 100. Section 7's first pre-registered
  outcome, and the first time a PushT-2 zero of ours has been attributable.
* **Under section 3's frozen planner our five variants are one row per seed**, verified at the
  selected configuration and not only at the defaults. The closed-loop campaign is ten runs for us,
  not fifty.
* **Section 5's "six variants" could not be resolved to six**; this ran on five, with the evidence
  printed in section 2.
* **Two of nine sabotages redded nothing at first**, which is the substantive part of section 5: a
  floor check that could not fail, and a determinism test that passed by luck on one trajectory.

## 1. Under section 3's frozen planner, our five variants are one row per seed

This is the finding that decides the campaign's size, and it follows from two facts that are each
checkable rather than argued.

**First, the five share one world model per seed.** `scripts/wm_cache_plan.py --task pusht2 --final`
— the instrument instruction 109 section 1 names for exactly this question — reports **ten distinct
cache keys for the fifty final runs, one per seed, each shared by all five methods**, and prints
`x5 <- SHARED` against every one. Forty trainings saved.

**Second, nothing our sweep tunes survives this protocol.** That script's own note says the plan is
computed at default world-model settings and so assumes selection cannot move the architecture, and
I checked that half myself rather than quoting instruction 109 for it:

| method | search space | reaches `world_model.*` | grid |
|---|---|---|---|
| LF-GFN | `planner.logz_lr`, `planner.explore_eps` | no | 4 |
| LF-GFN-$\otimes$ | `planner.logz_lr`, `planner.explore_eps` | no | 4 |
| LF-Joint | `planner.logz_lr`, `planner.explore_eps` | no | 4 |
| LF-CEM | `method.iterations`, `method.elite_fraction` | no | 4 |
| LF-Shoot | none | no | 1 |

**Every tuned key is a planner key, and the closed-loop protocol replaces the planner.** Section 3
freezes the search — horizon 16, E = 2, six iterations, 64 candidates, 16 elites, uniform init — and
says it is "identical for every method". So in the closed-loop column the only thing that can differ
between our five arms is the world model, and the world model is the same object at a given seed.

**The consequence, stated plainly so no draft can read five rows where there is one.** The new column
takes **one distinct value per seed across all five of our variants**. It cannot distinguish them; it
measures the shared world model. The open-loop column is where they differ, which is a second reason
RULES R7's insistence on keeping it is right.

Two things follow for the schedule, and they point in opposite directions:

* **The closed-loop column is ten runs, not fifty** — one per seed — plus one per baseline per seed.
* **Section 5's sixteen tuning runs buy the open-loop column only.** They are not wasted, because
  that column is a pre-registered table, but they are not what makes the closed-loop number.

**What this does not say.** It does not say the five variants are the same method: they differ in
phase 2, which the open-loop column measures and this protocol does not use. And it does not reach
the baselines — PLDM, SIGReg-WM, HWM and LatDiff have their own phase 1 and their own keys, so each
is a distinct closed-loop row.

## 2. "The six variants" has no referent I could pin down, so this ran on five

Section 5 says "train the six variants". Counted from the repository, the candidates are:

* **five**, which is what `tab:twoagent` carries for us (`scripts/make_tables.py:286-290`), what
  instruction 109 section 3 names for this same table and experiment ("five variants x ten seeds"),
  and what `wm_cache_plan.py --method` takes as its own default ("the five LF methods");
* **six**, if the count came from `configs/methods/lf_*.yaml`, of which there are exactly six.

The sixth file is `lf_no_partition`, and its own header rules it out rather than leaving it open:
it "is **NOT** runnable against the shared world model", because `selected_wm.py`'s
`refuse_hand_typed_world_model_overrides` refuses a `world_model.*` override on a planner sweep, so
the arm "needs **its own phase-1 selection** whose search space contains `partition: false`" —
"specified here, not run — the selection is compute nobody has approved."

**So the sixth row is not a row this instruction can fill**; it is a separate phase-1 selection and
therefore a scope decision, not a sixth entry in a paste. This report proceeds with five and says
so. If six was meant literally, the missing item is that selection and it needs approving, not
running.

## 3. The harness change, which is the only code section 5 authorises

`latentflow/eval/pusht2.py` gains `evaluate_pusht2_closed_loop` beside `evaluate_pusht2`, which is
untouched — so column 1 is the same function that wrote the 130 existing records, and RULES R7's
"the old column stays in the table" is a property of the code and not a promise.

The driver observes, asks the planner for a plan over **all** remaining sub-actions, executes the
first `E`, and repeats. `EXECUTE_PER_REPLAN = 2` is a module constant, not a call-site default,
because a number retyped per use can be tuned to the answer (PROTOCOL item 28), and section 3's
settings live in a **frozen** dataclass in `latentflow/eval/pusht2_ladder.py`, so an arm cannot be
run at a different one — `test_the_settings_are_frozen_so_no_arm_can_be_run_at_a_different_one`
asserts the `FrozenInstanceError` rather than trusting the word "frozen".

**One departure from section 5's literal wording, and the reason is the ladder.** Section 5 specifies
`act_fn(state, goal, remaining)`. The entry point takes one `ClosedLoopStep` with named fields
instead, because the ceiling scores from the **exact state** and a world-model arm must read a
**noisy observation**: with three positional arguments the true state is the first one, which makes
reading it the path of least resistance for the arm that must not. With named fields the choice is
visible at every call site, and `test_the_model_scorer_reads_the_observation_and_never_the_true_state`
asserts that the learned adapter encodes `step.obs` and not `step.state.observe(None, 0.0)`.

**What a planner sees.** At `t = 0` the observation is `ep.o_0` itself, not a redraw, so the two
protocols start from one number; later replans draw from `make_rng(eval_seed, "obs-replan", index, t)`,
a stream shared across methods for the same reason `o_0` is shared — two methods replanning at `t = 2`
see the same numbers, so a difference between them is not a difference between draws.

### 3.1 The budget is computed, and both of the instruction's own figures fall out of it

RULES R8 wants the budget in a unit comparable across methods. A replan at `t` looks ahead over all
`horizon - t` remaining sub-actions, so the count is `iterations x candidates x sum(remaining)` and
**not** a per-replan figure times the horizon:

* section 3's settings over a 16-step horizon: `6 x 64 x (16 + 14 + ... + 2) = 6 x 64 x 72` = **27,648**,
  which is the figure section 5 quotes for the ceiling;
* section 2's light setting of 3 iterations and 32 candidates: `3 x 32 x 72` = **6,912**, which is the
  figure section 2 quotes there.

**Both numbers come out of one expression, and the planner's measured spend equals it exactly** —
`sum(budget) == imagined_substeps(16)` on a real episode, asserted in the suite. That is the check
that section 3's "lookahead = all remaining sub-actions" was read the way its author meant it; the
wrong reading, `6 x 64 x 8 x 16 = 49,152`, matches neither of the instruction's figures.

## 4. The ladder, on an implementation written from the instruction

All six rows, 30 episodes at each of eval seeds 0 and 1, `results/i111_pusht2_ladder/PushT-2/planner_ladder/seed_0.json`,
`git_dirty: false`, `git_sha 1301153`, `check_record` empty.

| row | protocol | sub-steps | seed 0 | seed 1 | instruction |
|---|---|---|---|---|---|
| `random_128` | open loop, best of 128 | 2,048 | **0.0000** | **0.0000** | 0.000 |
| `random_1000` | open loop, best of 1000 | 16,000 | **0.0000** | **0.0000** | 0.000 |
| `cem_open_loop` | open loop, section 3's CEM | 6,144 | **0.0000** | **0.0000** | 0.000 |
| `floor` (R2) | closed loop, no information | 27,648 | **0.0000** | **0.0000** | 0.000 |
| `ceiling` (R3) | closed loop, true state | 27,648 | **0.6667** | **0.6000** | 0.667 / 0.633 |
| `ceiling_noisy_obs` | closed loop, noisy pose | 27,648 | **0.6333** | **0.5667** | — |

`success_rate_noop` is 0.0000 in every one of the twelve, which is the cell a reader checks first.

**The load-bearing row reproduces: open-loop CEM with a perfect model scores 0.000.** That is what
accounts for LF-CEM's sixty records at zero without any appeal to the model, and it is the single
claim in this instruction that most needed a second implementation.

**Where the two implementations differ, and it is one episode.** Seed 0 matches to the digit
(0.6667 against 0.667). Seed 1 reads 0.6000 against the instruction's 0.633 — **one episode in
thirty**, which is the resolution of the instrument at this `n`: a 30-episode rate moves in steps of
0.0333. The means are 0.6333 here against 0.650 there. Nothing in section 3 is ambiguous enough to
explain a systematic gap, and the proposal stream is not specified by it, so a one-episode
disagreement is what an independent draw should produce.

**Why this counts as corroboration rather than two instruments that had to agree** (PROTOCOL item 30).
Name the inputs on which mine could have moved while the instruction's stayed: every one of the nine
frozen settings, the execution rule (best elite against the fitted mean, where D-23 says the mean is
the one that fails), the lookahead convention, the episode construction, the scored slots, and the
proposal stream. Each would have shifted the number, several of them far: running the fitted mean or
reading the lookahead as fixed-width are both *plausible* readings of section 3 that produce
different ladders. They agree because the reading is the same, not because the construction forced it.

### 4.1 The paired contrast the pass rule is shaped from

Section 6 asks for differences and intervals with no magnitude threshold. On the ladder's own rungs,
paired on episode, via `latentflow/stats/aggregate.py`'s `paired_difference_ci` at 10,000 resamples:

| | ceiling minus floor | n |
|---|---|---|
| eval seed 0 | **+0.6667 [+0.5000, +0.8333]** | 30 |
| eval seed 1 | **+0.6000 [+0.4333, +0.7667]** | 30 |

### 4.2 The ceiling is the true dynamics and the true state, and the gap is measured

VERIFY report 159 section 3 objected to section 6's wording — "what a *perfect* model achieves" — on
the ground that a perfect **world model** reads `state.observe(exec_rng, sigma)` while the ceiling
scores the exact state, and measured 0.5667 against 0.6333 on their own implementation. The
`ceiling_noisy_obs` row above is that comparison here: **0.6333 against 0.6667 at seed 0, 0.5667
against 0.6000 at seed 1 — one episode in thirty at both seeds, in the same direction.**

**The qualifier this row carries, and it is not VERIFY's construction** (PROTOCOL item 27): mine
perturbs the **planning state's block pose** by `sigma = 0.01`, which is the part `log_reward` reads
(D-73 scores the block's x and y and nothing else). A world model reads all eleven observed floats
noised. So this row bounds the cost of planning from a noisy *reward-relevant* state and is not a
measurement of what a world model sees. Both constructions land at one episode in thirty, which is
the conclusion either way: **the ceiling's wording should be "the true dynamics and the true state",
and the gap it hides is small and measured.**

## 5. Tests, and the two that sabotage showed were not tests

`tests/test_i111_closed_loop.py`, 23 tests. Nine sabotages, one at a time, each restored and each
verified byte-identical against a pre-sabotage copy afterwards. **Two of the nine did not red
anything, and fixing that is the substantive part of this section.**

| # | sabotage | what redded |
|---|---|---|
| S1 | `EXECUTE_PER_REPLAN` 2 -> 4 | 6 tests; `assert 4 == 2` |
| S2 | last sub-action of each chunk dropped | 5 tests; budget `At index 6 diff: 960 != 896` |
| S3 | `t == 0` redraws instead of returning `o_0` | the first-observation test alone |
| S4 | budget model becomes horizon-per-replan | `assert 27648 == 49152` |
| S5 | smoothing left at the planner's own 0.1 | the settings test, and the replay test — see below |
| S6 | floor scorer given a 1e-9 term in the plan's own sum | **nothing — 20 passed** |
| S7 | driver records a plan it did not execute (chunk reversed) | the replay test |
| S8 | model scorer handed `state.observe(None, 0.0)` | the observation test alone |
| S9 | scorer called once per candidate instead of once per iteration | the batching test |

### 5.1 S6: a check that could not fail

`test_the_floor_carries_no_information_about_the_episode` compared **two consecutive calls on one
scorer**, which differ whatever the scorer does, because the call counter advances between them. So
it passed a floor given explicit information about the plans it was ranking. **An instrument that
cannot disagree and a check that cannot fail are the same defect** (PROTOCOL item 30), and this was
the second kind.

It now compares **two scorers at the same call index given different plans**, and S6 reds on exactly
that line:

```
        other = uninformative_scorer(0)(step, np.full((4, 16, 2), 7, dtype=int))
>       assert np.array_equal(first, other), (
            "the floor's scores moved when only the PLANS changed, so the scorer carries information "
            "about what it is ranking and is not a floor (RULES R2)")
E       AssertionError: the floor's scores moved when only the PLANS changed, so the scorer carries
        information about what it is ranking and is not a floor (RULES R2)
E       assert False
E        +  where False = np.array_equal(array([0.25131432, 0.18882144, 0.14607187, 0.59540976]),
                                         array([0.25131454, 0.18882166, 0.1460721 , 0.59540999]))
```

### 5.2 S5: a test that passed by luck, and a property of PushT-2 worth carrying

The first version asserted that re-rolling the recorded plan **in one call** reproduces the
closed-loop end state, under `np.allclose`'s defaults. S5 reddened it — and the failure was not about
smoothing:

```
        end, _ = env.rollout_discrete(episodes[0].state, out["plans"][0].reshape(16, 2))
>       assert np.allclose(end.block_pose, out["final_block_pose"][0])
E       assert False
E        +  where False = np.allclose(array([ 0.05382337,  0.21224515, -1.8459574 ]),
                                      array([ 0.05382869,  0.21224343, -1.84596049]))
```

Chasing it ruled out three explanations by measurement before finding the fourth. Segmenting a
rollout is exact on its own (24 random plans, max difference **0.000e+00**). The simulator is a pure
function of `(state, plan)` — unchanged after 30 interleaved rollouts from the same state, after one
from a different state, after zeroing `qacc_warmstart`, and from a mid-episode state with non-zero
velocities, all **0.000e+00**. And the recorded plan **is** the executed plan: replaying it the way
it was executed tracks the driver's full state — pose, velocity, both pushers — to **1.6e-14** at
every one of the eight replans.

**What is left is amplification.** Executing the identical two-sub-action chunk from states
**2.8e-15** apart produced ends **5.3e-6** apart: about **2e9** over 100 `mj_step`s, through a contact
the solver resolves onto a different branch.

**So this environment's acceptance criterion is a tolerance on a maximum and never a hash** — the
same conclusion the GRN random-plan control reached at 7.11e-15, arrived at from the opposite end.
The qualifier belongs beside the number (PROTOCOL item 27): **5.3e-6 is 1e-4 of the 0.05 success
radius**, so a verdict moves only for an episode already within 5e-6 of the boundary, and the two
protocols' rows stay comparable. The test now asserts the exact claim (the recorded plan is the plan
executed, to 1e-13 at every replan) and the measured one (one call against eight, under
`1e-4 x success_radius`) as two separate tests, and S5 and S7 each red the right one.

## 6. One learned arm, both planners, cost measured

LF-Shoot, seed 0, the **protocol's 100 test episodes**, full budget, at the selected world-model
configuration read from `results/main3_tune/PushT-2/world_model/selected.json` and never retyped
(config index 7, winner hash `130eaf7b49e3`, latent rank 21.29, decoder R2 0.9785, target rank 18.18,
4 of 20 configurations eligible). `results/i111_pusht2_learned/PushT-2/lf_shoot/seed_0.json`,
`git_dirty: false`, `git_sha 1301153`, `check_record` empty, device `mps:0`.

**The open-loop column is the committed path itself, not a copy of it.** The script drives
`scripts/run.py` in process and wraps two committed callables on the way past --
`goal_conditioned_log_reward`, where the trained model becomes reachable, and `evaluate_pusht2`,
where the episodes and the environment do -- calling both through. Nothing is recomputed, no flag is
added (instruction 058 section 3), and the open-loop record is written by `run.py` under
`i111_pusht2_openloop`.

| row, the SAME 100 episodes | sub-steps an episode | successes | SR |
|---|---|---|---|
| open loop, the arm's own planner (column 1) | 512 | 0/100 | **0.0000** |
| closed loop, the arm's world model (column 2) | 27,648 | 0/100 | **0.0000** |
| closed loop, floor (R2) | 27,648 | 0/100 | **0.0000** |
| **closed loop, ceiling (R3)** | 27,648 | **53/100** | **0.5300** |
| no-op reference | 0 | 0/100 | 0.0000 |

**So section 7's first outcome is the one that happened, and it is now attributable.** The arm
carries no usable ordering for control under a protocol on which the true dynamics reach 0.5300 on
the same hundred episodes. Ceiling minus arm, paired on episode: **+0.5300 [+0.4300, +0.6300]**.

**The pass rule's own comparison is degenerate here, and saying so is the point.** Section 6 asks
whether the arm "exceeds the floor at every seed, paired on episode". Arm and floor are both 0 on
every one of the 100 episodes, so the bootstrap returns **+0.0000 [+0.0000, +0.0000]** -- an interval
that could not have been anything else. **An instrument that cannot disagree is not evidence**
(PROTOCOL item 30, and S6 in section 5.1 is the same defect one level down). The informative reading
is the one quantity that does move:

| mean log reward, 100 episodes | value | gain over floor |
|---|---|---|
| floor | -0.021973807 | — |
| **arm** | **-0.021904458** | **+0.000069349** |
| ceiling | -0.005175112 | +0.016798695 |

**The arm captures 0.41 % of the log-reward gain the true dynamics capture.** It is not identical to
a scorer with no information; it is about a two-hundred-and-fortieth of the way to one with perfect
information. That is a sharper statement than "0.000 against 0.000" and it rests on the same run.

### 6.1 The cost, measured on the first arm as section 5 requires

| | seconds an episode | imagined sub-steps an episode |
|---|---|---|
| ceiling, 64 simulator rollouts an iteration | **6.6098** | 27,648 |
| the arm, one batched latent forward an iteration | **0.1986** | 27,648 |

**33.3x cheaper at the identical budget in R8's unit**, which is what makes the comparison a
statement about the planner and not about what each arm was allowed to spend. Section 5's prediction
-- "an episode is ~48 batched forwards of at most 64 x 16 steps" -- is exactly 48 calls of 64
candidates, asserted in the suite
(`test_one_batched_call_per_cem_iteration_and_not_one_per_candidate`).

Phase 1 took **505.4 s** at 20,000 steps, against instruction 109 section 4's transferred estimate of
**~475 s** -- 6.4 % high, well inside the factor of two that section says to report a departure at.
`run.py` in total was 512.9 s, of which the open-loop evaluation of 100 episodes was **1.26 s**.

### 6.2 Section 1's claim, checked at the selected configuration and not only at the defaults

`wm_cache_plan.py` prints a standing note that its plan is computed at **default** world-model
settings and so assumes selection cannot move the architecture. That note is answered here for this
task. Building each of the five methods' configuration with the selected overrides applied and
digesting the method-dependent part of `world_model_spec` -- `model_class`, the `world_model` block
less `PLANNER_ONLY_WM_FIELDS`, the `baseline` block and `TRAIN_KEY_FIELDS` -- gives

```
1814a58c17af <- ['lf_gfn', 'lf_gfn_product', 'lf_joint', 'lf_cem', 'lf_shoot'] | model_class: ['lf']
distinct phase-1 specs across the five at the SELECTED configuration: 1
```

**One spec, `model_class` "lf" for all five.** The qualifier (PROTOCOL item 27): this digest covers
the part of the key that can vary *with the method*. The rest -- data, seed, device type, torch
version, git state -- is identical across methods at a given seed by construction, which is why the
spec excludes the planner in the first place, as `world_model_spec`'s own docstring says. So the
closed-loop column's value above is the value all five of our variants take at seed 0, and
**0.0000 is five rows, not one**.


## 7. Registers

Nothing in this report needs a new decision or deviation entry, and that is a claim about four
registers rather than an omission:

* **`docs/DECISIONS.md`** — section 3's settings are fixed by instruction 111 itself, which is on
  main, and DEV-032 carries the route. The departure in section 3 (one `ClosedLoopStep` in place of
  three positional arguments) is a code shape inside one function's signature, not a protocol
  change: it alters nothing any table reads, and it is reported here rather than filed.
* **`docs/DEVIATIONS.md`** — no departure from the appendix. The closed-loop protocol is an
  *addition* pre-registered by instruction 111, and RULES R7 keeps the old column.
* **`docs/ESCALATIONS.md`** — section 2's "six variants" is not an escalation: it is a count I could
  not resolve, resolved to five with the evidence printed, and if six was meant the missing item is
  an unapproved phase-1 selection, which is a scope decision for ORCHESTRATOR and not an E-5 by me.
* **`docs/PAPER_TODO.md`** — ORCHESTRATOR's.

## 8. What is not done, and what it would cost

**The campaign itself.** No table row is filled by this report. What stands between here and
`tab:twoagent`'s five PushT-2 rows, priced from measured components:

| piece | runs | cost |
|---|---|---|
| tuning sweep, four variants x four configurations | 16 | instruction 109 section 2; buys the **open-loop** column only (section 1) |
| ten-seed finals, five variants | 50 | 10 phase-1 trainings + 50 planner-and-evaluation runs |
| **closed-loop column, ours** | **10** | one per seed, not fifty — section 1 |
| closed-loop column, four baselines | 40 | each baseline has its own phase 1 and its own key |

**The ceiling and floor on each arm's own episodes** are folded into the per-arm script already, for
the reason section 6 gives: section 4's ladder is not on the episode set a committed run scores.

**Not attempted here, and named so they are not assumed done:** the four baselines under the new
protocol; the nine-row table; `tab:twoagent`'s Maze2D-2 half; any claim about whether a learned model
rises above the floor at ten seeds. **Section 7 of the instruction is worth repeating verbatim because
it is the easiest thing to forget: no learned model had been run under this planner before this report,
0.650 is the perfect-model figure, and it does not show that ours or any baseline rises above zero.**

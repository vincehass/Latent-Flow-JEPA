---
role: BUILD
report: 052
date: 2026-12-18
item: M3.1 (instruction 020 item 5) and instruction 034 §3
status: done
branch: build/034-1-esc016-probe
pr: ""
commit: 46eb179
instruction: reports/orchestrator/2026-12-18_034_instruction.md
tests: "1865 passed, 4 deselected (full suite, 654.16s)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: []
decisions_used: [D-18, D-41, D-53, D-56, D-67, D-72, D-73]
escalate: false
blockers: [ESC-016]
---

# BUILD report 052 — Maze2D-N's phase 2, and the comparative collapse table

## 1. Outcome (two lines max)

Every pre-registered task now runs end to end: `scripts/run.py` no longer refuses any of the three.
`tab:collapse` is specified and renders, every cell `\TBD`, and the three columns it reads are now
in a full run's record so it needs no run of its own — which is the rule instruction 034 §3 sets.

## 2. Maze2D-N's phase 2 (instruction 034 §6.3's second half)

Same wiring as pixel Push-T's, with this task's widths. Two joins were worth building carefully,
because a wrong answer to either shows up only as a low success rate on a task whose success rate is
low anyway.

**The goal's order.** The goal is 2N wide, one `(x, y)` per agent, and must be flattened the way
`MazeState.flat()` stacks the positions — row-major over `(N, 2)`. Flattened column-major instead,
it has the right width and the right multiset of numbers and sends every agent to a *different*
agent's goal. The test builds an episode whose goals **are** its start positions and requires the
goal vector to equal the position half of the observation exactly.

**The observation's construction.** `MazeEpisode` gained an `o_0` property that is
`self.state.flat()` — the same function `scripts/gen_maze_data.py` wrote every training `o_0` with.
This is pixel Push-T's `_as_float` argument again: two constructions of one vector can drift, and
the encoder would then meet evaluation observations in a different layout from the start latents it
trained on.

No adapter class this time. A `MazeEpisode` already carries both things a plan builder reads, so
`evaluate_maze` is handed `plan_fn` directly; `_PixelPlannerEpisode` exists only because a pixel
episode renders on demand.

### 2.1 A docstring that named a function nobody can grep for

Three places — `latentflow/utils/reward_mask.py` twice and `latentflow/planners/interface.py` once —
cited an `observe()` method of `latentflow/envs/maze2d.py`. There is no such method; the function is
`MazeState.flat()`. **The code they describe was right** — positions first, which is what
`reward_slots` returns, and which `tests/test_reward_mask.py` already checks numerically against
`log_reward`. But a comment naming a function that cannot be grepped is a verification hazard, so
all three now name the real one.

### 2.2 The smoke, which is not a result

N = 2, 200 phase-1 steps, 100 TB steps, 4 episodes, five method families:

| method | mean log-reward | vs the no-op (−48.896) | SR\_agent |
|---|---|---|---|
| LF-CEM | −32.610 | +16.286 | 0.000 |
| PLDM | −35.877 | +13.019 | 0.000 |
| LF-Shoot | −39.624 | +9.272 | 0.000 |
| HWM | −42.310 | +6.586 | 0.125 |
| LF-GFN | −49.528 | **−0.632** | 0.000 |

All five complete and write a `check_record`-clean record (`git_dirty` aside, which a smoke is).
LF-GFN is the one below the no-op, which is what 100 TB steps is expected to look like — the four
re-planning methods get a search at evaluation time and the amortised policy does not. **Nothing is
committed.**

## 3. What the Maze2D-2 episode set looks like

Measured over the 100 test episodes at `eval_seed`, pure environment, no model, each plan executed
under the episode's own noise:

| plan | SR joint | SR agent | mean log-reward | collision |
|---|---|---|---|---|
| goal-directed demonstrator | 0.030 | 0.160 | −19.357 | 0.030 |
| uniform random plan | 0.000 | 0.020 | −31.686 | 0.030 |
| no-op | 0.000 | 0.015 | −35.173 | 0.000 |

Mean start distance to goal is 3.993 cells against a tolerance of 1.0, and **no episode starts
inside the tolerance**.

> **Corrected 2026-12-18 after VERIFY report 057 §2** (instruction 036 §2: a figure that disagrees
> with the records the report itself cites is an error in the report, not a later change of view).
> **The demonstrator above was planned at `epsilon=0.0`, and the training data is generated at
> `EPSILON = 0.1` (`scripts/gen_maze_data.py`, D-26).** So the top of the range is a demonstrator the
> data does not contain. Re-measured over eight independent plan streams on the same 100 episodes:
> at **ε = 0.1**, SR\_joint 0.000–0.030 and SR\_agent **0.060–0.125** (log-reward −27.63…−23.73); at
> **ε = 0**, 0.010–0.040 and **0.140–0.180** (−21.70…−19.30). The single-stream 0.030 / 0.160 in the
> table above sits in the ε = 0 band, which is what it was.
>
> The paragraph below said *"The committed training split agrees from the other direction: 0.007
> joint / 0.070 per agent"*. **That clause is withdrawn — it supports the ε = 0.1 reading and
> excludes the ε = 0 one**, which is the opposite of what it was offered for. The data is a 50/50
> mixture of goal-directed and uniform plans, and uniform measures 0.020 per agent: 0.5 × (0.060 to
> 0.125) + 0.5 × 0.020 = **0.040 to 0.073** at ε = 0.1 against **0.080 to 0.100** at ε = 0, and the
> split's own 0.070 is inside the first. D-41's 0.147 is not independent support either:
> `scripts/diagnose_maze_noise.py:78` plans at `epsilon=0.0` as well.
>
> Also in that paragraph: *"no episode starts inside the tolerance"* is true per **episode** (0 of
> 100) and not per **agent slot** (1 of 200, minimum start distance 0.7286) — and the per-agent
> column is the one this is about, so one of the no-op floor's three slots was already home at
> `t = 0`. `docs/PAPER_TODO.md` row 62 carries the corrected form.

**The demonstrator row is not news.** D-41's own row records 0.025 / 0.147 at N = 2 over 200
diagnostic episodes; 0.030 / 0.160 here is the same thing on the episode set the table is scored on.
The committed training split agrees from the other direction: 0.007 joint / 0.070 per agent over its
6,000 episodes, mean distance 3.794 → 3.309.

What D-41's row does **not** carry is the other end of the scale, and that is the part worth having
before anyone reads `tab:twoagent`: the no-op reaches SR\_agent 0.015 on those same episodes. So the
whole range this column can express is **0.015 to 0.160**, and any method's number has to be read
against both ends rather than against zero. That is a table note. It is not an escalation: PROTOCOL
§7 lists a negative or null result as explicitly not one, the constants are the answered ones, and
nothing here is a protocol deviation.

## 4. `tab:collapse` — the comparative anti-collapse audit (§3)

Nine rows, three columns, the floor drawn on the table rather than left to the caption:

```
Method & Effective rank $\uparrow$ & Decoder $R^2$ $\uparrow$ & Rollout $R^2$ $\uparrow$ \\ \midrule
LF-GFN & \TBD & \TBD & \TBD \\
...
LatDiff & \TBD & \TBD & \TBD \\ \midrule
\textit{Validity floor} & $\geq 12.8$ & $\geq 0.5$ & -- \\ \bottomrule
```

Every cell is `\TBD`: `main1` has no VERIFY-passed value yet. The floor row is `12.8` = 0.1·d at
d = 128 (D-53(b), and D-56 for the EMA target) and `0.5` = `DECODER_R2_FLOOR`; a test reads both
constants out of `latentflow/utils/tuning.py` and fails if the printed floor drifts from the
enforced one, because a hand-typed threshold in a caption is exactly the kind of number that does.
The rollout column prints `--` rather than borrowing the decoder's floor.

### 4.1 §3's premise needed one thing built

§3 says the table "costs nothing because the diagnostics already run in every method's phase 1
(`latent_health`, called at `scripts/run.py:991`)". That was true of the `--phase1-only` **sweep**
and not of a full run: `measure_latent()` was called inside that branch alone. The four external
baselines train their own phase 1 *inside a full run* and never appear in a sweep (D-67), so none of
them recorded any of the three — the audit could only ever have held our own five rows, which is the
one shape an audit must not have.

So a full run calls it too. Placed **before** the phase-2 re-seed, so nothing it draws can reach
phase 2, and left out of the sweep branch rather than hoisted above it, so the sweep's call keeps
its position after `--rank-fidelity`'s scoring — report 046's ceiling numbers come off that path and
reordering two global draws would move them. It is one pass over the validation split with the model
already frozen. **No new runs**: `tab:collapse` reads `main1`, which `tab:grn` already reads, and a
test asserts that.

### 4.2 Two clauses of §3 that the config files do not support

The instruction says "HWM, DINO-WM, PLDM and LatDiff carry `vc_gamma = 0.0`" and that SIGReg-WM
"carries SIGReg instead". Read off `configs/methods/*.yaml` rather than copied, two things change.

* **A zero is not "unregularised".** `pldm.yaml`'s own comment says PLDM "carries its own VICReg
  terms, with its own coefficients", and `hwm.yaml`'s says App. A.4 applies VICReg to the Maze low
  level via PLDM. `vc_gamma = 0.0` means **our** variance-covariance term is off, not that the method
  has no anti-collapse term. A table note that said otherwise would be flattering our own column.
* **`info_lambda` differs alongside it** — 0.1 on all five LF methods, 0.0 on all five others. A
  reader told only about `vc_gamma` would attribute the whole difference to it.

The note now states both, and a test reads the YAML and fails if the note stops matching it.

### 4.3 Two structural facts the table states rather than promises

The five LF rows read **one world model per seed** (D-18 tunes the `world_model` block once for all
five methods), so they are identical by construction, not five measurements. They are kept as five
because the table is "all nine methods" and a reader looking up LF-CEM should find it; the note says
why they agree so an identical row is not read as a coincidence.

And nothing sorts, highlights or filters: a baseline whose rank beats LF's prints above LF, which a
test checks by rendering the table and comparing row order. DINO-WM is absent because it is
pixel-only and GRN-500 has no frames for it to encode.

### 4.4 An added table is a scope change too

`tests/test_make_tables.py` had one guard asserting the six pre-registered tables **are** the whole
set — which `tab:collapse` broke, correctly. Rather than widen the set, it is split in two:
`PRE_REGISTERED_TABLES` (the appendix's, which BUILD may not add to) and `ADDED_BY_ORCHESTRATOR`,
which maps each added table to the instruction that asked for it and asserts that file exists. So
"did BUILD invent a table?" stays answerable after this commit instead of becoming a judgement call.

## 5. Sabotages (instruction 032 §5)

| sabotage | result |
|---|---|
| `o_0` assembles `[pos, vel]` per agent instead of calling `state.flat()` | **2 failed** |
| `episode_goal_vector` flattens a 2-D goal column-major | **2 failed**, incl. `test_goal_conditioning`'s own ordering test |
| maze's mask set to the velocity half | **6 failed** across two files |
| the floor row quotes `0.4` where the code enforces `0.5` | **1 failed** |
| the rank floor hand-typed as `10.0` instead of 0.1·d | **1 failed** |
| the GRN full run stops recording the three columns | **1 failed** (`test_a_whole_run_writes_a_result_with_full_provenance[lf_cem]`) |
| a baseline dropped from the nine rows | **1 failed** |

The floor sabotage **passed on its first attempt and should not have**: my edit pattern used a single
backslash where the file holds `"$\\geq 0.5$"`, so it matched nothing and the file was never changed.
Re-applied with the real literal and confirmed on disk before re-running, it fails. Recorded because
a sabotage that silently does not apply reads exactly like a test that does not bite.

## 6. State

* ESC-016's probe (24608084, 24608085) is **still PENDING** at 0:00, ~9 h after submission, behind
  roughly 1,460 jobs on `small-g`. Nothing resubmitted and nothing new submitted: a job reads the
  shared tree at run time, so submitting would move it under them.
* Next, once the probe clears: instruction 032 §1's GRN-500-2A canary, which is the next CPU
  submission.
* `tab:collapse` fills from Main-1's own runs. Nothing else is waiting on code for it.

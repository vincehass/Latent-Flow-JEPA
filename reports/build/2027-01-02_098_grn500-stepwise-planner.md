---
report: 098
role: BUILD
created: 2027-01-02
branch: build/112-grn500-stepwise
commit: a6f08dd
instruction: reports/orchestrator/2026-12-31_112_instruction_stepwise-planner-grn500.md
also_follows: reports/orchestrator/2027-01-02_114_instruction_pusht2-baselines-and-partition.md (§4 item 5)
tests: "2656 passed, 4 failed, 7 skipped, 4 deselected in 844.60s (full suite at a6f08dd). All four are accounted for in section 6 and none is this item's: with this item's own untracked open-loop records moved out of the working tree, instruction 107's tripwire passes (16 passed) and THREE remain, all from other branches -- two in test_lumi_launch (6.4) and one in test_recorded_latent_columns (6.5). The 29 new ones: 29 passed in 2.13s"
budget_item: "Instruction 112: one run at seed 100, 3,668.8 s = 1.0191 Mac-h, in docs/BUDGET.md; the baselines and the other nine graph seeds it prices are NOT run (section 7)"
decisions_used: [D-13, D-14, D-88, D-89, D-93, DEV-033]
rules_used: [R1, R2, R3, R6, R8, R9, R10]
findings_used: [F-31]
escalate: false
blockers: []
---

# Instruction 112: the oracle's search on the learned model, against the control that matters

## 0. Outcome

**The arm fails instruction 112 §5's pass rule, and not narrowly.** Given the oracle's exact search —
all 501 actions scored at every one of five steps, from the re-observed population — the learned
model lands at **1.1116, CI [1.1048, 1.1217], below 1.0 in 0 of 100 episodes**. The bar, the
constant-policy control recomputed on these same episodes, is **0.8403, CI [0.8336, 0.8480], below 1.0
in 100 of 100**.

**The arm is worse than doing nothing.** 1.0 is the ratio of a plan that leaves the cells alone, and
the arm is above it at every single episode. A five-gene list consulting neither state nor dynamics
is at 0.8403. So this is §7's third outcome in its strongest available form: the model cannot rank
501 one-step consequences in a fully observed setting with an analytic reward, where the same search
on the true simulator halves the distance.

**This is the first result on this task that could say that**, because no committed record had ever
searched this space. The existing GRN-500 numbers do not distinguish a failure of the planner from a
failure of the model; this one removes the planner from the question by giving the model the
oracle's own search, and the answer is the model.

| column | median of ratios | 95 % CI | ratio of means | below 1.0 |
|---|---|---|---|---|
| uniform floor | 1.2422 | [1.2273, 1.2620] | 1.2443 | 0/100 |
| open loop, the committed shooting planner | 1.1660 | [1.1393, 1.1866] | 1.1569 | 6/100 |
| **stepwise arm, 501 actions a step** | **1.1116** | **[1.1048, 1.1217]** | 1.1104 | **0/100** |
| *doing nothing* | *1.0* | — | — | — |
| **constant policy — the bar** | **0.8403** | **[0.8336, 0.8480]** | 0.8399 | **100/100** |

All four columns are scored on the same 100 episode objects the run produced, so they are **paired on
episode by construction**. Seed 100, 100 episodes, full 20,000-step budget, clean tree at `a6f08dd`,
`check_record` empty, `git_dirty: false`.

**What the extra search bought, which is not nothing and not much.** The arm beats the floor
(1.1116 against 1.2422, intervals disjoint) and beats the committed open-loop planner on our ratio
(1.1116 against 1.1660). So exhaustive replanning is worth something against blind search. It is
simply worth far less than a lookup table, and not enough to reach inaction.

## 1. What was built

One planner beside the existing one, never replacing it, in two committed files.

**`latentflow/eval/grn_stepwise.py`** implements instruction 112 section 3's frozen settings: at each
of the five steps, score **all `n_genes + 1` candidate actions** with the learned model from the
re-observed population, take the arg-max, apply it, integrate, re-observe. Knockouts persist, as
`rollout_plan` documents, so the plan is a set applied in order and every step's candidate set
includes the no-op. The module mirrors `latentflow/eval/greedy_oracle.py` step for step, because the
comparison is only honest if the two searches differ in the scorer and in nothing else.

**`scripts/i112_grn500_stepwise.py`** is the measurement. A standalone script rather than a `run.py`
flag, because instruction 058 section 3 forbids adding a field, a flag or an arm. It drives
`scripts/run.py` unmodified — the same call every committed GRN-500 record came from — through three
wrappers that call straight through and consume no randomness, then scores three further columns on
**the episode objects that run produced**, never on a reconstruction of them.

### 1.1 One of the oracle's two guarantees is vacuous here, and the module says so rather than inheriting it

`greedy_oracle_plan` shares one random draw across the candidates at a step
(`latentflow/eval/greedy_oracle.py:82`) because its candidates are *simulated*: without common random
numbers the arg-min over 501 is mostly noise. **A learned model's score is a deterministic function of
the encoded state and the action, so there is no draw to share.** The condition holds identically and
cannot be violated.

PROTOCOL item 30 is the reason this is written down instead of claimed: an instrument that cannot
disagree is not evidence of anything, and "common random numbers, exactly as the oracle does it" would
read as a property this module arranged. It is a property of the scorer. The module records that the
scorer is deterministic — the fact that makes the requirement moot — and asserts it in a test.

**The commit draw is not vacuous and is implemented**, at `-commit`, separate from the stream any
candidate was scored under, exactly as the oracle does at `:94`.

## 2. The construction the arm actually runs on, which the instruction names wrongly

Instruction 112 section 5 says the arms run on "the validation construction (`validation_seed` 54321
with the configured compositional split)", and F-31's row in `docs/FINDINGS.md` says the same: "Confirmed
on the VALIDATION construction, the one the arms use".

**`scripts/run.py` gives a run with no tuning record something else.** At lines 2021–2032, `tune_record
is None` sets `episode_seed = int(cfg["eval_seed"])` and `target_split = None`; only a tuning run takes
`protocol["validation_seed"]` and the split. An arm launched as a final run is therefore on the
`eval_seed` 12345 construction with no target split — the one F-31 measured its 0.5977 on, not the one
it measured 0.6536 on.

**This is not a quibble about wording, because R10 turns on it.** The two constructions' controls differ
by 0.056 and their five winning genes share none, being target-specific. Quoting the wrong one can fail
an arm that beat every comparator on its own construction, which is the precise failure R10 was written
to stop.

**So the script settles it by measurement rather than by reading the prose.** It rebuilds the candidate
targets and compares `x*` with the captured one; the answer is recorded in the record's
`extra.construction.target_identified_as` with the rebuild distances beside it. Reading
`config.task.split_file` would not answer it: that key governs the **data** split and is set for every
GRN-500 run, including the ones `run.py` hands `target_split = None`. The smoke run printed exactly
that trap — `split_file 'data/splits/grn500_compositional.npz'` on a run whose target has no split.

**Measured answer**, from the run itself, 100 episodes:

| rebuild | distance from the captured `x*` |
|---|---|
| `eval_seed` 12345, no split | **0.0** |
| `eval_seed` 12345, with the split | **0.0** |
| `validation_seed` 54321, with the split | 27.9908 |
| `validation_seed` 54321, no split | 27.9908 |

**So the arm is on the `eval_seed` 12345 construction, and definitively not the validation one** —
§5's parenthetical and F-31's row are both wrong about which construction an arm gets.

**The guard reports two exact matches and refuses to name one**, which is the useful half of this
check rather than a shortcoming. At this seed the target is **identical with and without the split**,
so the two labels do not distinguish it, and the field records `target_identified_as: null` with the
distances beside it instead of picking the first match. An instrument must know what it covers
(PROTOCOL item 28), and a check that reported `eval_seed_no_split` here would have been asserting
something it had not separated. The question that matters — validation or not — is answered at a
separation of 27.99.

**What follows for the report's numbers.** The bar this report applies is the constant policy
recomputed here, **0.8403**, and neither 0.5977 nor 0.6536 appears as a bar anywhere in it. Those two
are quoted only in §5.1, as the other two constructions' values, to show the spread the rule exists
to handle.

## 2a. Two branches merged in on instruction, and what they changed here

Instruction 114 §4 item 5 says **"Pull main before the GRN-500 work"**, because PR 153 adds
`expression_metrics` and "**both travel together from now on** — ours is comparable across our runs,
theirs with published work. **Do not drop the ratio.**" So `orch/116-training-curves` and
`orch/114-standard-metrics` were merged into this branch before the arm ran, and the merge changed
two things about this measurement.

**Every column now carries the field's metrics beside our ratio.** `expression_metrics` gives MAE,
the correlation of the predicted delta, and top-k DE overlap with its **analytic** chance level, and
they are computable here only because that branch put `o_0` and `x_star` into `evaluate_grn`'s
outcome. They are reported for all four columns and the ratio is not replaced. A column built from a
pre-114 outcome has `expression_metrics: null` rather than a faked row, which is asserted by a test.

**`scripts/random_plan_control.py --constant-plan` is not this script's control, and the two are not
redundant.** That flag takes a gene list **already chosen** and runs it as a standalone record on its
own reconstruction of the task. This script **chooses** the list, with a 501-action scan on the true
simulator, and applies it to the episode objects the run produced, so the control is **paired on
episode** with the arm. A control that rebuilds its own construction is precisely the
cross-construction pairing R10 forbids, so the in-process half cannot be replaced by the flag. Both
docstrings now say so, and the selection is the part neither had.

**This branch therefore carries five commits that are not its own** — one from
`orch/116-training-curves` and four from `orch/114-standard-metrics`. That is the shape that produced
the bad merges of PRs #137/#138 and #148, so it is stated here rather than discovered at review: the
merge was instructed, the two parents are named above, and nothing in them was edited on this branch.

## 3. The three columns, and why all three are recomputed

Section 5 and R10 both require the control to be recomputed on the arm's own construction, target and
split, and every column here is built from the captured `episodes`, `graph` and `target`, so the three
are **paired on episode by construction** and cannot disagree with the arm even where the prose does.

| column | what it is | state consulted | dynamics modelled |
|---|---|---|---|
| **open loop** | `run.py`'s own evaluation, the committed shooting planner | yes | yes |
| **arm** | section 3's stepwise planner, 501 actions scored a step by the learned model | yes | yes |
| **constant policy** | R10's degenerate control: five genes from one 501-action true scan, applied blindly | **no** | **no** |
| **uniform floor** | one uniform plan an episode, from the published control's own stream | no | no |

The constant policy's genes are chosen with the **true** simulator, so it is an oracle-informed control
in exactly the sense the random-plan control is. Its point is not that a constant policy is good; it is
that the oracle's advantage on this task is reproducible with no state and no planning, and therefore is
not evidence that either matters.

### 3.1 Two ratios live in this project and they are not the same number

`grn_metrics` reports `distance_ratio_to_start`, a **ratio of means** over the episodes. Section 5's rule
is about a **median**, which is the median of the **per-episode** ratios. Both are reported for every
column, the per-episode one carries the bootstrap interval, and **the rule reads the median** (PROTOCOL
item 27: the qualifier belongs beside the number in the artefact). Instruction 108's report had to name
the same distinction for the same reason.

### 3.2 The pass rule is a function, not a paragraph

Section 5's rule is `passes_section_5(arm, bar)` in the script, and both halves are required: a point
estimate below the bar whose interval straddles it does not pass. **The floor is deliberately absent from
that function.** Beating 1.2362 is necessary and decides nothing, since a fixed five-gene list beats it
by 0.64.

It lives in a function rather than inline in `main()` so that a test can call it. PROTOCOL item 28: a
check retyped per use can be tuned to the answer, and a guard in a committed file cannot be retyped. Four
of the thirteen new tests call it directly.

## 4. Tests

**29 new tests**, 15 in `tests/test_i112_stepwise.py` for the planner and 14 in
`tests/test_i112_measurement.py` for the measurement. They assert the thing written, not the name it
was written from (PROTOCOL item 15): the planner's tests monkeypatch `integrate` with a recorder that
advances the population by 1.0, so "the scorer sees the re-observed population" is checked by
reading the value the scorer received rather than by trusting the call order.

What they hold: that all `n_genes + 1` actions are scored at all five steps and a short or non-finite
score vector is refused; that the committed action is the arg-max; that knockouts persist and the
no-op knocks nothing out; that the commit stream is `make_rng(eval_seed, "i112-stepwise-commit",
index, t)`, compared by `bit_generator.state`; that the plan is returned and not the trajectory; that
`n_agents=2` is refused; that the constant policy consults no state and cannot hand out a mutable
shared array; that the floor is the published control's own stream; and that the model scorer is one
batched call of shape `(n_actions, 1, 1)` and is deterministic.

The measurement's tests cover the selection scan (every action scored, the no-op dropped **even when
the no-op wins**, the rank order, the per-action stream, one gene knocked per candidate, the true
no-op rank recorded), the two ratios, the field metrics' presence and their deliberate absence on a
pre-114 outcome, and section 5's rule.

### 4.1 Eleven sabotages, and three tests that needed a second pass

Each mutation was applied to the committed module, the suite run, and the module restored — **byte
identical after every one**, checked with `diff`.

| # | sabotage | redded |
|---|---|---|
| U1 | the scan keeps the no-op | 1 |
| U2 | the scan ranks worst-first | 1 |
| U3 | the scan reuses the `-commit` stream | 1 |
| U4 | the scan drops the action from its stream | 1 |
| U5 | the scan knocks nothing out | 4 |
| U6 | the column reports the ratio of means as the median | 1 |
| U7 | the column counts the ratio of means | 1 |
| U8 | the pass rule drops the interval half | 1 |
| U9 | the pass rule lets a tie through | 1 |
| U10 | the pass rule compares the wrong way round | 3 |
| U11 | the column's interval is computed on a shifted array | 1 |

**U10 and U11 exist because the first nine left three tests unredded.** A sweep that leaves a test
untouched has not tested it, and the three were the weakest in the file —
`test_column_interval_brackets_its_own_point`,
`test_pass_rule_fails_an_arm_above_the_bar_with_a_tight_interval` and
`test_pass_rule_ignores_the_floor`. This is PROTOCOL item 30 at the level of the sweep itself: a
sabotage sweep that cannot red a test is the same defect as an instrument that cannot disagree, and
counting nine green sabotages as "every test covered" would have been the check that cannot fail.

The failures, pasted rather than described:

```
=== U1 scan keeps the no-op -> 1 failed, 12 passed in 1.10s
    E   assert 0 not in [0, 1]

=== U2 scan ranks worst-first -> 1 failed, 12 passed in 0.89s
    E   assert [1, 5, 3] == [2, 4, 6]

=== U5 scan knocks nothing out -> 4 failed, 9 passed in 0.86s
    E   assert [0, 0, 0, 0, 0, 0, ...] == [0, 1, 2, 3, 4, 5, ...]

=== U6 column reports the ratio of means as the median -> 1 failed, 12 passed in 0.72s
    E   assert 0.8846153846153847 == 0.5 ± 5.0e-07

=== U7 column counts the ratio of means -> 1 failed, 12 passed in 0.89s
    E   assert 0 == 2

=== U8 pass rule drops the interval -> 1 failed, 12 passed in 0.97s
    E   AssertionError: assert True is False

=== U10 pass rule compares the wrong way round -> 3 failed, 10 passed in 1.05s
    FAILED test_pass_rule_needs_both_the_point_and_the_interval
    FAILED test_pass_rule_fails_an_arm_above_the_bar_with_a_tight_interval
    FAILED test_pass_rule_ignores_the_floor

=== U11 column's interval is computed on a shifted array -> 1 failed, 12 passed in 0.92s
    E   assert 1.4 <= 0.5

restored byte-identical: True
```

U3 and U4 both red `test_scan_uses_its_own_stream_per_action` with a `bit_generator.state`
mismatch, which pytest abbreviates; the assertion compares the recorded state against
`make_rng(12345, "i112-constant-scan", 3, action)` directly.

## 5. The run

One command, one record: `results/i112_grn500_stepwise/GRN-500/lf_shoot/seed_100.json`.

```
python scripts/i112_grn500_stepwise.py --seed 100 --episodes 100 \
    --experiment i112_grn500_stepwise
```

Total **3,668.8 s (1.0191 h)** on `mps:0`, `host MacBookPro`, `git_sha a6f08dd`, `git_dirty false`,
`check_record` empty.

### 5.1 The control's own construction, and a refinement to F-31

The selection scan took **508.1 s for 501 true integrations at episode 0** and returned
**`[35, 181, 33, 495, 334]`**. Applied blindly to all 100 episodes it scores **0.8403**; with its own
selection episode dropped, **0.8405 over 99, below 1.0 in 99 of 99**. **The selection contributes
nothing and the list transfers**, exactly as F-31 found on its construction.

**Three observations that sharpen F-31 rather than repeat it, each from one pair and labelled as such.**

*The control's value is a third number.* 0.5977 at data seed 2 / `eval_seed` 12345 / no split, 0.6536
on the validation construction, and **0.8403 here at data seed 100 / `eval_seed` 12345**. Three
constructions, three values, spanning 0.24. R10's rule that the comparator is recomputed and never
carried is not a formality on this task — a hard 0.5977 bar would have been unreachable by any arm
here, and a hard 0.8403 bar would be generous elsewhere.

*The gene list tracks the target, not the graph.* F-31's two lists share **none**, and those two
differ in `eval_seed` **and** split. This one shares **three of five** with F-31's `eval_seed` 12345
list — `35`, `181` and `495` of `[35, 438, 181, 281, 495]` — and differs from it only in the **graph**
seed. So "target-specific" is supported and narrowed: the list follows the target, and is partly
stable across graphs. One pair each way, so this is an observation and not a law.

*Inaction is harder to beat on graph 2 than on graph 100.* The true no-op rank here is **48 of 501**,
against F-31's **9 of 501**. 453 of 501 knockouts still leave the cells further away, so the task's
character holds, but the graph moves the number by a factor of five.

### 5.2 The diagnostic: where the model puts inaction

`stepwise_plan`'s trace records, at each of the **500** steps it planned, the rank the **model** gives
the no-op among all 501 candidates.

| quantity | value |
|---|---|
| model's no-op rank, median over 500 steps | **203 of 501** |
| model's no-op rank, min / max | 149 / 354 |
| steps at which the model chose the no-op | **0 of 500** |
| **true** no-op rank on this construction | **48 of 501** |

The model places inaction mid-pack and never once selects it, where the simulator places it in the
top tenth. **That is condition (II) as a number**: the ranking the planner consumes is not the
ranking the world produces, and the disagreement is systematic rather than noisy — the model's rank
for the no-op never once falls below 149.

A qualifier belongs on the two ranks and is easy to lose (PROTOCOL item 27): **48 is measured on the
true simulator at episode 0 only**, from the selection scan, while **203 is the model's rank pooled
over 500 steps across all 100 episodes**. They are not the same population. The claim they jointly
support is the direction of the disagreement, not its exact size.

### 5.3 The field's metrics say it more sharply than our ratio does

Instruction 114 §4's metrics, on the same four columns. Chance level for the DE overlap is
**0.0400**, analytic, and `mae_start` — the MAE of doing nothing — is **0.7302**.

| column | MAE | delta correlation | top-20 DE overlap |
|---|---|---|---|
| uniform floor | 0.8592 | 0.2219 | 0.0790 |
| open loop | 0.7981 | 0.3207 | 0.1800 |
| **stepwise arm** | **0.8200** | **0.2349** | **0.0780** |
| *doing nothing* | *0.7302* | — | — |
| **constant policy** | **0.6575** | **0.6418** | **0.5190** |

**Two things here that the ratio alone hides, and one correction to the good news in §0.**

The arm's **MAE is worse than doing nothing** (0.8200 against 0.7302), and its **top-20 DE overlap,
0.0780, is indistinguishable from the uniform floor's 0.0790** and sits near the 0.0400 chance level.
On the metric the perturbation literature actually reports, exhaustive search with the learned model
finds the right genes **at chance**.

And **the open-loop planner beats the stepwise arm on two of the three field metrics** — DE overlap
0.1800 against 0.0780, MAE 0.7981 against 0.8200 — while losing to it on our ratio. §0's "the extra
search bought something" is therefore true of `distance_ratio_to_start` and **false of the DE
overlap**, which is the one a reviewer in this area will read. Reported both ways rather than
resolved in favour of the flattering one: more search made the arm better at reducing distance and
worse at identifying genes.

The constant policy, meanwhile, recovers **more than half** the top-20 DE genes at thirteen times
chance. F-31 in the metrics the field reports, on a third construction.

### 5.4 Cost, in the unit R8 asks for

The budget is stated as **search width**, which is what this experiment equalises: the arm and the
oracle both score **501 candidates at each of 5 steps, 2,505 scorings an episode**, and differ only in
whether a scoring is a model forward or a true integration.

| | per episode | measured |
|---|---|---|
| true integration | — | **1.0122 s** (floor: 500 integrations in 506.1 s) |
| the arm, 2,505 model forwards + 5 true integrations | **10.168 s** | 1,016.8 s / 100 |
| the oracle, 2,505 true integrations | **2,535.6 s** (derived) | not run here |
| the constant policy, 5 true integrations | 5.072 s | 507.2 s / 100 |
| the uniform floor, 5 true integrations | 5.061 s | 506.1 s / 100 |

**The arm delivers the oracle's search at 1/249th of its cost and ranks so badly that the result is
worse than inaction.** The 2,535.6 s figure is **derived** from this run's own measured integration
rate, not measured: the oracle was not run on these episodes. It is a cost, not a score, so deriving
it is safe — but it is marked, and no oracle *result* is quoted on this construction.

Walls, reported apart because a total cannot say which half moved: `run.py` 1,109.2 s of which phase 1
was **491.8 s**; the arm 1,016.8 s; the selection scan 508.1 s, paid once for the whole column; the
control 507.2 s; the floor 506.1 s.

**Phase 1 cost 491.8 s against instruction 108's 419.8 s on the same task and seed, 17 % higher**, on
the same machine and device. Recorded rather than explained; `wm_history` is in the record now
(`orch/116-training-curves`), so the executed budget is readable per F-17 instead of inferred from
`config.train.steps`.

## 6. Registers

Five things this item turned up that are not its own result. None is an escalation: PROTOCOL §7 puts
"a bug BUILD can fix" outside the trigger table, and each of these is one.

**These are proposals, not entries.** `docs/FINDINGS.md` and the decision registers are not BUILD's
to write, so nothing below has been filed; §6.1 is the only one acted on, because it blocked the
measurement. The rest are left where the owner of each can rule on them.

### 6.1 `run.py` was broken for every task on the merged tree, and one commit fixes it

`orch/116-training-curves` calls `subsample_history` at **five** sites in `scripts/run.py` and
imports it at none. Every task raised `NameError: name 'subsample_history' is not defined` at
record-writing time — **22 of the 26 tests in `test_run_end_to_end.py`**, plus `test_data_identity`
and `test_recorded_latent_columns`.

The function exists and is tested: `latentflow/models/train.py:489`, covered by
`tests/test_training_curve_is_recorded.py`, **which imports it from `train` directly and therefore
passed**. Nothing exercised the call sites. That is the shape worth recording — the branch's own new
test was green while the thing it was added to was broken, because the test and the caller import by
different routes.

Fixed in `d0ff890`: exported from `latentflow.models` beside `train_world_model`, which comes from
the same module, and added to `run.py`'s existing import block. All 26 end-to-end tests pass. Fixed
here rather than left for the branch that wrote it because instruction 114 §4 item 5 directs pulling
that work before this measurement, and with `run.py` unable to write a record there is no
measurement to make.

### 6.2 Instruction 107's tripwire now fires for any fresh GRN-500 LF-Shoot record

`tests/test_i107_rank_fidelity.py:109` asserts that **no** LF-Shoot record anywhere carries
`val_decoder_r2`, `val_decoder_r2_rollout` or `val_effective_rank`, with a docstring saying "if a
future record ever does carry them... this test is how anyone would find out". **`run.py` writes all
three for GRN-500 LF-Shoot now.** Main is green only because instruction 108 did not commit its own
source run's record.

So this report does **not** commit `run.py`'s open-loop record either, and that is stated rather
than quiet. The consequence was designed around instead of worked around: the run's own open-loop
evaluation is captured through the `evaluate_grn` seam and reported as a **fourth column in this
item's own record**, so the open-loop number is in a committed artefact and nothing here cites a
file that is not in the repository.

### 6.3 That same test reads the working tree, so its colour depends on who is running it

Its glob is `results/**/lf_shoot/seed_*.json`, which reaches **untracked** local output. Leftover
smoke records from instruction 111 in this working tree — `results/_smoke/_smoke/i111_openloop_smoke*`,
from the doubled-prefix bug report 097 noted — redded it before any of this item's work existed.
Whether the committed suite is green is therefore a property of a developer's scratch directory, not
of the repository. The records are excluded from aggregation by path (D-88) and were moved out of the
tree, not deleted, to `/private/tmp/claude-501/s/564899930721/scratchpad/i111_leftovers/`.

### 6.4 The LUMI username mask is a no-op on this machine, and works where it is deployed

`tests/test_lumi_launch.py::test_never_prints_the_username` and
`::test_a_failing_venv_build_leaks_neither_secret` fail on main's `d5c1715`, with the stub username
surviving into the output.

The cause is portability, not logic. `slurm/lumi_launch.sh:47` is

```
mask() { sed -E -e 's/project_[0-9]+/project_XXXX/g' -e "s/\\b${_user}\\b/USER/g"; }
```

and **BSD `sed` does not support `\b`**; GNU `sed` does. Measured here:

```
$ echo "owner=zzqfakeuser here" | sed -E -e "s/\bzzqfakeuser\b/USER/g"
owner=zzqfakeuser here
$ echo "owner=zzqfakeuser here" | sed -E -e "s/[[:<:]]zzqfakeuser[[:>:]]/USER/g"
owner=USER here
```

So the guard is **correct on LUMI, where it runs, and silently inert on macOS, where it is tested**.
The project-id limb has no `\b` and masks correctly on both. The file's own comment reasons
carefully about a degenerate mask when `_user` is empty — mask degradation was considered; platform
dependence was not.

Not fixed here, because it belongs to another item's branch and this one has no business editing it.
The fix that works on both is to drop the word boundaries: for a privacy mask, over-masking is the
safe direction, and `\b` was buying tidiness at the cost of the guarantee. **Left with `slurm/` byte
identical to main on this branch.**

### 6.5 `orch/116-training-curves` trips the tripwire built for exactly its change

`tests/test_recorded_latent_columns.py` reads `latent_health`'s own return and asserts every key it
computes reaches a record under a `val_` name. That branch adds `centered_singular_spectrum` to
`latent_health` and records it in `extra` rather than through `_collapse_metrics`, so the test reds
with `latent_health computes ['centered_singular_spectrum'] and no val_ mapping records them`.

The test excludes `per_dim_std` and `n` as "deliberately not table columns", and a 128-float spectrum
is a third such vector, so the resolution is probably one line in that exclusion. **Not taken here**:
editing another branch's test so that it passes is the instrument being shaped by the hand that uses
it (PROTOCOL item 28), and the call about whether the spectrum is a table column belongs to whoever
added it.

## 7. What is not done

**Only seed 100 can be run on this machine.** `data/grn500/` holds `seed_100` alone, and seed 100 is
the graph every configuration was tuned on. D-93's asymmetry therefore applies in full and is stated
beside the result rather than left to a reader: **a failure here is the strongest negative evidence
available, and a success here is not the result.** The other nine graph seeds need the cluster, which
is closed until 7 January.

**The four baselines are not run under this planner.** D-94 names PLDM, SIGReg-WM, HWM and LatDiff,
and nothing here scores any of them. This item measures our own model against its own controls.

**GRN-500-2A is out of scope**, as §7 of the instruction says: the joint greedy search over two
agents is a different search, and nothing here touches `n_agents > 1` — `stepwise_plan` refuses it
rather than silently planning for one agent, which is asserted.

**The `--constant-plan` flag's own records are not produced here.** `scripts/random_plan_control.py`
gained that flag on the merged branch and can write a standalone degenerate-policy record per
construction; this item runs the control in process instead, for the pairing R10 requires. The two
are complementary and only one of them is exercised by this report.

**`docs/BUDGET.md` gets a row from this item but the register gaps noted in reports 094, 095 and 096
remain** — instruction 105's and 106's runs still have no row.

**The open-loop `run.py` record is deliberately not committed** (§6.2), so the only artefact this
report's numbers come from is
`results/i112_grn500_stepwise/GRN-500/lf_shoot/seed_100.json`.

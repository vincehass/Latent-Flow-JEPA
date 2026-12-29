---
role: BUILD
report: 092
date: 2026-12-29
item: M5.2
status: done
branch: build/104-selection-sigreg-passrule
pr: ""
commit: 06e2c39
instruction: reports/orchestrator/2026-12-29_104_instruction_selection-sigreg-passrule.md
tests: "2474 passed, 7 skipped, 4 deselected"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: [DEV-031]
decisions_used: [D-44, D-86, D-87, D-88, DEV-029]
escalate: false
blockers: []
---

# BUILD report 092 — M5.2: the selection made executable, SIGReg's two constants, the host limb, and the budget audit

## 1. Outcome

All five sections of instruction 104 are delivered. **Three of them corrected a premise of the
instruction they came from**, each measured rather than argued: the guard that blocks the committed
PushT-2 sweep is not §1's guard, the ratio §3 calls batch-size-invariant is invariant only at a
fixed shape, and the limb §4 asks for fired on a real record the moment it landed.

### 1.1 The title names a sixth thing that no section asks for

Instruction 104 is titled "make the PushT-2 selection executable, fix SIGReg's two constants,
**write D-85's pass rule**, and close the host-field gap". The body has five sections — selector,
per-episode log-reward, SIGReg, the host limb, the budget audit — and **D-85 appears in none of
them**, under that name or any other. Nothing here writes one: instruction 098 §2's bar is that
nothing may be trained on `data/pusht2_steps` until D-85's multi-step arm has a written pass rule,
and writing that rule decides what the arm's result will be allowed to mean, which is a ruling and
not a build. The corpus is generated, ignored and idle (report 091 §3); it stays that way.

## 2. §1 — D-86 in the selector, and the guard that actually blocks

### 2.1 What was built

`scripts/select_config.py` refused two situations with one message. They are now separated, in
`resolve_degenerate_sweep`, which returns `refuse` or `tiebreak` and the reason either way.

**The separation had to be structural, and the instruction's three conditions do not supply it.**
§1 states them as: the metric is degenerate, the tie-break is on every record, and it has a unique
argmax. All three hold of ESC-008's own case — a GRN-500 planner sweep ranked on
`val_end_point_relative` carries a `mean_log_reward` that varies across its configurations — so
conditions alone would select exactly the sweep §1 says must stay refused. What tells the two
apart is **which** metric is flat:

* `PLANNER_SELECTION_METRIC` is a quantity the planner grid can move, so its being flat is a
  measurement about the planners;
* `WORLD_MODEL_SELECTION_METRIC` on a planner grid is a quantity no planner can move, so its being
  flat is a statement about the metric.

Only the first is eligible for a tie-break. That gate is checked before the three conditions, and
`tests/test_degenerate_tiebreak.py::test_a_phase_one_metric_on_a_planner_grid_is_still_refused` is
the case it exists for.

The three conditions then run as written, including the unique argmax rather than completeness, for
the reason §1 gives: a tie at the maximum leaves the winner to sort order, which is the fault the
guard exists for wearing the tie-break's name.

### 2.2 What it prints, and why the deciding number is on its own line

The `selected:` line names the selection metric, which under this path is the flat one — so on its
own that line says nothing about why a configuration won. A second line now carries
`mean_log_reward`, the no-op reference beside it, and whether the winner beats doing nothing; and
the block above the selection carries D-86's three caveats, each computed from the records rather
than quoted:

```
  val_episode_success_rate is 0.0 at all 4 configurations. This is NOT ESC-008's case:
  val_episode_success_rate is a quantity the planner grid can move, so its being flat is a
  measurement about the planners rather than about the metric. D-86 rules the tie-break for this
  task: mean_log_reward, highest wins (4 distinct values across 4 configurations, with a unique
  argmax at -0.0229).
  Three things that travel with any cell selected this way, or it is not honestly reported:
    (a) the estimand is the mean SQUARED end-state distance, not the mean distance: the reward is
        exp(-||x_T - x*||^2), so this is the mean of -d^2. ...
    (b) doing nothing scores mean_log_reward_noop = -0.023048 on the same episode set, and 2 of 4
        configurations beat their own no-op. ...
    (c) whether the ordering exceeds run-to-run noise is UNMEASURED: the whole sweep spans 0.0003
        (-0.023200 to -0.022900) over 4 configurations at one seed each. ...

selected: config 1 (seed 101), val_episode_success_rate = 0.000000
          decided by mean_log_reward = -0.022900000, against mean_log_reward_noop = -0.023048193
          (beats doing nothing)
```

Caveat (b) prints as **uncomputable** rather than being omitted when no record carries the no-op
reference, which is its own test: a reader who sees two caveats cannot tell a missing one from a
satisfied one.

The resolution happens **before** the ranked table is printed, so the printed order is the order
the selection uses, tie-break included — the property the comment at `select_config.py:111` already
insisted on.

### 2.3 **The premise is false: this is not the guard that blocks the committed sweep**

§1 says `scripts/select_config.py:169` "raises before the tie-break is ever reached". On the 28
committed PushT-2 planner records it never gets there. Run against a scratch copy of the real
sweep:

```
$ .venv/bin/python scripts/select_config.py --experiment main3_tune --task pusht2 \
      --method pldm --results-root <scratch copy of results/main3_tune>

these records are a planner sweep, so the protocol selects them on 'val_episode_success_rate'
(ESC-008, instruction 014) -- and that metric is absent, because `success_rate` needs tau ...
```

The earlier guard fires, at the planner-metric-absent check. Measured over the committed records:

| | PLDM | SIGReg-WM |
|---|---|---|
| records | 20 | 8 |
| carrying `val_episode_success_rate` | **0** | **0** |
| distinct `success_rate` values | 1 (`0.0`) | 1 (`0.0`) |
| distinct `mean_log_reward` values | 20 | 8 |
| span of `mean_log_reward` | 6.732404e-04 | 3.880386e-04 |
| distinct `mean_log_reward_noop` | 1 (`-0.023048193`) | 1 (`-0.023048193`) |

`record_selection_keys` — the writer that renames `success_rate` to `val_episode_success_rate` on a
tuning record — landed in the same cycle as these records and **after** them (F-22 and VERIFY
report 127 record the same ordering for `data_identity`). So D-86 is operative for every PushT-2
tuning record written from now on, and **the 28 already written still cannot be selected**, by a
guard this section did not touch and whose message names τ, which is GRN-500's reason and not this
task's.

Two ways out, neither taken here because neither is in §1: re-run the two sweeps so the key is
written (1.525 h + 1.167 h on the requester's M1, measured in report 090), or rule that the
degenerate path may read the task's native `success_rate` under an explicit `--metric`. The second
is a change to what "the planner's selection metric" names and is not BUILD's.

**No `selected.json` was written into `results/`.** The demonstration ran against a copy in the
scratchpad, because §2 of the same instruction gates whether the finals can be read and a committed
selection file is the thing the finals are submitted from.

## 3. §2 — the per-episode log-reward (DEV-031)

One array, on PushT-2's path only: `extra.per_episode.log_reward`, the list `evaluate_pusht2`
already builds and `pusht2_metrics` reduced with `np.mean` and discarded. Nothing else was added,
and the authorisation is DEV-031's, written by ORCHESTRATOR; BUILD wrote no deviation entry.

Verified end to end on a smoke run (4 episodes, `--smoke`, scratch results root, never under
`results/`):

| quantity | value |
|---|---|
| array length / `n_episodes` | 4 / 4 |
| `np.mean(extra.per_episode.log_reward)` | `-0.023125375649710653` |
| recorded `metrics.mean_log_reward` | `-0.023125375649710653` |
| equal in floating point | **exactly** (`==`, not `approx`) |
| `sqrt(-log_reward)` of episode 0 | 0.16911930555777446 — a distance in the goal band [0.13, 0.17] |

The distance identity is asserted per episode in the suite as well, because the reason **no**
distance field was added is that `pusht.py`'s log-reward is `-||Δ||²` exactly: if that stopped
holding, `sqrt(-log_reward)` would not be the per-episode distance and DEV-031's reason would be
false.

**What this does not repair, stated because DEV-031 requires both halves to be said.** The 48
records already written are untouched and cannot be repaired. **The squared-versus-unsquared
question stays unanswerable for the tuning sweep and becomes answerable for the finals.** D-86's
caveat (a) stands for the sweep that will select the configuration, whichever way §2.3's gap is
closed.

One thing found on the way: **`extra.per_episode` is not new to the project — GRN-500's
fall-through has written it with every outcome key all along** (`scripts/run.py:2331`). That is
F-22's shape for the fourth time: a convention kept on one task and absent on the other three. The
suite assertion is scoped on the literal expression rather than on the key, because an assertion
that the key appears once in the file would be false about code this item never touched.

## 4. §3 — SIGReg's two defects (ESC-022)

### 4.1 What changed

| | before | after | why |
|---|---|---|---|
| `BANDWIDTH` | 0.1 | **1.0** | 0.1 is the loss weight of eq. (3); the paper states no bandwidth, and the reference's weight function is `exp(-t²/2)` with no bandwidth in the class |
| `epps_pulley` return | quadrature | **quadrature × N** | the reference's `* proj.size(-2)`; `|φ_N − φ_0|²` is `O(1/N)` under the null, so without it the penalty's scale is the batch size's |
| `configs/methods/sigreg_wm.yaml` | `bandwidth: 0.1`, not in the grid | `bandwidth: 1.0`, **grid `[0.1, 1.0, 2.0]`** | a grid that cannot move the one constant that decides whether the term acts cannot answer instruction 089 §1 item 3 |

Nothing else moved: `SIGREG_WEIGHT` stays 0.1 with 0.09 already in its grid, the `[0.2, 4]`
quadrature stays the paper's, and `bandwidth` stays a constructor argument.

### 4.2 The pass rule, with its batch shape attached

All figures at **512 × 128, M = 256, 32 nodes on [0.2, 4]**, fixed projection draw. 512 is the
shape the baseline actually runs at (`cat([z0, z_T])` at `batch_size: 256`).

| | shipped λ = 0.1 | reference λ = 1.0 | bar | verdict |
|---|---|---|---|---|
| statistic, std 1e-9 vs unit scale | **6.297×** | **187.5×** | ≥ 10× | 0.1 **fails**, 1.0 passes |
| gradient norm, healthy ÷ collapsed (std 1.217e-4) | **6968.8×** | **153.11×** | < 1000× | 0.1 **fails**, 1.0 passes |

The ten-fold value bar is the instruction's, and it sits between the two states with an order of
magnitude of margin on each side. **The gradient bar is mine and is chosen the same way**: §3 gives
that limb no number, only "must no longer be ~7,000× weaker", so the bar is **1000×**, within 3 % of
the geometric midpoint of the two measured states (√(153.11 × 6968.8) = 1033). Both limbs are
asserted to fail at λ = 0.1 inside the tests themselves, so neither is a rule that cannot fail.

Direction, which the old constant also got wrong: at λ = 1.0 the collapsed batch is the one
**penalised** (104.6 against 0.558), and at the collapse the baseline actually reached the gradient
is 54× stronger than before.

### 4.3 **§3's invariance claim is true at one shape and false across shapes**

§3 says "Multiplying by N leaves both ratios unchanged, N being common to both terms, **so the
section's two defects really are independently testable**". The conclusion holds; the premise holds
only at a fixed N. Measured (128 dimensions, M = 256, λ = 1.0, std 1e-9 against unit scale):

| N | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| collapsed ÷ normal | **88.2×** | **187.5×** | **443.8×** | **919.4×** |

The factor divides out of a ratio **at one shape**, which is all the independence argument needs.
It does not divide out across shapes, because the collapsed-batch statistic is not `O(1/N)`: on a
point mass `|φ_N − φ_0|²` carries a bias that does not vanish with N, so the factored statistic
grows about linearly in N there while staying flat on a standard normal. **The ten-fold bar is
therefore a bar at a shape.** It is cleared at every shape measured here, which is what makes it
usable; it is not a shape-free property of the code — which is §3's own other lesson, arriving from
the opposite direction.

### 4.4 Three consequences, all of them someone else's call

* **The grid goes 8 → 24, sampled 20.** `sample_configs` draws without replacement and returns
  `min(20, |grid|)`, so `sigreg_wm` now gets the protocol's full 20 configurations, with the
  bandwidth spread 7 / 7 / 6 across `[0.1, 1.0, 2.0]`. **That spread is a property of the sweep that
  will run and not of the grid** (VERIFY, report 139): `sampler_seed` is deterministic in method and
  task, so 7 / 7 / 6 is what this sweep draws, while an arbitrary seed gives 5 / 7 / 8 or 8 / 6 / 6.
  Item 27 in its mildest form, an hour after it landed — the qualifier is *which seed*.
  **DEV-029's per-method grid sizes move by
  one method** and that register is ORCHESTRATOR's (instruction 089's amendment is explicit that
  BUILD must not write it).
* **The eight committed SIGReg-WM tuning records are now from a different objective.** They were
  not deleted and nothing was re-run: §3 says what to change "and nothing else". What is owed is a
  re-run of that sweep at the new grid — 20 configurations where the old eight took 1.167 h for
  eight — before any SIGReg-WM cell is read.
* **The penalty is now of an order that can dominate.** At λ = 1.0, N = 512 the statistic is 104.6
  on a collapsed batch, so at `sigreg_weight = 0.1` the term contributes ~10.5 to the loss. The
  weight grid spans 0.01–0.2 and is the published interval; whether that interval is still the
  right one under the reference's normalisation is a question about the baseline's faithfulness,
  not a knob for BUILD.

One existing test had to change rather than merely pass: `test_sigreg_is_near_zero_on_a_standard_
normal_and_large_otherwise` asserted `at_target < 1e-3` on the factored statistic, which under the
reference's normalisation is asserting that the normalisation is absent — `N·T` has a fixed null
distribution and is O(1) at 4096 samples, not near zero. The bar is now **per sample**
(`at_target / 4096 < 1e-3`, measured 1.238e-4) and the ratio limb, which carries the test's
meaning, is untouched and far clearer than before: 1651× collapsed, 3292× scaled, 5425× shifted.

**No claim about SIGReg the method is written anywhere in this report.** The only sentence the
paper may carry remains "our SIGReg-WM collapses on PushT-2 at every configuration tried", and
report 090 §3's withdrawn generalisation does not reappear.

## 5. §4 — the host field

One limb in `residual_secrets`: a `host` value containing a **dot** is flagged, with `.local`
exempt. Generic by construction — no literal naming a site, a user or a machine goes into a file
committed to a public repository, for the same reason `scripts/draft_gate.sh` greps for
`documentclass` rather than for a surname.

§4's own premise correction is confirmed exactly. Census over every committed record carrying a
`host`:

| | count |
|---|---|
| records with a `host` | **1,462** |
| distinct host values | **119** |
| containing a dot | **10** |
| distinct dotted values | **1** (`MacBook-Pro.local`) |

**Corrected by VERIFY (report 139): the distinct count was 121 and is 119.** Reproduced here twice
over, by ORCHESTRATOR, because BUILD cannot be woken: **1,462 records carry a top-level `host` and
they hold 119 distinct values**, and a walk of every record at every level finds **`host` at no other
level** and adds no value, so the difference was in the selector and not in the data. Worth the line
the total does not give: **1,472 committed records carry a `git_sha` and 10 of them carry no `host`
at all**, which is exactly the 1,472 − 1,462 gap — so the census's population is "records with a
host", and the ten absent ones are a bucket rather than a value. **The totals agreeing while the
distinct counts did not is what located it**; nothing in §4's argument rests on the figure.
**And the cause of 121 is NOT established** (VERIFY, report 139's addendum, correcting the sentences
above): the ten absent records explain 1,472 against 1,462, and ten was never the number in dispute
— **two was.** Over all 1,472 records, `get("host", "")` gives **120** distinct and
`str(get("host"))` gives **120**, and no record carries `host` as an explicit null, so neither
obvious slip reaches 121. The selector was not recovered. What is established is only that `host`
occurs at no other level and that the obvious slips give 120, **so whatever it was, it was not the
field's structure.** A reader meeting a correction and an explanation in one paragraph takes the
second as the cause of the first, and here the arithmetic does not connect them.

So the heuristic's only false-positive class is the only class the corpus holds, and a limb without
the exemption would have flagged the corpus on the day it landed. The pass rule's fourth limb — the
existing corpus passes in full — is the one that would have caught the premise, and it is asserted
on the **FQDN finding specifically**, so a corpus kept clean by some other limb cannot stand in
for it.

### 5.1 The limb's first firing was on a real record

Adding it turned the suite red immediately, on
`results/_smoke/pusht2-data/PushT-2-2/uniform+reference/seed_0.json` — the instruction-098 §2
regeneration record, `host: dyn<NN>-<NN>.<domain>` (report 091 §3.1 carries the longer redaction; this one carries less), the institutional VPN FQDN
that report 091 §3.1 left uncommitted for exactly this reason. It is untracked and has never been
in the register; it is now moved out of the working tree, to
`/private/tmp/claude-501/s/564899930721/scratchpad/p104/quarantine/pusht2-data/`, so it cannot be
swept into a commit by a `git add`.

Worth stating rather than fixing: `test_every_committed_record_is_clean` globs the **filesystem**,
not the git index, so its population is "records on disk" and its name says "committed". That is
why it caught an untracked file — which is the stronger behaviour and the reason it is left alone.

### 5.2 And it fires on every record this machine writes today

Five further tests failed on the first full-suite run, all with one cause and all of them
end-to-end tests that write a record and assert it is clean:

```
FAILED tests/test_e5_coordination.py::test_a_short_sweep_writes_valid_records_and_aggregates_to_what_the_figure_reads
FAILED tests/test_run_end_to_end.py::test_a_whole_run_writes_a_result_with_full_provenance[lf_gfn]
FAILED tests/test_run_end_to_end.py::test_a_whole_run_writes_a_result_with_full_provenance[lf_cem]
FAILED tests/test_run_end_to_end.py::test_a_whole_run_writes_a_result_with_full_provenance[lf_shoot]
FAILED tests/test_run_end_to_end.py::test_a_whole_run_writes_a_result_with_full_provenance[pldm]

E       AssertionError: assert (['git_dirty=t...institution)'] == ['git_dirty=t... final runs)']
```

`platform.node()` on the requester's M1 **right now** is `dyn<NN>-<NN>.<domain>` — the machine is
behind the institutional VPN — so every record written here carries the FQDN and `check_record`
reports it. **That is the limb working and not a defect.** It also settles where report 091 §3.1's
near-miss came from: the same machine, the same VPN, and nothing in between to catch it. The
committed corpus's 344 `MacBookPro` and 10 `MacBook-Pro.local` records are this Mac **off** the VPN;
the field's value is a property of the network, which is exactly why a scan is the right instrument
and a field change is not.

The two tests assert a `tmp_path` record's fitness, and the finding is the test machine's rather
than the record's, so **one finding is filtered in each, matched on the limb's own wording rather
than on the field's name** (so a future limb over `host` would still have to be looked at) and
everything else stays exact. What is NOT done: the limb is not narrowed, `host` is not changed, and
no record written on this machine is committed — which is now a standing operational fact rather
than an accident, and the one that matters most from this section.

### 5.3 The pre-push scan

The scan that runs before a push is a grep, and it lives in the session's instructions rather than
in any committed file, so the limb is added there in the same form:

```
git diff --cached | grep -nE '"host":[[:space:]]*"[^"]*\.' | grep -v '\.local"'
```

Demonstrated both ways:

| | result |
|---|---|
| over every committed record file (`git ls-files 'results/**/*.json' | xargs grep -nE …`) | **no lines matched** |
| over a crafted record, `host: node17.example-cluster.example.org` | **matched, line 1** |
| `.local` records the limb must not flag | **10 of 10 not flagged** |

**This is the weaker half and is named as such.** The code limb is covered by the suite and runs
over the whole corpus on every run; the grep is a habit, and a habit is not a gate. If the limb
should be enforced rather than remembered, that needs a committed entry point, which §4 does not
ask for and which is one more surface than it authorised.

## 6. §5 — the budget audit

The §5 diagnosis is accepted without re-deriving it: the ~46-CPU-minute estimate took report 082
§3's K = 192 row (55 CPU-s per 120 episodes) where the steps regeneration replays the shipped plans
and does no search, so the right row is K = 1 at 0.9 CPU-s, giving 45 s against 40.5 measured — a
factor of 1.11. The extrapolation was sound and was performed from the wrong row of a table that
contained the right one. **Nothing is corrected below; the audit lists.**

One thing to say first: **the steps regeneration has no row in `docs/BUDGET.md` at all.** The file's
last section prices instruction 089's three sweeps; instruction 098 §2's regeneration is absent,
so the 68× error is not in the register that this audit searches.

### 6.1 Extrapolations whose basis is NOT the configuration the work runs in

| figure | basis | the gap |
|---|---|---|
| **The H100 table's phase-2, evaluation and overhead rows** — 0.1519 s/step → 304 s; 4.770 s/episode → 477 s; 75.0 s overhead; **0.238 GPU-h cached**; **13.73 GPU-h for ten seeds** | the same 128-second job as the phase-1 row: 20 phase-2 steps, **1 episode** | **Only the phase-1 row is marked superseded.** Three rows and three totals of the same four-row projection rest on the same basis and carry no mark, and the evaluation row's n is one episode. The one row that was re-measured is the one that was 15.3× high |
| **Main-3, `900 + tuning`**: 10 methods × 3 tasks × 20 × **1.5 h** = 900 | none stated — 1.5 h per run is assumed | no probe exists for any of the three tasks; the cell beside it correctly reads `\TBD` |
| **E6**: the appendix's 540 ÷ **240 runs** = 2.25 GPU-h a run | an appendix bound divided by a measured run count | not a rate at all: it tells you what the bound implies per run, not what a run costs. The row says so and keeps `\TBD` |
| **Main-4**: 50 demonstration sets ≈ **18 CPU-minutes** at **14 ms** an episode | report 036, on BUILD's machine | the same work was later measured at **3.85 ms** median over 50 committed records, and at **5.9 ms** on VERIFY's. The 14 ms is kept deliberately as conservative, which is the right direction — but it is a third machine's figure, and the row says which machine generates them matters more than the line |
| **Maze2D-2 NashConv ≈ 240 CPU-h** and **PushT-2 NashConv ≈ 271 CPU-h** | two measured bases: a true-environment rollout, and each method's `plan_seconds_median` | both rows state it themselves: the basis is a **smoke-budget world model on BUILD's laptop (mps)**; the rollout floor transfers, the planning share does not. "An order-of-magnitude figure from a measured basis and not a measured total" |
| **E5's Maze2D-2 panel ≈ 61 CPU-h** | the Maze2D NashConv episode priced two rows up — 29.3 s floor + 264 × 0.0284 s | inherits the mps smoke basis above, one level further out, and the row does not restate that caveat |
| **A probe per (method, task) is "~2.5 minutes and ~0.04 GPU-h apiece"** | not stated | the only figure in the file used to price *future* measurements, and it names no record |
| **M1.5 local pilot ≈ 0.5 CPU-h** | none stated | `Used` reads 0.5, i.e. the estimate is also the measurement; harmless, but nothing distinguishes the two |

### 6.2 Extrapolations whose basis IS the run configuration (listed for completeness)

`budget_plan.py`'s **50.64 GPU-h** for Main-1 and the nine per-method rates (basis: per-method
probes on the MI250X GCD, phase-1 term over **500** steps against the configured 20,000, max over
four probes for LF-GFN — an extrapolation in step count, on the right hardware and the right task);
the **975 CPU-h** τ calibration; **773.6 CPU-h** for GRN-500-2A; **58.9 / 57.5 / 1,208 CPU-h** for
the CJAS Jacobian, whose row already says in its first sentence that it is "a projection from a
measured input, not a measurement"; **≈ 42.4 CPU-h** for the tuning dataset; **≈ 0.12 CPU-h** for
Main-2's control condition.

### 6.3 Four extrapolations in this file that were already wrong, and how each was wrong

Kept together because §5's point is about how a basis fails, not about the 40 seconds:

| figure | error | the basis's defect |
|---|---|---|
| phase-1 at 0.2044 s/step → 1.136 GPU-h | **15.3× high** | 60 steps, so warm-up is amortised over few |
| compositional top-up **70.5 → 60.6 CPU-h** | 16 % high | basis was the first run's 3.6054 CPU-s per plan; the top-up **skips** an inadmissible plan before paying for it |
| Main-2 evaluation set **21.6 → 24.11 CPU-h** | 12 % low | basis was the training stream's per-condition cost; the real configuration stores a 32 × 500 cell population per condition |
| expert half, first projection | one rollout per plan missing | k candidates scored **plus the chosen plan re-rolled** under fresh noise — eleven rollouts at k = 10, not ten |

The first is a wrong **n**; the second and third are a wrong **configuration**; the fourth is a
wrong **count of the work**. The 68× is a fifth kind — the right arithmetic on the wrong row — and
none of the four conventions (`is_projection`, `projected_*`, `projection_basis`, a stated n) would
have caught it, because the basis it quoted was stated, measured, and in the same table as the right
one.

## 7. Numbers

Every figure in §2.3's table is computed from the 28 committed records under
`results/main3_tune/PushT-2/{pldm,sigreg_wm}/seed_1*.json`. §3's smoke figures are from
`<scratch>/p104/smoke/_smoke/dev031/PushT-2/pldm/seed_100.json`, a `--smoke` record outside
`results/` and never aggregated (D-88). §4's census is over every committed record carrying a
`host`. §4's and §6's SIGReg figures are measurements of committed code at a stated shape, not
records. **No number in this report was estimated, and nothing was written into `results/`.**

## 8. Tests

| Test | What it protects | Result |
|---|---|---|
| `tests/test_degenerate_tiebreak.py` (5) | D-86 in the selector; ESC-008 unweakened | pass |
| `tests/test_sigreg_constants.py` (5) | ESC-022's two defects, each with a bar the defect fails | pass |
| `tests/test_eval_pusht2.py::test_the_mean_log_reward_is_recoverable_from_the_per_episode_array` | DEV-031's pass rule, and the `-||Δ||²` identity it rests on | pass |
| `tests/test_pusht2_run.py::test_the_record_carries_the_per_episode_log_reward_array` | the array reaches the record, scoped to this task | pass |
| `tests/test_record_secret_guard.py::test_a_fully_qualified_host_is_flagged_and_mdns_is_not` | §4's limb and its one exemption | pass |
| `tests/test_record_secret_guard.py::test_the_fqdn_limb_passes_the_whole_committed_corpus` | the premise §4 was drafted on | pass |
| `tests/test_run_end_to_end.py::test_a_whole_run_writes_a_result_with_full_provenance` (4) and `tests/test_e5_coordination.py::test_a_short_sweep_writes_valid_records_and_aggregates_to_what_the_figure_reads` | **modified, not added**: one environment-dependent finding filtered (§5.2), the rest exact | pass |
| `tests/test_baselines.py::test_sigreg_is_near_zero_on_a_standard_normal_and_large_otherwise` | **modified, not added**: the absolute bar is now per sample (§4.4), the ratio limb untouched | pass |

### 8.1 Sabotages (instruction 031/032 §5), thirteen, each pasted

Every one is a real edit to production code or config, reverted immediately after.

```
### SAB 1: the ESC-008 gate removed
FAILED tests/test_degenerate_tiebreak.py::test_a_phase_one_metric_on_a_planner_grid_is_still_refused
1 failed, 4 passed in 1.39s

### SAB 2: unique argmax never fires  (`!= 1` -> `< 1`)
FAILED tests/test_degenerate_tiebreak.py::test_a_tiebreak_without_a_unique_argmax_refuses
1 failed, 4 passed in 0.72s

### SAB 3: the completeness check removed
FAILED tests/test_degenerate_tiebreak.py::test_a_tiebreak_missing_from_some_records_refuses_rather_than_selecting
1 failed, 4 passed in 0.71s

### SAB 4: the decision is computed and not wired into the rule
FAILED tests/test_degenerate_tiebreak.py::test_a_saturated_planner_metric_selects_on_the_ruled_tiebreak
FAILED tests/test_degenerate_tiebreak.py::test_the_noop_caveat_says_so_when_the_reference_is_absent
2 failed, 3 passed in 0.70s

### SAB 5 (first attempt): the (b) caveat reworded
5 passed in 0.66s

### SAB 5 (redone): the else branch prints nothing at all
>       assert "CANNOT be made here" in text, text
FAILED tests/test_degenerate_tiebreak.py::test_the_noop_caveat_says_so_when_the_reference_is_absent
1 failed, 4 passed in 0.69s

### SAB 6: the written array is the reward, not the log-reward
FAILED tests/test_pusht2_run.py::test_the_record_carries_the_per_episode_log_reward_array
1 failed, 13 passed in 3.45s

### SAB 7: mean_log_reward is no longer the mean of that array (np.median)
E         comparison failed
FAILED tests/test_eval_pusht2.py::test_the_mean_log_reward_is_recoverable_from_the_per_episode_array
1 failed, 20 passed in 2.36s

### SAB 8: the bandwidth goes back to the paper's loss weight (1.0 -> 0.1)
FAILED tests/test_sigreg_constants.py::test_the_statistic_separates_a_collapsed_batch_from_a_standard_normal_one
FAILED tests/test_sigreg_constants.py::test_the_gradient_on_a_collapsed_latent_is_no_longer_three_orders_weaker
FAILED tests/test_sigreg_constants.py::test_both_ratios_are_quoted_with_their_batch_shape_because_they_depend_on_it
FAILED tests/test_sigreg_constants.py::test_the_committed_defaults_and_the_sweep_agree_with_the_reference
4 failed, 1 passed in 0.70s

### SAB 9: the sample-count factor removed again
FAILED tests/test_sigreg_constants.py::test_the_statistic_carries_the_sample_count_factor_the_reference_applies
1 failed, 4 passed in 0.76s

### SAB 10: bandwidth dropped from the search space (grid -> [1.0])
FAILED tests/test_sigreg_constants.py::test_the_committed_defaults_and_the_sweep_agree_with_the_reference
1 failed, 4 passed in 0.77s

### SAB 11: the .local exemption removed
FAILED tests/test_record_secret_guard.py::test_every_committed_record_is_clean
FAILED tests/test_record_secret_guard.py::test_a_fully_qualified_host_is_flagged_and_mdns_is_not
FAILED tests/test_record_secret_guard.py::test_the_fqdn_limb_passes_the_whole_committed_corpus
3 failed, 15 passed in 0.65s

### SAB 12: the limb never fires
FAILED tests/test_record_secret_guard.py::test_a_fully_qualified_host_is_flagged_and_mdns_is_not
1 failed, 17 passed in 0.52s

### SAB 13: the limb looks for a literal institution suffix instead of the form (.edu)
FAILED tests/test_record_secret_guard.py::test_a_fully_qualified_host_is_flagged_and_mdns_is_not
1 failed, 17 passed in 0.52s
```

**SAB 5's first attempt did not land, and that is the entry worth keeping.** It reworded the
caveat's opening while leaving "CANNOT be made here" in the same string, so the assertion still
matched: the sabotage missed the anchor the test actually asserts on, which is PROTOCOL item 15
from the sabotaging side — a sabotage tests the thing asserted, not the line it was aimed at.
Redone by emptying the branch, it lands.

## 9. Compute

Zero cluster time; no job was submitted and the clusters are closed until 7 January. Local only: one
`--smoke` PushT-2 run (~45 s wall, 4 episodes) and the measurement scripts of §4.2–§4.3, all on the
requester's M1. No `docs/BUDGET.md` row is owed — §5 lists and corrects nothing — and none was
edited.

## 10. Deviations, decisions and escalations

* **Deviations:** DEV-031 is implemented. **BUILD wrote no entry**; the entry is ORCHESTRATOR's, as
  instruction 104 §2 states.
* **Decisions used:** D-86 (the tie-break and its three caveats), D-44 (the distance/log-reward
  equivalence, which §2 makes answerable for the finals), D-87 ("the requester" throughout),
  D-88 (nothing under `_smoke/` is aggregated; the §3 verification record is a smoke record and is
  labelled one), DEV-029 (the per-method grid sizes, which §4.4 moves and which BUILD does not
  write).
* **Escalations:** none added. **ESC-022 is answered on the engineering and stays open on the
  reading**: both constants are now the reference's, and whether a baseline whose penalty is the
  reference's rather than the paper's is still "re-implemented from the paper" is the faithfulness
  question `app:impl` owns. ESC-021 is closed by D-86 and §2.3 is a consequence of that closure, not
  a reopening.

## 11. What is next, and what is blocked

* **The committed PushT-2 sweeps still cannot be selected** (§2.3). The fix is a re-run or a
  ruling; the selector is ready either way.
* **The eight SIGReg-WM records are superseded by §3** and that sweep is owed a re-run at the new
  20-configuration grid before any SIGReg-WM cell is read. Instruction 089 §1 item 3 becomes
  answerable then and not before.
* **DEV-029 and `app:common`'s sentence move by one method**, which is ORCHESTRATOR's register.
* **Nothing is trained on `data/pusht2_steps`**, and D-85's pass rule is still unwritten (§1.1).
* The ten-seed finals were not launched, no configuration was selected by hand, nothing under
  `orch/105-roihu-graph-gate` was touched, and no claim about SIGReg the method was written.

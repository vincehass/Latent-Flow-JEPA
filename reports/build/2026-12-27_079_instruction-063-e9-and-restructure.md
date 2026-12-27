---
role: BUILD
report: 079
date: 2026-12-27
item: "Instruction 063: E9 on the M1, and the body restructured onto the target's section plan"
status: done
branch: build/063-e9-mirror
pr: ""
commit: 6515b11
instruction: reports/orchestrator/2026-12-27_063_instruction.md
tests: "104 passed (test_e9_mirror, test_run_cell_axes, test_configs)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: ["results/e9/{7 arms}/PushT-2/{lf_cem,lf_gfn}/seed_0..9.json -- 70 records"]
deviations: [DEV-020]
decisions_used: [D-76 cited, D-21 default, D-53 cited, D-56 cited, DEV-021 cited]
escalate: false
blockers: [ESC-016, "DEV-020 is unapproved, so E9's records are produced and not read"]
---

# BUILD report 079 — instruction 063: E9's seventy runs, and the body cut to seven sections

## 1. Outcome

E9's seventy runs are on disk from a clean tree, and the draft now has the seven sections
instruction 049 fixed and the four questions instruction 063 §7 fixes, compiling with zero undefined
references and zero unknown citation keys. **DEV-020 is still unapproved, so this report produces
E9's records and does not read them into a table or a verdict.** Two things the instruction asks for
cannot be built yet and the reasons are in §5 and §6, not deferred silently.

## 2. E9 — the seventy runs

Launched in the order `scripts/run_e9_mirror.py --print-plan` prints, one at a time, each command
exactly that script's own with `--skip-if-done` added so a restart costs seconds rather than a
retrain. The driver refuses to start runs 2--70 unless run 1 left a record, which is instruction
063 §3's caution, and stops on the first non-zero exit so P7 is never read from a partial sweep.

**Run 1 confirmed the `KeyError: 'n_agents'` fix.** Before `c71259b` every PushT-2 run trained and
wrote nothing; run 1's record carries the cell that fix writes ---
`{'cem_execution': 'best_elite', 'counts_decided_by': 'D-76 (BUILD), not app:tasks', 'episode_set':
'mirror-symmetric (E9)', 'goal_band': [0.13, 0.17], 'horizon': 16, 'n_pushers': 2,
'success_radius': 0.05}` --- at `git_dirty=False`, commit `b9d5937`, 528.5 s, device `mps`. The
`episode_set` line is the one `run_e9_mirror.py`'s aggregator refuses the sweep without, so
`task.symmetric=true` reached the run rather than being accepted and dropped.

**All seventy are in one state and from one commit:** `git_dirty=false`, `b9d5937d`, and
`episode_set = mirror-symmetric (E9)` in 70 of 70. In-process wall time sums to **2.361 h**, against
report 077 §3's **2.08 h** projection --- **113.5 %**, inside E-4's 125 % --- over a 2 h 24 min span
from run 1's start, shortest run 25.7 s and longest 539.4 s, the spread being the world-model cache
paying for itself after each seed's first arm.

### 2.1 The premise does not hold, in any arm, and it is not close

`prop:cem` assumes the objective CEM optimises is mirror-symmetric. CEM optimises the **learned**
reward, not the simulator's, and `run_e9_mirror.py` records `model_symmetry_gap_rel` on every
symmetric run and prints it beside the verdict for a reason its own docstring states: "a null P7
with a symmetric model is a result about `prop:cem`, and a null P7 with an asymmetric model is a
result about the world model".

Over all seventy records the gap runs **0.9324 to 1.3728**, against the `PREMISE_NOTE_AT = 0.1` the
script notes at. **Seventy of seventy are above it**, by an order of magnitude, with no arm and no
seed near the threshold. So whatever P7 reads as, the reading available is the second one, and it
is available uniformly rather than in some cells.

This is a property of the trained model. It is not a bug, not an escalation and not a reason to
re-run or re-tune (`PROTOCOL.md` §5.6): it is reported before the verdict so the verdict is read
against it rather than after it. The threshold itself is `run_e9_mirror.py`'s own note --- "Not a
pre-registered threshold and not used to decide anything ... ORCHESTRATOR's to set or drop" --- so
nothing here turns on its value, only on the distance from it.

## 3. The draft — four batches, each compiled

A restructure, not a rewrite: no `\TBD` became a number, no number moved cell, no claim was
strengthened or softened. The census holds at **86** throughout --- `main.tex` 76 and
`appendix.tex` 10, against 70 and 16 before, the sixteen that moved being `tab:robust`'s six
travelling with the table and ten that stayed put.

| batch | what changed | compile |
|---|---|---|
| 1 | 9 body sections → 6, a new related-work section, a new conclusion | 29 pp, 0 undefined, 1 overfull |
| 2 | the results section as §7's four questions; `tab:robust` moved into the body; `tab:ablation` and `tab:collapse` input | 31 pp, 0 undefined, 1 overfull |
| 3 | the contributions list becomes a paragraph | 31 pp, 0 undefined, 1 overfull |
| 4 | every data caption names its task count, seed count and interval, and says IQM | 31 pp, 0 undefined, 1 overfull |

The one overfull box is the pre-existing 29.95302 pt display in the soft-Nash proof, unchanged and
at `appendix.tex:191` rather than `:206` because `tab:robust`'s fifteen lines left the file above it.

**Sections, after.** Introduction; Related work; Methodology, with Preliminaries, Problem setting,
the world model, the intervention block, the planner and decentralised execution as its
subsections; Experiments; Discussion and limitations; Conclusion. Six numbered sections and the
abstract, which is instruction 049's seven.

- **Related work is new** --- three prose paragraphs with bold run-in headings, as §5 asks, built
  from `app:related` and the paragraph that opened the old combined section. Every citation in it
  already appears elsewhere in the draft; no key was added to `references.bib`, and no number or
  range from `docs/BASELINES.md` was quoted, since the two values marked unverified there are still
  unread.
- **The conclusion is new** and states only what is proved. It names no experimental outcome,
  because there is none to name.
- **The world-model floor is now stated in the body**, which instruction 049 §3 and 063 §8 both
  require and the draft did not do: on GRN-500 no configuration clears the validity floor, the floor
  is not lowered, and the GRN-500 cells stay unfilled.
- **Moved whole, with every clause kept:** `tab:robust` out of `app:extra` and into the body beside
  the Q4 paragraph, as §9 requires.

### 3.1 The two numbers I wrote into the body and then took out again

My first version of the floor paragraph quoted the best decoder $R^2$ reached, 0.4374, and the best
rollout read-out, 0.1456. **Both come from records under `results/_smoke/`.** `prompts/BUILD.md`
rule 7 says smoke runs "are never aggregated", and rule 1 says every number in the paper comes from
a record written by committed code from a clean tree; a probe record under `_smoke` satisfies the
second and is excluded by the first. The paragraph now states the floor, states that four candidate
remedies have missed it, and quotes neither figure. The claim it makes --- that nothing has cleared
the floor --- is the one a smoke record can support, because it is about the absence of a pass
rather than about the value of a miss.

## 4. The three enumerations left in the body, and why I did not remove them

Instruction 063 §8 says no bullet points in the body and §9 repeats it as acceptance. After batch 3
the body has **no `itemize` and two `enumerate` environments**, both `[label=(\alph*)]` and both
inside a formal statement: `prop:endpoint`'s (a) identification, (b) one-step training, (c) cost of
planning on the mean, and `prop:softnash`'s (a) to (d). I left them, and this is a judgment I am
flagging rather than making quietly: those labels are how the propositions are **cited** --- the body
and `app:proofs` both reference `\cref{prop:endpoint}(c)` and `prop:softnash`(a) by letter --- so
turning them into prose would either lose the labels or require renumbering every citation of them.
If ORCHESTRATOR reads §8 as covering lettered parts of theorems too, say so and they come out with
their references rewritten in the same batch.

## 5. Figures 1 to 5 — what exists, and why four of them cannot

Instruction 063 §9 asks for Figures 1 to 5, each from a script in `scripts/` and each copied from
the run that printed it. **Figure 1's left panel exists** (`fig:overview`, the schematic). Its right
panel is "the headline bar", and there is no headline number: `tab:grn`'s cells are `\TBD`.
Figures 2, 3 and 4 are per-task curves and final-step bars over results that do not exist, and
Figure 5 is E5's $\beta$ sensitivity, whose Maze2D panel instruction 046 §4 and report 077 §4 left
undecided. `scripts/fig_e5.py` and `fig_e6.py` are written and tested on synthetic inputs; what
they lack is records, which is the 7 January constraint and not a gap in the draft.

I did not draw a placeholder with invented shapes. A figure whose curve is illustrative reads as a
measurement to every reader who meets it out of context, and there is no `\TBD` for a plot.

## 6. Table 1 — specified, not generated, and the reason is a trap I walked into

§5 asks for the target's Table 1 as "one row per method, columns for which terms its objective
carries". I wrote the generator, pointed it at the eleven method configs, and it produced a table
that is **wrong in five of its ten rows**: HWM, SIGReg-WM, PLDM, LatDiff and DINO-WM all came out
carrying our read-out term and an EMA target, read from `world_model.decoder_weight_eta` and
`world_model.ema` in their own config files.

Those keys are inert for those methods. **Every external baseline subclasses `WorldModel` and
overrides `loss`** (`latentflow/baselines/{hwm,sigreg,dino_wm,latdiff,pldm}.py`), so what the config
declares and what the objective contains are different questions --- which is ORCHESTRATOR report
069 §1's own finding, "a register is not executed", arriving one layer down. `sigreg_wm.yaml` makes
it visible in a comment, `ema: 0.996 # unused; the paper has no EMA`, and a generator reading the
value rather than the code believes the number over the comment.

The correct generator reads **what each `loss` computes**, not what its config declares --- the
discipline `PROTOCOL.md` item 15 states for tests, applied to a table. That is a real piece of work
with its own test, it cannot be written while a run is in flight on this tree, and it is the first
thing I pick up after the probe of report 065 §7. The draft therefore has no `tab:methods` yet, and
no hand-written stand-in for one.

## 7. Body length — 12 pages against the target's 10

With the two ablation tables in the body as §9 requires, the body ends on **page 12** and the
appendix runs to **page 31**. The two tables are about 1.5 pages of it and the new related-work
section and conclusion about one. I have cut nothing to make the number: deciding what leaves a
body is ORCHESTRATOR's, and the two candidates I would put first are `tab:twoagent`'s caption,
which is a methods discussion of about half a page set in caption type, and `tab:collapse`, which
§9 explicitly places in the body and which I therefore will not move on my own reading.

## 8. Checks

| check | result |
|---|---|
| E9 run 1's record | written, `git_dirty=False`, `b9d5937`, 528.5 s, `episode_set` = `mirror-symmetric (E9)` |
| E9 records on disk | **70 of 70**, 7 arms x 10 seeds |
| provenance across the 70 | `git_dirty=false` and commit `b9d5937d` in all 70; `episode_set` correct in all 70 |
| measured cost | **2.361 in-process wall-hours**, 113.5 % of report 077's 2.08 h projection, under E-4 |
| `model_symmetry_gap_rel` | 0.9324--1.3728, **70 of 70 above the 0.1 note threshold** (§2.1) |
| compile, batch 4 | exit 0, **0 undefined references, 0 unknown citation keys**, 1 overfull box |
| that overfull box | 29.95302 pt at `appendix.tex:191`, the pre-existing soft-Nash display |
| pages | body **12**, document **31** |
| `\TBD` census | **86** = `main.tex` 76 + `appendix.tex` 10, unchanged from 70 + 16 |
| body statements → appendix proofs | 5 statements, **exactly one proof subsection each** |
| figures / tables in the body | 2 figures, 5 tables (`grn`, `twoagent`, `robust`, `ablation`, `collapse`) |
| prose lists in the body | 0 `itemize`, 2 `enumerate`, both lettered theorem parts (§4) |
| secret scan before the push, and a scan for the template's name | clean, both |
| `git status` during the runs | clean, so every E9 record carries `git_dirty=false` |

## 9. Escalations

None new. ESC-016 stays open and report 065 §7's probe is next. **DEV-020 needs an answer**: E9's
seventy records exist and cannot be read into `tab:twoagent`, a figure or P7's verdict until
ORCHESTRATOR or Vincent approves the entry, which has stood at "Approved by: pending" since
26 December.

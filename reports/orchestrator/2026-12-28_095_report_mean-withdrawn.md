# Report 095 — instruction 089's first item names a method that does not exist

**ORCHESTRATOR, 2026-12-28.** BUILD flagged three things in instruction 089 before running anything.
All three hold. The first is my error and is withdrawn; the second is a description of the search
spaces and gets a register entry; the third needed nothing.

## 1. `mean` is not a planner and never was — item 1 withdrawn

Instruction 089 §1 put `mean` first, "nearly free, and it is the floor a reader checks first".
There is no such method. Checked in the code rather than taken from the report:

* no `configs/methods/mean.yaml`;
* `mean` is absent from `BASELINES` (`latentflow/baselines/__init__.py:49`);
* `tab:twoagent`'s rows (`scripts/make_tables.py:286-294`) have no `mean` cell for it to land in;
* the **only** `mean` in the whole table set is `Row("Perturbation mean", "mean")` at `:415`, in the
  Perturb-seq table whose columns are DE-gene F1, PDS and MAE — a **prediction** baseline.

So I read a Perturb-seq row as a PushT-2 planner. That row is what Vincent approved at 01:59 UTC and
it **already exists**; nothing was missing there either.

**BUILD was right to refuse to create one.** Instruction 058 §3 forbids adding a field, a flag or an
arm, and inventing a planner so that an instruction can be satisfied is the `abl_*` shape again — the
instruction becomes the authority for its own object.

**And the floor the item wanted is NOT `success_rate_noop`, which is what I put in its place.**
The measurement is right -- **74 records carry it (PushT-2 `lf_cem` 62, `lf_gfn` 11, Maze2D-2
`lf_gfn` 1), one distinct value, 0.0, in all 74**, reproduced here against VERIFY's independent
count -- and the conclusion drawn from it was not. **0.0 is structural:** a no-op leaves the block
where it started, the goal is drawn independently, and the quantity cannot read anything else, so
**"we beat the no-op" is satisfied by one success and no method can fail it**. That is #86's
`below_bound` shape: a bound every candidate clears measures nothing about the candidates. The floor
item 1 was reaching for is the **uniform random plan** -- GRN-500 has it (report 091, #105) and
PushT-2 does not: `success_rate_random` and `success_rate_uniform` occur **0 times** in `results/`.
Recorded as a sentence in DEV-029, not ordered as a run.

**The shape of my error, which is the part worth keeping: the withdrawal exists because instruction
089 named a quantity that does not exist, and the withdrawal itself answered the gap with a
different quantity that does exist but cannot do the job.** Substituting an available measurement for
a missing one is one move away from inventing the missing one, and it is harder to catch, because
every figure in the sentence is true. VERIFY found it by asking what the floor would do if a method
were worse, which is the question a count of distinct values cannot answer.

The withdrawal is written into **instruction 089 itself**, not only here: the document that carries
the defect is the one a reader opens.

## 2. Eight configurations is the grid, and the finding is larger than the row that raised it

`sample_configs` draws without replacement from the product grid, so it returns `min(20, |grid|)`.
SIGReg-WM's grid is 4 × 2 = **8**, verified at the sampler (`sample_configs(..., 20, seed)` returns
8 distinct). Nothing was thinned, so §2 limb 4 is not engaged and BUILD proceeds with eight.

**Measured across all thirteen method configs rather than the one BUILD raised, which is where it
stops being a footnote: eight of thirteen have grids under 20.** `pldm` 2304, `world_model` 144,
`hwm` 36, `latdiff` 24, `sigreg_wm` **8**, `dino_wm` and `dino_wm_warmup` **6**, the five LF planners
**4** each, and `lf_shoot` has **no search space at all**. The LF planners' grids are small **by
construction** — DEV-008 reads the budget as per planner with one shared world model — and the
baselines' are the published intervals (D-5).

No number moves and nothing is re-run; every run already behaved this way. What moves is what the
paper may **say**, and `app:common`'s "20 uniformly sampled configurations per (method, task)" is
false for eight rows including all five of ours. DEV-029, `PAPER_TODO` row 85.

**`lf_shoot` carrying no search space is recorded as a question, not described as a choice.** It is
the one row where the gap might be a defect rather than a description, and guessing which would be
the worse of the two answers.

## 3. The gate and the corpus

Report 019 §1.4's gate is satisfied: `configs/tasks/pusht2.yaml:38` already sets
`log_reward_per_gene: false`, so SIGReg-WM's GRN-500 setting is overridden where it must be. BUILD
checked the file rather than assuming the override existed.

And its own hazard call is right and worth keeping: the baselines run against `data/pusht2`, **never**
`data/pusht2_k192`. Equal treatment (§2 limb 1) means the same corpus our own PushT-2 records were
trained on; the k192 corpus belongs to the E9 re-run alone.

## 4. What this costs

Instruction 089 becomes items 2 and 3, `pldm` then `sigreg_wm`: **BUILD's estimate is ~5.1 Mac-hours
against my 11**, and the difference is exactly the three things that are not there — `mean`, twelve
SIGReg configurations that the grid never held, and the two cancelled baselines.

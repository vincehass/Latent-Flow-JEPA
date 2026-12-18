---
role: BUILD
report: 054
date: 2026-12-18
item: VERIFY 057 §2, instruction 036 §1 and §2
status: done
branch: build/034-1-esc016-probe
pr: ""
commit: PLACEHOLDER
instruction: reports/orchestrator/2026-12-18_036_instruction.md
tests: "1900 passed, 4 deselected (full suite, 605.78s)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: []
decisions_used: [D-26, D-41]
escalate: false
blockers: [ESC-016]
---

# BUILD report 054 — VERIFY 057's required fix, and instruction 036 §1 and §2

## 1. Outcome (two lines max)

Three required fixes applied: `docs/PAPER_TODO.md` row 62's demonstrator (VERIFY 057 §2), report
046 §7's count (instruction 036 §2), and a test that drives `scripts/decoder_ceiling.py` past its
loader and fails when the split is dropped (instruction 036 §1). Plus VERIFY 057 note 1.

## 2. VERIFY 057 §2 — row 62 cited the wrong demonstrator, and I agree

**The finding is right.** My measurement called `goal_directed_plan(..., epsilon=0.0)` while
`scripts/gen_maze_data.py::EPSILON` is **0.1** (D-26), so the top of the range I asked the paper to
print is a demonstrator the training data does not contain. Re-measured here over **eight
independent plan streams** on the same 100 episodes at `eval_seed` 12345:

| demonstrator | SR joint | SR\_agent | mean log-reward |
|---|---|---|---|
| **ε = 0.1** — the data's own | 0.000–0.030 | **0.060–0.125** | −27.63 … −23.73 |
| ε = 0 — noiseless | 0.010–0.040 | **0.140–0.180** | −21.70 … −19.30 |
| no-op | 0.000 | 0.015 | −35.173 |

VERIFY's own streams gave 0.075–0.135 and 0.130–0.190; mine are 0.060–0.125 and 0.140–0.180. Two
independent stream sets, two overlapping bands, same conclusion — and the single-stream 0.030 /
0.160 that row 62 printed sits in the **ε = 0** band, which is what it was.

**The clause I offered as corroboration argued the other way.** Row 62 said the committed training
split "agrees from the other direction: 0.007 joint / 0.070 per agent". The data is a 50/50 mixture
of goal-directed and uniform plans and uniform measures 0.020 per agent, so the mixture predicts

* 0.5 × (0.060 … 0.125) + 0.5 × 0.020 = **0.040 … 0.073** at ε = 0.1,
* 0.5 × (0.140 … 0.180) + 0.5 × 0.020 = **0.080 … 0.100** at ε = 0,

and the split's own 0.070 is inside the first and outside the second. The clause is **withdrawn**.
D-41's 0.147 is not independent support either: `scripts/diagnose_maze_noise.py:78` plans at
`epsilon=0.0` as well, which I should have checked before citing it as a second source.

**The second clause too.** "No episode starts inside the tolerance" is true per **episode** — 0 of
100 have every agent inside — and false per **agent slot**: 1 of 200, minimum start distance
**0.7286** against a tolerance of 1.0. The column the row is about is the per-agent one, whose no-op
floor is 3 slots of 200, so **one of those three was already home at `t = 0`**. Row 62 now says
per-episode and per-slot, with both counts.

Row 62 is rewritten with ε named on every demonstrator figure, and report 052 §3 is corrected in
place with the withdrawn clause quoted, per instruction 036 §2's rule — a figure that disagrees with
the records the report itself cites is an error in the report, not a later change of view.

## 3. Instruction 036 §2 — report 046 §7's count

§7 read *"`recompute_drift` is **0.0 in eight of twelve and −4.70e-08 in the other four**"*.
Recounted programmatically from the twelve records themselves:

```
records with recompute_drift: 12
Counter({0.0: 9, -4.6962e-08: 3})
```

**Nine at exactly 0.0 and three at −4.6962e-08.** Same conclusion — twelve consistent, the drift was
the split — and a wrong count against the report's own data. Corrected in place with the old figure
quoted.

## 4. Instruction 036 §1 — the script whose fix nothing checked

VERIFY's sabotage found that restoring the defective `load_kw` in `pca_ceiling.py` fails a test
while the same sabotage in `decoder_ceiling.py` left all 21 passing — so **the twelve records that
were wrong belong to the script with no test**. `tests/test_decoder_ceiling.py` drove `main()` only
on its exit-3 and exit-2 paths, both of which return before the loader is reached.

Two tests now drive it past the loader, built on the stub record and stub checkpoint VERIFY
specified. The checkpoint is free once the record exists: the model's own `state_dict()` is by
construction the one `load_state_dict(strict=True)` accepts.

**What they assert is not the script's text.** `extra.split_file` in the written record is taken
from the **record**, not from what was loaded, so it stays correct under the defect and is useless as
a detector — part of why the defect was invisible. `extra.provenance` comes from the loaded dataset
and `metrics.n_rows` from the rows actually scored, and those are what move.

### 4.1 The sabotage, and its failure verbatim

```
######## SABOTAGE: restore the defective load_kw in decoder_ceiling.py ########
LANDED: True
        if not chunks:
>           raise ValueError("an empty dataset has no evaluation rows")
E           ValueError: an empty dataset has no evaluation rows

scripts/supervised_reference.py:94: ValueError
=========================== short test summary info ============================
FAILED tests/test_ceiling_split.py::test_decoder_ceiling_scores_the_rows_the_split_holds_out
1 failed, 22 passed in 3.30s
```

On this shard the bare window is **empty** — `gen_grn_data.py` writes `is_train` as
`plan_index < 30_000` and every plan in the fixture is below it — so the defect surfaces as a loud
refusal rather than as a quiet wrong number. The second test pins that refusal from the other side:
a record naming no split takes exactly this path, writes **no** record, and raises.

In production the threshold falls *inside* the stored positions, so the same disagreement is partial
and the number would have been quietly wrong, which is what VERIFY 051 measured at about three
quarters of the window. The fixture makes it total on purpose: a detector that fires loudly is worth
more than one that reproduces the production failure mode exactly.

## 5. VERIFY 057 note 1 — the guard was one word wide

`test_a_whole_run_writes_a_result_with_full_provenance` was parametrised over `lf_gfn`, `lf_cem`,
`lf_shoot` — three **LF** methods — while the reason report 052 §4.1 added the `measure_latent()`
call is that an **external baseline** recorded none of the three columns. `pldm` is added to the
list; VERIFY had already measured that case at 59 s, so the cost was known before the change.

Note 2 (`apply_probe_overrides` recording `{"sampled": before}` for a key no search space owns) is
**not** actioned: it is harmless today for the two reasons VERIFY gives — `--probe-override` is
refused without a `tune.config_index`, and the probe's keys are sampled ones — and renaming a record
field that the probe's own records already carry would make those records inconsistent with the
field name for a case that cannot currently arise. Left as a note for whoever uses the flag off-grid.

## 6. One thing I noticed in the merge, flagged and not changed

`tests/test_ceiling_split.py` as it arrived from main carries **three local ruff errors** — an
unused `import numpy as np` and two `# noqa: E402` directives ruff calls unused because E402 is not
enabled in this repo's configuration. They pre-date my append (checked by linting `HEAD`'s copy of
the file through `--stdin-filename`, which reports the same three), and CI accepted them, so the two
tools disagree about `E402` rather than the file being broken. My addition introduces none. Not
fixed: changing a `noqa` that CI may need is not a lint cleanup.

## 7. State

ESC-016's probe (24608084, 24608085) is **still PENDING**, now behind ~1,566 jobs on `small-g`.
Nothing submitted.

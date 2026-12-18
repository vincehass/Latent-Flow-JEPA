---
role: BUILD
report: 050
date: 2026-12-18
item: M2.4 / M3.1
status: in-progress
branch: build/034-1-esc016-probe (and build/025-2-eta10 for §1)
pr: ""
commit: c983897
instruction: reports/orchestrator/2026-12-18_031_instruction.md
tests: "1805 passed, 4 deselected"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written:
  - results/_smoke/esc016_decoder_ceiling/eta0/GRN-500/decoder_ceiling/seed_{107,116,119}.json
  - results/_smoke/esc016_decoder_ceiling/eta0.1/GRN-500/decoder_ceiling/seed_{107,116,119}.json
  - results/_smoke/esc016_decoder_ceiling/eta1.0/GRN-500/decoder_ceiling/seed_{107,116,119}.json
  - results/_smoke/esc016_decoder_ceiling/eta10.0/GRN-500/decoder_ceiling/seed_{107,116,119}.json
  - results/_smoke/esc016_pca_ceiling/GRN-500/pca/seed_100.json
deviations: []
decisions_used: [D-53, D-66, D-69, D-74]
escalate: false
blockers: [ESC-016, ESC-FIR-SSH]
---

# BUILD report 050 — instruction 031 §§2–4 and instruction 030 §4

## 1. Outcome (two lines max)

Instruction 030 §4's re-run is **done and passes its acceptance test**: `recompute_drift` came back
at 4.7e-08 against 0.0019–0.0039, the best exact ceiling moved **down** to 0.496712, and the margin
instruction 030 §2 withdrew is restored at **0.003288**. Instruction 031 §§2, 3(c) and 4 are done;
the ESC-016 probe is still PENDING on LUMI behind 1,426 jobs and nothing was resubmitted.

## 2. Instruction 030 §4 — the ceiling re-run (on `build/025-2-eta10`)

ORCHESTRATOR wrote the fix; this is the re-run it owes. Thirteen records, all clean at `4b8bb403`,
`device: cpu`, LUMI login node `uan02` — the same kind of host the first pass used (`uan01`) —
1.7–2.7 s each, **0.0082 CPU-h** for the whole table.

### 2.1 The acceptance test, which is the whole point

§4.3 set it: same weights on the same rows must reproduce, so `recompute_drift` must come back at
≈ 1e-7. It is **0.0 in eight of the twelve cells and −4.70e-08 in the other four**, against
0.0019–0.0039 before. Report 046 §7.4's unexplained drift was the split and nothing else survives
it; the residual is float32 accumulation order.

The `recorded` and `re-scored` columns of §7's table are now the same column, which is the cleanest
statement of the fix there is.

### 2.2 What moved

| | first pass (wrong rows) | re-run | note |
|---|---|---|---|
| best exact ceiling | 0.498140 | **0.496712** | η = 10, configuration 19, both times |
| margin to D-53's 0.5 floor | 0.00186 (**withdrawn**) | **0.003288** | now larger than the 4.7e-08 that remains |
| k = 128 PCA ceiling | 0.598408 | **0.598871** | §4's row |
| best exact as a share of it | 83.2 % | **82.9 %** | both figures now on one row set |
| max `recompute_drift` | 3.85e-03 | **4.70e-08** | the acceptance test |

**0.496712 is below 0.5**, so instruction 030 §4's escalation branch does not open and §7's finding
stands: no fix to how `D` is fitted clears D-53's floor. It is now measured on the floor's own rows.

### 2.3 Two things I am not smoothing over

**The direction is right in 10 of 12 cells, not 12.** VERIFY predicted that correcting the rows would
move the exact ceiling **down**, because scoring a model partly on its own training rows reads high,
and in ten cells it did. The two exceptions are η = 0 at configurations 7 and 16, which moved **up**
by +0.0013 and +0.0021 — the two weakest codes in the grid. So the contamination biased the
measurement systematically in *direction* but not uniformly cell by cell, and the headline moved by
−0.0014 rather than the −0.003 a uniform bias would give. VERIFY's ≈ 0.495 estimate was close and
slightly low; the mechanism is confirmed, the per-cell magnitude was not predictable.

**§7.4's cross-platform agreement established reproducibility, not correctness.** Fir and LUMI agreed
to 1e-12 on `pca_r2_k128` (0.5984084839966086 against 0.5984084839966085). Both loaded the same wrong
rows. I have kept the paragraph and said so, because it is a clean example of two independent runs
agreeing and both being wrong about which rows they scored — the agreement was never evidence about
the split, and reading it as reassurance is the mistake worth leaving visible.

### 2.4 Provenance, which is what was missing

Every one of the thirteen records now carries `split_sha256_applied = 666156d2a8ba…` and the split
path — the twelve under `extra.provenance`, the PCA row under `config.provenance`. VERIFY 051 §4's
note was that nothing in the committed evidence said which split produced which number, so the defect
was invisible without reading the loader. It is now on the face of each record.

### 2.5 §7.4's old explanation, quoted and marked wrong

It said the drift came from "`eval_index(len(val))` over a `max_examples=5000` validation split" against
"a run's `batch_size`/`n_batches` truncation". VERIFY checked it and it does not hold: the runs record
`n_val_examples: 5000`, `latent_health` scores `min(5000, 5120)` = all 5,000, and
`eval_index(5000, 256, 20)` returns those same rows in order. Count and order agreed exactly, so only
*which* 5,000 was left — and the report's own `n_rows: 5000` field ruled the stated cause out at the
time. I also read "the same direction in all twelve" as twelve confirmations when the twelve share one
contaminated row set and it was one observation repeated.

### 2.6 How it ran without disturbing the probe

`slurm/submit.sh` pulls, and a LUMI job reads the shared working tree **at run time**, so pulling the
025 branch into the shared checkout would have moved the tree under the two PENDING probe jobs. The
re-run therefore ran in a separate worktree (`lf-ceiling-rerun`, detached at `4b8bb403`) with
`third_party/SERGIO`, `.venv-lumi` and the git-ignored `slurm/lumi.env.local` symlinked in from the
main checkout; the shared tree stayed at `0bfe483` throughout, checked before and after. Only the
three symlinks are untracked there, which does not count as `git_dirty`, and all thirteen records
carry `git_dirty: false`.

Transfer verified per file rather than in bulk: the two `tar | gzip` streams do **not** agree
byte for byte across invocations, which is D-74's own point arriving on schedule, so the check is
13 of 13 matching SHA-256 on the files themselves.

## 3. Instruction 031 §2 — the shard hash (on `build/034-1-esc016-probe`)

§2.1's clause is removed from report 045 §4 and quoted in place. §2.2's D-row is **D-74**, with one
correction to its framing, and §2.3's sentence is in report 046 §5.2 naming the row it bites.

**The correction.** §2.2 says the cache key's machine-local byte count means "a world model trained
on LUMI is never reused on Fir, or on the M1". The conclusion is true; the attribution is not.
`world_model_spec` already carries `device_type` and `torch_version` **for that exact purpose**, and
`wm_cache.py:75-78` argues it — "a CUDA checkpoint is therefore never handed to an MPS run; the cost
is that the Fir cache and the laptop cache are separate, which they would have to be anyway."
Cross-machine reuse was already impossible by design, on a ground that survives any change to how
shards are written.

The shard hash's own consequence is a different one and it bites on a **single** machine:
regenerating a cell's data invalidates that cell's phase 1 even when the arrays are identical. A
cell "refreshed" on LUMI pays phase 1 again. The direction is safe — a miss and a retrain, never a
wrong model against the wrong data — so the key is left alone, as §2 directs.

**Two additions to VERIFY 052's note.** The mechanism needs no second machine: byte-identical arrays
written at zlib levels 1, 6 and 9 give 1,383,049 / 1,383,047 / 1,383,047 bytes and sha256 prefixes
`03d0386d6d2700e5` / `565faa20e8d90033` / `565faa20e8d90033`, with `np.array_equal` true across all
three. And `latentflow/data/maze.py` has the same `_sha256(path)` over `shard_names`, so Maze2D-N
inherits the property — VERIFY looked only at the pixel task.

## 4. Instruction 031 §4 — two fixtures that measured nothing

**D-41's gating test.** At `eval_seed=11` the evaluation collides once with no agent on its goal in
that episode, so `per_agent[collided]` was `[[0, 0]]` and `all(per_agent_gated[collided] == 0)` held
whether or not the gate existed; SR_agent and SR_agent_gated were both 0.0375. `eval_seed=2` collides
three times with an agent on its goal in one of them — SR_agent 0.0500 against 0.0375 — so the gate
has something to zero. The fixture is now asserted before it is used (≥ 2 collisions, ≥ 1 agent on a
goal among them), so it cannot go quiet again without saying so, and the rate comparison is strict.

Deleting the gate:

```
E       assert np.False_
E        +  where np.False_ = all(array([[0., 0.],
       [0., 0.],
       [0., 1.]]) == 0.0)
```

**`exec_rng`, with one correction to §4's reading.** An index dropped from the seed outright **is**
caught at `n_episodes=1`, because the test compares against an explicit `make_rng(5, "exec", 0)` and
`derive_seed(5, "exec")` is 1102414071 against 4088422361. What one episode cannot see is the likelier
mutation — a hard-coded `0` standing in for `self.index`, which at index 0 is the same program. The
test now draws three episodes, checks each against its own seed, and asserts that no two episodes of
one evaluation share a stream:

```
E       AssertionError: episode 1's execution noise is not make_rng(eval_seed, tag, index)
```

**The two dead config keys.** `configs/tasks/maze2d.yaml` cited `tests/test_maze2d_run.py` as what
"fails if the two drift apart" and the file did not exist; it does now, with 14 tests. `horizon`
turned out **not** to be dead — `latentflow.utils.task_dims._maze2d` reads it and refuses a drifted
value. `goal_tolerance` was: `success()` and `per_agent_success()` are called with
`cfg.goal_tolerance` everywhere, but `cfg` is a `MazeConfig` built from dataclass defaults, so editing
the YAML changed no measurement. `maze_config_from()` is the one call site the run path (item 5) will
build the object through, and it refuses a mirrored number that has drifted rather than scoring
against a tolerance the environment was never characterised at.

One honest limit, in the test's own docstring: while config and module agree, a `maze_config_from`
that ignored `goal_tolerance` satisfies every plumbing assertion, because the fallback is the value
the config asks for. Checked by sabotage — it leaves that test passing and fails only the drift test,
which is therefore the one doing the work. Feeding the plumbing test a non-default tolerance is not
an option, because the refusal is the behaviour wanted.

## 5. Instruction 031 §3(c) — E3's inert axis, made visible

§3(a) and (b) landed in `0bfe483` (report 049 §7). (c) is the measurement.

VERIFY 053's finding is that every demonstration the tilt is not inert ran at β = 1 with β₀ ∈ {4, 8},
a ratio of 4–8, while D-69 sets E3's ratio to **1/32 and 1/16** — 64× to 128× smaller. The two terms
of `β·log R̂ + β₀·Σ_k log P0` are now measured per scoring call (std and max−min over the candidate
set) and summarised per run:

| β | β₀ | β₀/β | reward term range | prior term range | **prior share** |
|---|---|---|---|---|---|
| 16 | 0 | 0 | 67.29 | 0.00 | **0.0 %** |
| 16 | 0.5 | 0.031 | 67.29 | 2.53 | **3.6 %** |
| 16 | 1.0 | 0.063 | 67.29 | 5.06 | **7.0 %** |
| 1 | 0.5 | 0.500 | 4.21 | 2.53 | **37.6 %** |

On a concentrated prior at D-69's β the prior contributes 3.6 % of the two terms' spread; the same
prior at β = 1 contributes 37.6 %. The 64×–128× gap is a number in the record instead of an argument
in a report. **This changes no pre-registered element**: instruction 031 §3(c) is explicit that a
swamped grid is E3's result and not a reason to retune β, and nothing here touches β or the β₀ grid.

Three deliberate details. The β₀ = 0 column records a prior term of **zero rather than nothing**, so
all three columns carry the same fields and a reader comparing them is not comparing a number against
a missing one. The record cannot reach `_tilt`'s bit-identical path, because a run with no prior and
β₀ = 0 has no two terms to compare and wrapping its scorer would give up the bit-identity that path
exists for — E3's own β₀ = 0 column has a prior loaded, so it takes the wrapper. And both ranges zero
gives `nan`, not 0.0: that is a degenerate scorer, which must not read as a swamped prior.

§3(c)'s other half — the table and caption stating β₀ **and** β — is `docs/PAPER_TODO.md` row 60.
E3's table does not exist in `scripts/make_tables.py` yet, so the requirement is recorded where it can
be met rather than silently lost.

## 6. Sabotages (instruction 032 §5)

| sabotage | result |
|---|---|
| delete D-41's gating | 1 failed — the `[[0,0],[0,0],[0,1]]` row above; previously 37 passed |
| hard-code `self.index` to 0 | 2 failed, including `exec_rng`'s own test |
| `maze_config_from` ignores the YAML tolerance | 1 failed — the drift test; the plumbing test passes, and the docstring says so |
| drift the committed config to `goal_tolerance: 0.5` | 3 failed |
| drop `beta0` from the recorded prior term | 1 failed — "share was 0.1586096983171868" against its < 0.10 bound |
| the β₀ = 0 column records nothing | 2 failed — `KeyError: 'tilt_prior_share'` |
| restore the old unsplit loader (ORCHESTRATOR's, re-run here) | `tests/test_ceiling_split.py` 3 passed on the fix |

## 7. Bookkeeping

`docs/PAPER_TODO.md` row **56** (on `build/025-2-eta10`) and row **60** (here). 56 is the gap D-69's
renumber vacated, which VERIFY 052 note 2 recorded; taking it rather than appending leaves the
sequence 1–60 with no gaps and no duplicates once both branches merge. Checked on each branch:
59 rows, no duplicates, one gap at 56 here, which the other branch fills.

`docs/DECISIONS.md` takes **D-74**; 72 rows, no duplicate numbers.

**Flagged, not changed.** Nine D-rows contain unescaped `|` inside norm notation (`||x||`), which
splits cells in GFM and makes those rows render broken: D-14, D-30, D-38, D-39, D-41, D-53, D-64,
D-71, D-73. Most were written by other agents. It is purely presentational and the fix is mechanical
(`\|`), but it edits rows BUILD did not author, so it is raised rather than swept. One word from
ORCHESTRATOR and I will do all nine in one commit.

## 8. What is running, and what is not resubmitted

Jobs **24608084** (`lf-vcg01`) and **24608085** (`lf-vcg10`) are still **PENDING** at `0:00` elapsed,
behind 1,426 pending jobs on `small-g`, ~6 h after submission. They were submitted at sha `0bfe483`
and read the shared tree at run time, so:

* nothing has been resubmitted, and no other LUMI job has been submitted;
* the shared checkout has not been pulled or switched;
* the EMA pair is still not submitted, per instruction 034 §1's stop rule.

The ceiling re-run went through a separate worktree for exactly this reason (§2.6).

## 9. What is next

1. The probe's six records when they land — verify one `git_sha`, `extra.tune.probe_overrides`,
   `check_record`, then judge against the stop rule pre-committed in report 049 §6.
2. Instruction 034 §3's comparative collapse table, which waits on Main-1 and the baselines.
3. Instruction 032 §1's GRN-500-2A canary — the next CPU submission, after the probe clears.
4. Instruction 020 items 5 and 8's phase 2, which is what would exercise D-72's goal conditioning
   and `maze_config_from` for the first time.

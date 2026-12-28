---
role: ORCHESTRATOR
kind: report
report: 085
date: 2026-12-28
item: "The aggregator pools an experiment's arms into one cell, and both guards against it sat behind one flag"
status: done
branch: orch/085-aggregate-arm-pooling
---

# Report 085 — a cell that pools six configurations, and the flag that switched off the check

**Raised by:** the private technical report of 2026-12-28, relayed by the coordinator. **Verified
against the code and the records before any fix**, and it holds.
**Urgency:** BUILD repeats E9 tonight, which is the experiment this is about.
**Escalations:** none.

## 1. The defect

`scripts/aggregate.py` keys a cell on **`(task, method)`**. E9's seven arms are three CEM populations
× two selection rules plus LF-GFN, and **six of them declare `method: lf_cem`**. The arm is recorded
in the **path** and `load_results` keeps only the JSON, so nothing downstream can tell them apart:

```
arms on disk: cem_best_elite_pop32/128/512, cem_mean_pop32/128/512, lf_gfn — 10 records each
cells built:  ('PushT-2', 'lf_cem') -> 60 records     ('PushT-2', 'lf_gfn') -> 10 records
```

**Two guards would have caught it and both sat behind `--allow-partial`**, whose documented purpose is
"for smoke runs", i.e. an incomplete **seed** set. Measured on the records as they are:

- without the flag, it fails loudly — `seeds [0,0,0,0,0,0,1,1,...] != 0..9`;
- **with the flag, it wrote the cell out**: `n_seeds: 60`, an IQM and a seed-bootstrap CI computed
  over six objectives, `_config_hash` listing **six** entries beside one set of numbers, and `_seeds`
  holding **each of 0-9 repeated six times**.

**So the one flag a partial run needs also switched off the check that has nothing to do with
partiality.**

**The two guards are not two views of one check** (VERIFY report 110's correction of my first
write-up, which said the six hashes were the only trace). The duplicated `_seeds` list was in the
file: so the **hash** guard catches pooling that the summary would never have shown, and the
**duplicate-seed** guard catches pooling that it did show and nobody read. Two different failures of
the record, and only one of them is a reading failure.

Two further facts from the same review, each worse than the version I wrote. The pre-fix refusal
*without* the flag named the **symptom** -- a sixty-element seed list -- so it recommended the one
flag whose name says seeds are the problem: the old ordering did not merely fail to refuse, **it
pointed at the step that did the harm.** And the pooled cell's `_git_sha` holds **one** entry, so the
provenance gate passes cleanly on six objectives; nothing already in the pipeline was going to catch
this.

## 2. The fix, and what it deliberately does not do

**Mixing configurations in one cell is never a partiality question**, so it is now checked
unconditionally, and a repeated seed with it. `--allow-partial` keeps its job — an incomplete seed set
— and loses the two it should never have had. The refusal names what it found:

```
PushT-2/lf_cem: 60 records spanning 6 config hashes ['16ea7475bed0', … ] -- one cell cannot pool
several configurations. If these are arms of one experiment, they need distinct `method` values or
separate experiments; --allow-partial does not relax this.
```

**The duplicated-seed check is reported separately** even though a duplicated arm is both faults at
once, because "sixty records, six configurations" and "seed 3 appears six times" send a reader to two
different places.

**What this does not do: it does not teach the aggregator about arms.** Adding an arm dimension to the
cell key would change `summary.json`'s schema and every reader of it, including all seven tables, on
the night the tables are already blocked for two other reasons. **E9's arms aggregate correctly today
with no change at all, as separate experiments** — verified:

```
python scripts/aggregate.py e9/cem_mean_pop32 --metrics success_rate
  -> cell n_seeds 10, _seeds [0..9], config hashes 1
```

**That is the instruction for tonight's E9 re-run: aggregate each arm by its own path**, which is
what `load_results`'s `rglob` under `Path(root, experiment)` already supports.

## 3. Checks

- **Five tests**, four sabotages each asserted to land first: the hash guard put back behind
  `--allow-partial` **1 failed**, the duplicate-seed guard dropped **1**, the hash guard dropped
  entirely **2**, and the original defect restored — both new guards behind the flag — **2**. Clean:
  **5 passed**.
- Two of the five assert the flag **still works**: a three-seed single-configuration cell aggregates
  under `--allow-partial`, and a complete clean cell aggregates without it. A guard that refuses
  everything is not a fix.
- `ruff check` clean. **Two E501 lines at `:66` and `:68` are pre-existing** — verified at
  `origin/main`, where they are the same 111 characters — and are left alone; they are the record's
  own formatting, not this change's, and E501 is not in the repo's selected rule set.

## 4. The two other defects in the same report, verified and not fixed here

Both hold, and each is its own item with its own branch. Recorded here so the verification is not
repeated:

**No table cell can print.** The seven tables declare items `M2.2`, `M2.3`, `M3.1`, `M4.1`, `M3.4`,
`M4.2`; the passing VERIFY ledger holds **40** item strings and **not one of them equals** any of
those, so `passing_commits` returns `[]` for all seven and every cell is gated `\TBD`. The convention
started as bare milestone codes (`M1.1`…`M2.4` are all in the ledger) and drifted into prose
("`M2.2 shared world model (DEV-008)`"). **The fix is not to loosen the match**: three passing reports
*contain* `M2.2`, and one of them is "M2.2 VERIFY 020 notes", which checked notes and not a table —
matching on a substring would print cells on the strength of a prefix. The gate is currently doing the
right thing for the wrong reason, and the problem is that **no future report can satisfy it either**.

**`tab:collapse` cannot read Main-1.** Its ten records carry **none** of `val_effective_rank`,
`val_decoder_r2`, `val_target_effective_rank`, `val_latent_dim` — 0 of 10 for each. They are phase-2
planner records; the latent columns live on the phase-1 `world_model` records under `main1_tune/`.
This is a question of which records the table reads, not of a missing measurement.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

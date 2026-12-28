# VERIFY report 127 — PR #114, PushT-2's baseline comparison (`build/089-pusht2-baselines`)

**Head reviewed:** `874fb25`. **Verdict: PASS WITH NOTES. One required fix.** Draft gate clean.
Every figure below was measured from the committed records on this branch, not read from report 090
or from the pull request's description.

## 1. Every headline figure reproduces

| claim | measured here |
|---|---|
| SIGReg-WM `val_effective_rank` 1.370–1.469 | **1.3702 – 1.4691** across 8 of 8 |
| SIGReg-WM `val_decoder_r2` negative | **−0.0007 to −0.0006**, 8 of 8 |
| PushT-2 world model clears D-53(b) 4 of 20 | **4 of 20** |
| PLDM clears it 0 of 20 | **0 of 20** |
| success rate identically 0.0 at both baselines | **one distinct value, 0.0**, 20 of 20 and 8 of 8 |
| `config.data` null in 48 of 48 | **48 of 48** |
| 48 records, all at `4bdc7f4` | **48 records, one `git_sha`** |

The correction the pull request makes to its own report also holds. The configuration the protocol's
metric likes best is **seed 119 at `val_end_point_relative` 0.1847**, and its rank is **11.2163** —
1.58 below the 12.8 bar, so the floor rejects it. The best configuration that clears the floor is
**seed 107 at 0.3184**, **1.72× worse on the metric the protocol selects by**. The R² limb rejects
**0 of 20** (0.8789 – 0.9854). So the whole cost of the floor on this task is charged by the rank
limb alone.

## 2. REQUIRED — the campaign cannot say which corpus it trained on, and the cause is this pull request's own bug in a second field

**`data_provenance` is absent from all 48 records.** So is every field it would carry: the words
`data_provenance`, `shard_sha256`, `data_root`, `expert_best_of`, `pusht2_k192` and
`carries_o_steps` occur **0 times** across the 48 files. The only data-related field in a record is
`config.tune.data_seed`.

So the pull request's statement that `data/pusht2` appears in 48 of 48 and `pusht2_k192` in none
**is not read off these records** — nothing in them names either corpus. The statement may well be
true, and the loader does compute the provenance; but the record is what a referee, a table and a
later session read, and after DEV-025 regenerated PushT-2's data with a searching expert there are
now two corpora on disk, one of whose expert succeeds at 0.090. **Instruction 089 §7's pre-training
check left no trace in any record**, so no committed artifact distinguishes a campaign run on the
regenerated corpus from one run on the corpus it replaced.

**The cause is the defect this pull request fixes, in the same function, in a second field class.**
`scripts/run.py` has five `_write_record` call sites (1359, 1571, 1782, 1946, 2342) and assembles
`data_provenance` at **two** of them (1320 → 1359, 2315 → 2342). The 48 records carry
`cell, device_report, episodes, goal_conditioning, phase2_curves, timing, tune, wm_history_tail`,
which is the `extra` of sites **1571 / 1782 / 1946** exactly — the three that never write it. The
new docstring describes the selection-key version of this precisely: four paths "once wrote
`extra["tune"] = tune_record` and stopped there". `data_provenance` is the same sentence with
another name in it.

**This reaches two pull requests I passed last night.** `carries_o_steps` — added in #109 and #111
so that "can this corpus feed D-85's multi-step term" is answerable from a record — lives **inside**
`train_data.provenance`, so on three of five save paths it is silently absent. The field was added
and the path that will not carry it was not checked, mine included.

**Required:** move `data_provenance` into `_write_record` beside `record_selection_keys`, so the one
writer this pull request establishes carries both, and pin it the way §3 asks. Not "add the key to
three more sites": the point of the new function is that a sixth task cannot reach around it.

## 3. NOTE — the writer's body is observed by no test, so the fix itself is undefended

`tests/test_selection_keys_every_task.py` is in two halves and its docstring is right that either
alone passes while the defect is live. Both together also pass while the **fix** is removed.

Sabotages, each with its anchor count asserted first, baseline 30 passed over the new file and
`tests/test_tuning.py`:

| sabotage | result |
|---|---|
| a direct `save_result` call restored at the three task sites (the pre-PR state) | **1 failed**, 29 passed |
| `_write_record` stops calling `record_selection_keys` | **30 passed** |
| the `episode_seed is not None` guard inverted, so the `--phase1-only` sweep gets keys too | **30 passed** |

`_write_record` is named in **no test file** in the repository. The behavioural half calls
`record_selection_keys` directly; the structural half parses `main()` for direct `save_result`
calls. The two meet at a gap the width of the body between them: the line that applies the fix, and
the guard whose `episode_seed=None` case the docstring argues at length, are each asserted by
nothing. This is #99's shape — a guard a grep makes look covered — and the structural half is doing
the work a reader would credit to the whole file.

The first sabotage is the one that matters and it lands, so the file's central claim is sound. The
recommendation is narrow: one test that calls `_write_record` with each task's shape and asserts
the keys appear for an episode set and not for the sweep.

## 4. ADDITION — the floor's two limbs swap roles between the two tasks

Worth stating wherever D-53(b) is discussed, because it is a property of the floor rather than of
either task. On GRN-500, the best arm in the corpus (`decode_online_eta1.0` at full budget) **clears
both rank floors at all three seeds** — 14.68 / 13.58 / 14.93 — and is refused by the decoder R²
limb at 0.4189 / 0.4018 / 0.4374 against the 0.5 bar. On PushT-2 the two limbs are exactly
reversed: **R² rejects nothing** (0.8789 – 0.9854 across all 20) and the rank limb does all the
refusing. The thresholds 0.1·d and 0.5 were set once and are not calibrated against each other, so
which limb binds is decided by the task's decoding difficulty rather than by the latent's health.
That is the general form of F-15, and PushT-2 is now its second independent instance.

## 5. The ESC-021 tie-break reproduces on these records, and its scale is the caveat

Measured here, which also corrects my own report 122: `mean_log_reward` is present in 20 of 20 PLDM
and 8 of 8 SIGReg-WM records and takes **20 and 8 distinct values**, so D-43's tie-break is
writable. `mean_log_reward_noop` reads **−0.023048** at every record, and **8 of 20** PLDM and
**5 of 8** SIGReg-WM configurations beat it. So unlike `success_rate_noop` it is a floor a method
can fail, and report 122's sentence about PushT-2's floors was wrong about this one.

**The caveat that must travel with it:** the whole range of the quantity across all 28 baseline
records is **−0.023462 to −0.022788**, a span of **6.74e-4**, and the no-op floor sits inside it.
One seed per configuration. A tie-break that discriminates is not thereby a tie-break that means
something, and this one separates configurations over 0.07 % of the quantity's magnitude.

## 6. My own instrument, disclosed

The first run of this neighbourhood gave **1 failed** on
`tests/test_tuning.py::test_run_py_applies_the_configuration_halves_the_budget_and_checks_the_seed`,
and it was mine, not this branch's. The review container's editable install of `latentflow` pointed
at another worktree pinned at `85f2c99`, early December, so every test that shells out to
`scripts/run.py` — **ten test files** — imported a three-week-old library, while in-process imports
resolved correctly from the working directory. The failure was an `ImportError` on
`record_selection_keys`, i.e. the branch's own new function, which is exactly the signature of this
fault and not of a defect. Remapped; the neighbourhood then reads **103 passed**.

Recorded because it is a false-negative generator for any sabotage validated through a subprocess
test, and because the symptom reads as "the pull request broke the runner".

One further run was voided by my own hand: I restored the sabotaged file while a wider suite was
still reading the tree, so that result is not quoted here. §3's claim rests on the three sabotages
above and on `_write_record` appearing in no test, which is a property of the tree rather than of a
run.

---

# Addendum — §2's required fix verified at `25c057c`, and the gap's true size

**Closed.** `data_identity` is assembled once at `scripts/run.py:1165`, after the task dispatch, and
merged into `extra` inside `_write_record` at `:688`. It is a **keyword-only parameter with no
default**, so a sixth caller raises rather than writing a record that cannot name its bytes, and it
is passed at all five sites. `anonymise_path` is applied to the root, which is the right instinct
for a field that is about to be committed to a public repository.

Sabotages, baseline **21 passed** over `tests/test_record_data_provenance.py`,
`tests/test_data_identity.py` and `tests/test_selection_keys_every_task.py`:

| sabotage | result |
|---|---|
| the helper stops merging `data_identity` | **3 failed**, 18 passed |
| the parameter acquires a default | **1 failed**, 20 passed |
| one of the five callers drops the keyword | **2 failed**, 19 passed |

**My own neighbourhood was wrong first time and the error is the one this project keeps making.** I
ran the two files named in the handover and read **16 passed** with the default-acquiring sabotage
applied, which would have been reported as the signature guarantee being undefended. The assertion
that catches it is `tests/test_data_identity.py:128` — `params["data_identity"].default is
inspect.Parameter.empty` — in a third file I had not run. `grep -rln data_identity tests/` names
both files in one command, which is report 120's replacement practice exactly: **grep the symbol and
run every file that names it, rather than choosing the neighbourhood from what the objective, or a
handover note, happens to mention.** Third instance this week, first one where the list I trusted
came from another session rather than from my memory.

**The gap is larger than §2 said, and the corrected figure should travel with the fix.** Across the
whole corpus on this branch:

- **1,472 records carry a `git_sha`, and `config.data` is non-null in 0 of them** — the field has
  never held anything, on any task, in the project's history.
- **`extra.data_provenance` sits on 71**, and every one is a GRN task: GRN-500 **47**, GRN-40 **13**,
  GRN-60 **11**.

So **1,401 of 1,472 records cannot name the bytes they consumed**, and the 48 reviewed here are a
small part of it. One consequence to state plainly: this fix cannot repair the existing records. The
48 PushT-2 baseline records stay unable to say which corpus they trained on, and the only remedies
are a re-run or a separate note recording what was used, on the authority of whoever ran it.

(The handover's wording, "`config.data` is null in 0 of 1,423", inverts its own measurement; the
sense that matches both of our numbers is null in **all** of them. My denominator is 1,472 on this
branch against 1,423, which is this branch's 48 new records plus one — stated because a count
without its revision is how two sessions spend an hour on a one-unit gap.)

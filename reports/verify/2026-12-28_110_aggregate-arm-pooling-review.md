# VERIFY report 110 — PR #99, `orch/085-aggregate-arm-pooling`

**Verdict: PASS WITH NOTES. Two required fixes.** Reviewed at `32a7f09`, branched from `5f54095`.
Draft gate clean. Every figure below was measured on the records, not read from instruction 085.

## 1. The defect reproduces exactly, and the cell is worse than the report says

Counted over `results/e9/` independently of the instruction: **70 run records, and the key
`(task, method)` puts 60 of them in one cell.** `method` is `lf_cem` in 60 records and `lf_gfn` in 10;
the seven arms are distinguishable only by path (`cem_{best_elite,mean}_pop{32,128,512}` and `lf_gfn`,
ten records each), and `load_results` keeps the JSON, not the path. The 60 carry **six distinct
`config_hash` values**, one per arm, which is sound: `config_hash` is taken over the whole config dict
and `validate_record` refuses a record whose hash does not match its config, so two arms that differ in
the config cannot share a hash.

Running `scripts/aggregate.py e9 --allow-partial` on main (`489723a`) **writes
`results/e9/summary.json`** with the pooled cell: every metric block carries `n_seeds: 60` with an IQM,
`ci_low`/`ci_high`, `mean` and a 60-element `per_seed`, over six objectives. On the branch, both with and
without the flag, it exits with the pooling message and **writes nothing** — and it exits before any
bootstrap, so the refusal is also two minutes cheaper than the damage was.

## 2. REQUIRED — the guard this PR moved is defended by nothing, and a grep makes it look covered

The PR's thesis is that the three checks were wrongly coupled and must be weighed separately. Having
separated them it adds tests for the two new ones and leaves the third, the pre-existing seed-completeness
guard, with no test anywhere.

Measured: replace `scripts/aggregate.py:62`'s `if not args.allow_partial and seeds != list(EVAL_SEEDS):`
with `if False:` and the suite reports **130 passed, 6 skipped** across
`tests/test_aggregate_cell_integrity.py` and `tests/test_make_tables.py` together. Nothing goes red.

**The reason it looks covered is the part worth keeping.** `grep '!= 0\.\.9'` hits two sites —
`scripts/aggregate.py:62` and `scripts/make_tables.py:630` — and
`test_make_tables.py::test_a_cell_missing_a_seed_is_tbd` asserts that exact string. It is asserting
`make_tables.py`'s copy, a **different implementation in a different file** that marks a cell `\TBD`
rather than exiting. **So the same rule is implemented twice with the same message text, one copy tested
and one not, and the untested copy is the one this PR rearranges.** That is the two-hand-maintained-copies
shape closed in `scripts/run.py` two hours ago, in a second place.

Fix: one test that `aggregate.py` exits on an incomplete seed set **without** the flag and accepts it
**with** the flag. It costs three lines and it also pins the flag's documented purpose, which is the
premise the whole PR rests on — at present that premise is asserted in a docstring and in a help string,
and nothing measures it.

## 3. REQUIRED — "the only trace was `_config_hash`" is false, and the true trace changes the reading

The comment landed at `scripts/aggregate.py` says the only trace of pooling was *"`_config_hash` quietly
listing six entries beside one set of numbers"*. The written summary also carries

    "_seeds": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, ... 9, 9, 9, 9, 9, 9]

— sixty entries, each of seeds 0–9 repeated six times. That is a **more** direct trace than six opaque
hashes, and it is the first field a reader auditing a cell would look at.

The consequence is not cosmetic. It means **the two new guards are not two independent checks on the same
fault**: the hash guard catches pooling that the written summary would not have displayed, while the
duplicate-seed guard catches pooling the summary **did** display and nobody read. Worth saying in the
comment, because the next reader is being told to look at the wrong field.

Also measured, and it belongs beside this: the pooled cell's `_git_sha` holds **one** entry
(`b9d5937`). **The provenance gate passes on a cell pooling six objectives** — one commit, and a
`git_sha` check cannot see an arm. Nothing in the existing apparatus was ever going to catch this.

## 4. Additions, not fixes

**The pre-fix error message pointed at the flag that caused the damage.** On main without the flag the
exit is `PushT-2/lf_cem: seeds [0, 0, 0, 0, 0, 0, 1, 1, ...] != 0..9` — a sixty-element list naming the
**symptom**. A reader who meets that, and who knows E9's seeds are complete, reaches for the one flag
whose name says the seed set is the problem, and that flag then produced the pooled summary. So the old
ordering did not merely fail to refuse: it **recommended** the step that did the harm. The new ordering
puts the cause first and says in the message that the flag does not relax it.

**The guard ordering is right and should stay.** With both faults present, the hash guard fires and the
duplicate-seed guard does not, which is the correct priority: six configurations is the cause, each seed
six times is the consequence, and a reader sent to the seed set will look for a missing run.

**The mapping subscripts rather than defaults.** `r["config_hash"]`, `r["seed"]`, `r["git_sha"]` are all
direct subscripts, so a record missing one raises instead of pooling under `None`.

## 5. Sabotages

Each applied with a match assertion first, so a sabotage that sabotaged nothing cannot read as a guard
that defends everything. Baseline **5 passed**.

| sabotage | result |
|---|---|
| hash guard removed (`if False:`) | **2 failed**, 3 passed |
| hash guard put back behind the flag | **1 failed**, 4 passed |
| duplicate-seed guard removed | **1 failed**, 4 passed |
| duplicate-seed guard behind the flag | **1 failed**, 4 passed |
| seed-completeness guard removed | **5 passed** — see §2 |

The two behind-the-flag sabotages are the ones that matter, because they are the state of the code before
this PR, and both go red on the test whose name says so.

## 6. On the two defects §4 defers, which I have not verified

Instruction 085 records two further defects as verified and deliberately unfixed — that no table cell can
print because no table's milestone item matches any item string in the passing ledger, and that
`tab:collapse` reads Main-1, whose records carry none of the latent keys. **I have measured neither, and
this report's verdict covers neither.** They each need their own branch and their own report, and the
second is now partly dated: the latent columns were wired on `main` at `489723a`, so the gap is the ten
existing records rather than the runner, and it closes when Main-1 is re-run.

Declining to loosen the item match is the right call. One passing report containing `M2.2` checked notes
and not a table, and a looser match would let it certify one.

## 7. Not in scope, and the reason is this report's own §2

I did not re-run the full suite at this head. The diff touches one script, one new test file and one
report; the suite was run in the two combinations that bear on the change, and CI is the merge gate.

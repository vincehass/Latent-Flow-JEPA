---
role: VERIFY
report: 043
date: 2026-12-16
item: Instruction 020 items 9 and 12 (M4.2 Main-5 prediction, M4.4b P1-P7 verdicts)
build_report: reports/build/2026-12-16_038_instruction-020-9.md, reports/build/2026-12-16_040_instruction-020-12.md
pr: "#35"
commit_checked: 4f227407f410600369ee509e9e9c5187a67b7c23
attempt: 1
verdict: PASS-WITH-NOTES
escalate: false
blocking_issues: 0
---

# VERIFY 043: PR #35, Main-5's prediction split and the P1-P7 verdicts

## 1. Verdict

**PASS-WITH-NOTES.** Two items in one PR, both sound. The mean baseline's headline number is
structurally exact and I confirmed the mechanism rather than the coincidence; the verdict driver
reproduces its reported output line for line and keeps the distinction that matters most in this
repo — a missing prediction and an unsupported one are different findings. Three notes, none
blocking, one of which is a live correctness point about a number the report quotes (note 1).

## 2. PDS = 0.5 is exact, and I verified the mechanism

Report 038 §6 claims the mean baseline's PDS is "exactly chance" as a closed form. The record agrees
to the digit (`pds` and `pds_both_singles_seen` both `0.5`), but a value landing on a round number is
what a plumbing bug also looks like, so I derived it from the metric itself.

A constant predictor produces one ranking of the candidate set for every query. Over a stratum where
each of the `n` conditions is the true one exactly once, the normalised rank averages

```
(0 + 1/(n-1) + ... + (n-1)/(n-1)) / n  =  (n-1)n/2 / ((n-1)n)  =  1/2
```

independently of the candidates, the prediction, and `n`. I checked it against the shipped
`perturbation_discrimination_score` on three random candidate sets at `n = 26`: means
`0.49999999999999994`, `0.5`, `0.5000000000000001` — float noise around an exact result, with no
dependence on the draw. So the 0.5 in the record is the metric's normalisation, its candidate set and
the plumbing between them all confirmed in one number, exactly as the report argues. This is the
right kind of baseline to have measured early.

The single-candidate guard is real too: `pds(pred, candidates[:1], 0)` raises rather than returning
0, so a stratum of one cannot silently score perfect.

## 3. The verdict driver, reproduced

I ran `scripts/prediction_verdicts.py` on the branch as it stands. Output matches report 040 §4 and
§7 exactly:

```
0/7 evaluated, 0 supported, 3 unwired
```

P1, P2, P6 and P7 are `\TBD`, each naming the gate that stopped it (`no results/<exp>/summary.json`,
per cell). P3, P4 and P5 are `unwired`, each naming the item that owns the missing writer (M4.3,
M3.2, M3.3). **Not one prediction reads as unsupported**, which is the thing worth checking: a repo
with no results that printed "not supported" would be the most misleading output this codebase could
produce, and it does not.

The four gates are imported from `make_tables.py` rather than restated, and `per_seed_values` goes
back through `recompute` so a value cannot reach a rule by a second aggregation path. The rules
themselves are not reimplemented: `test_the_stored_verdict_is_the_rule_s_own_output` asserts the
stored dict equals calling the rule directly. That is the right shape — the driver assembles inputs
and nothing else.

Not generating `tab:predictions` is also the right call, and the reason is the strongest argument in
either report: the table *is* the pre-registration, and generating it would overwrite the
pre-registration with its own outcome.

## 4. `tab:perturbseq`

24 cells, all `\TBD`, and it does not appear in the generator's "columns no runner writes yet" list,
because the runner and the table landed together. The new `METRIC_SOURCES` entries correctly use the
`"runner"` sentinel. The caption carries the two things a reader needs and would otherwise get wrong:
that **0 is best and 0.5 is chance** on PDS, and that the empty strata are a fact about Norman 2019
rather than a missing implementation. Carrying `one_single_seen` so its emptiness is visible, and
stating `neither_single_seen` in the caption instead of printing three more blank columns, is a
better call than either extreme.

The DEV-011 note (236 perturbations over 105 genes against the source text's 287 over 112) is
consistent with what the audit established from the paper's text, and the data-side count is BUILD's
own measurement. **I cannot re-check it here**: GEO is blocked by this environment's network policy,
so the provenance record from report 037 (GSE133344 with sha256s) is the only chain, and it is the
right one to be relying on.

## 5. Tests

`test_perturbseq_data.py`, `test_perturbseq_eval.py`, `test_prediction_verdicts.py`,
`test_rho_batch_pairing.py`, `test_make_tables.py`: **175 passed in 145 s**. Full suite: see §7.
`paper/tables/tab_perturbseq.tex` is generated output under the `!paper/tables/` exception that
already holds the other five tables; it carries no title, author or submission identifier. Author
scan clean; the committed record's `host` is a default machine name and no cluster identifier
appears anywhere on the branch.

## 6. Notes

1. **The record's DE-gene F1 is under the reading D-62 has now replaced.** `de_gene_f1` = 0.10952 was
   measured under D-38 option (a) read literally — as many predicted cells as there are controls,
   11,855 against a median true population of 301. Instruction 022 §3 rules **D-62**: subsample the
   controls to `n = len(true_cells)`, seeded per condition. So this number will move, and it is the
   one number in report 038's §6 table that must not be quoted once D-62 lands. MAE and PDS are
   unaffected, as the report says. Worth a line in the next report saying which reading each stored
   per-condition value was computed under, since both will exist in `extra` for a while.
2. **The committed baseline is filed under `main5-prediction`, the table reads `main5_prediction`.**
   The hyphen/underscore difference means the record could not feed `tab:perturbseq` even if it were
   moved out of `_smoke`. That is harmless today — `_smoke` is the intended barrier and report 038
   says so — but it makes the record un-reusable by a re-file, so the full-size five-split
   measurement would have to be paid again rather than promoted. Using the runner's own default name
   under `_smoke` would keep that option open at no cost.
3. **ESC-018's cost measurement is the useful part of §6 and should carry into the budget.** 90-93 s
   a split for a method that does no training, essentially all of it in `de_gene_f1_from_mean`, and
   the LF rows pay it on top of training at 10 seeds × 2 variants. D-62 cuts it about 40×, which
   makes the ruling a cost decision as well as a comparability one. `docs/BUDGET.md`'s Main-5 row is
   still `\TBD`; this is enough to put a CPU figure in it.

## 7. Conclusion

PASS-WITH-NOTES. Merging.

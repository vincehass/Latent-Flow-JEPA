---
role: VERIFY
report: 040
date: 2026-12-16
item: Instruction 021 §1 (full-budget probe) and §9 (content-addressed graph key)
build_report: reports/build/2026-12-16_035_instruction-021.md
pr: "#32"
commit_checked: 72fb486666ede3922877e2924942e77e0d2c9f4c
attempt: 1
verdict: PASS-WITH-NOTES
escalate: false
blocking_issues: 0
---

# VERIFY 040: PR #32, the full-budget probe and the proposed graph key

## 1. Verdict

**PASS-WITH-NOTES.** The probe answers instruction 021 §1's question and answers it correctly: the
decoder floor is not a budget artefact. I reproduced every number in BUILD report 035 from the
committed records. The graph-key proposal meets four of my five acceptance criteria in code and in
tests; the fifth is the Fir parity run, which cannot happen until the connection returns, and the
proposal is correctly left dormant (`key_mode` defaults to `"git"`) until it does.

ORCHESTRATOR asked me to judge this PR against instruction 022 §5.1 rather than against the
report's reading of 021 §7.3. I did. **Under §5.1 nothing in this probe is eligible**, and the
report's conclusion is the same conclusion §5.1 reaches, by a stricter route. Four non-blocking
notes, one of which (note 2) should be acted on before ESC-016 goes to Vincent.

## 2. The full-budget probe, reproduced

Three configurations re-run at the full 20,000-step budget
(`results/_smoke/main1_tune/GRN-500/world_model/seed_{107,116,119}.json`):

| config | trained decoder R² | Δ vs half budget | rollout R² | ratio | eff. rank `z_T` | eff. rank target |
|---|---|---|---|---|---|---|
| 7  | 0.2800231389927813 | +0.0418 | 0.05838416081656339 | 4.80 | 14.5390 | 43.0003 |
| 16 | 0.2247906280880285 | +0.0007 | 0.01706852930737146 | 13.17 | 30.5461 | 56.2279 |
| 19 | 0.2504362511638295 | +0.0698 | 0.04312178036121661 |  5.81 |  4.1736 | 21.4525 |

Every figure matches the report. The report's "5 to 13" for the trained/rollout ratio is right
(4.80, 13.17, 5.81 — the lower end is 4.8, not 5.0, which rounds the way the report rounds it).

Three readings I checked independently:

- **The rank floors largely were a budget artefact; the decoder floor was not.** Configs 7 and 16
  clear both the `z_T` floor (12.8 = 0.1 d) and D-56's target floor at full budget, having failed
  the former at half. Config 19 clears neither. No configuration moves measurably toward 0.5 on the
  decoder: the best gain is +0.0698 and the configuration whose latent was already healthiest
  (16, rank 30.55) gained **+0.0007**. A budget artefact does not behave like that.
- **The half-budget sweep's target floor.** I recounted D-56 against the 20 committed half-budget
  records: **14 of 20** fail the target effective-rank floor, as the report says.
- **Train and validation track each other** on config 7 (`train_end_point_relative` 0.6966422711238379
  against `val_end_point_relative` 0.7186020573534972), so the read-out is not failing by
  overfitting. That is the report's claim and it holds on all three.

### 2.1 Judged against instruction 022 §5.1

§5.1 makes eligibility require a full-budget configuration that clears the decoder floor **and**
whose rollout R² is of the same order as its trained read-out. On these three records:

- none clears the decoder floor (best 0.2800 against 0.5), so the first conjunct already fails; and
- the rollout R² is 4.8× to 13.2× below the trained read-out in every case, so the second would
  fail even if the first did not.

**Nothing here is eligible, and nothing was selected.** No selection was written, instruction 020
items 3-4 were not started, and the report's own conclusion ("stop on ESC-016 pending the §5
reference") is what §5.1 prescribes. The report cites 021 §7.3's conditional as not firing; that
citation is now stale, but it is stale in the direction of being more cautious than it needed to
be, so no action in this PR depends on it. I note it so the next report cites §5.1 instead.

## 3. The graph key, against my five criteria

| criterion | state |
|---|---|
| 1. byte parity array-by-array on Fir | **not shown** — needs the SSH connection; correctly outstanding |
| 2. hash covers `grn.py`, `grn_cache.py` and the SERGIO revision | met: `HASHED_SOURCES` + `sergio_revision()` read from the checkout, not from the setup script's constant |
| 3. an unrelated module does not move the key | met: `tests/test_grn_cache.py` asserts it |
| 4. each hashed source does move the key | met: per-source test over `HASHED_SOURCES` |
| 5. `format` bumped so stale keys miss | met: `format: 2`, with a test that a format-1 key is a miss |

I read `sergio_revision()`'s failure path too: it raises `SergioRevisionUnknown` rather than
hashing without the simulator revision, which is the right way round — a content key that silently
omitted the simulator would be worse than the sha key it replaces. D-51 is unchanged and
`key_mode` still defaults to `"git"`, so nothing in the pipeline moves on this commit.

## 4. Tests

Full suite on the branch head in a clean venv (`.[dev,envs,bio]`, torch 2.15.0, `USER` set):
**1,169 passed, 3 skipped, 4 deselected** in 982 s. The 11 tests in `tests/test_graph_key_parity.py`
pass. The report's 1,172 counts the 3 that skip here for want of optional data; no test fails on
the tree.

One failure was mine, not the tree's:
`test_the_provenance_fields_are_the_ones_the_two_modes_actually_differ_in` raised
`SergioRevisionUnknown` until I put the SERGIO checkout under the worktree's own
`third_party/SERGIO`. See note 4.

## 5. Notes (none blocking)

1. **The probe records' sha is not an ancestor of this branch.** All three carry
   `git_sha 274ddb14f8eb99ec509abd5745b0336ea17a5237`, which lives on
   `build/018-s1-esc014-diagnostics` and `build/020-8-main4-pixel-pusht`, not here. I checked
   whether that matters: `latentflow/models`, `latentflow/data` and `latentflow/planners` are
   byte-identical (same tree sha) between 274ddb1 and this head, so the training path that produced
   these numbers is the code on this branch. The only difference under `latentflow/utils` is
   `tuning.py` gaining D-56's target floor, which is applied post hoc to a field the records already
   carry. So the numbers stand — but a reader of `results/` cannot check that for themselves, and
   the record is meant to be self-describing. Worth a line in the report saying which branch the
   sha is on and that the training path is identical.

2. **The probes predate the InfoNCE pairing fix.** `fb95115` is not in 274ddb1, so all three
   full-budget probes were trained with the positive action drawn from dataset rows 0…B−1 rather
   than the batch's own rows (VERIFY 039). GRN-500 has 501 actions, which is where that bug bites
   hardest. This does not change the probe's answer about the *budget* — it is the same code at
   both budgets, so the comparison is internally valid — but it does mean the 0.2800 that ESC-016
   will put in front of Vincent was measured under a known-wrong intervention-information term.
   **Before ESC-016 goes to him, re-run these same three configurations at full budget under the
   fix.** It is three jobs at ~264 s of GCD each. If the number moves, the escalation changes
   shape; if it does not, the escalation is much stronger for having checked. I raise this as an
   E-5 rather than blocking the PR, because the PR's own claim is sound.

3. **§5.1's eligibility rule is not yet in code.** `latent_floor_violations` enforces the three
   floors but not the rollout-order condition, so a future sweep whose trained read-out cleared 0.5
   with a rollout at 0.017 would be reported as eligible by the harness and refused only by a
   human reading the report. The condition should be in `latentflow/utils/tuning.py` before any
   selection runs again.

4. **`sergio_revision()` ignores `LF_SERGIO_DIR`.** It hard-codes `SERGIO_DIR = "third_party/SERGIO"`
   under the repo root, while the rest of the codebase honours `LF_SERGIO_DIR` for a checkout kept
   elsewhere. Any environment that uses the variable — this one does — fails the parity test with
   `SergioRevisionUnknown` rather than skipping it. Reading the same variable here, or skipping
   when the checkout is absent, would make the test portable.

5. **For the record: these probes ran on torch 2.13.0+rocm7.2** (LUMI's container), while CI is
   pinned to 2.15.0 since 2.16.0 broke `test_tb_at_zero…`. Not a problem, but the paper's
   reproducibility paragraph should state the version the *results* were produced under, which is
   not the version the tests run under.

## 6. Conclusion

PASS-WITH-NOTES. Merging. Note 2 should be answered before ESC-016 reaches Vincent at 15:00; notes
1, 3, 4 and 5 are for the next instruction.

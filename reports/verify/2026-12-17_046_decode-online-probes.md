---
role: VERIFY
report: 046
date: 2026-12-17
item: Instruction 023 §3 (D-64, the decode_online probes)
build_report: reports/build/2026-12-17_044_instruction-023-3.md
pr: "#38"
commit_checked: 999d2ad64cc688d5203d4d4dfdf4c99b6acad2ab
attempt: 1
verdict: PASS-WITH-NOTES
escalate: true
blocking_issues: 0
---

# VERIFY 046: PR #38, D-64's six probes

## 1. Verdict

**PASS-WITH-NOTES.** The term is implemented exactly as D-64 specifies, the six records reproduce,
and report 044's four findings all hold — including §5.3, which ORCHESTRATOR asked me to check. The
conduct is right too: BUILD declining to probe η = 10 unasked is rule 5 applied correctly.

Three notes. Note 1 is the one I would act on: **the conclusion "the term misses the floor" is not
what this evidence supports — "the pre-registered grid does not reach the floor" is**, and the
difference is three runs. Note 2 closes one branch of instruction 024 §2 for free.

## 2. The term, checked rather than read

- **`eta = 0` is bit-identical.** Two builds at `decode_online_eta=0.0` give the same loss to the
  bit, and `logs` carries no `decode_online` key at 0 and does at 1. Guarding on `!= 0.0` rather
  than adding `0.0 * term` is right for the reason the comment gives: a multiply by zero still
  builds the graph and still backpropagates through the encoder.
- **The gradient reaches the encoder**, which is the entire point of D-64. Backward from the new
  term alone on a real `WorldModel`: `encoder` 20.85, `decoder` 6.36, and exactly 0 on predictor,
  target_encoder, action_embed and critic. Set beside the old term's measurement (report 045 §2:
  all mass on `decoder`, 0 on encoder), that is the mechanism D-64 was built to open, opened.
- **`D` is shared, not duplicated.** One decoder parameter tensor; `val_decoder_r2` keeps measuring
  the same read-out on the same target, so the floor's numbers stay comparable with reports 032
  and 035.

`tests/test_decode_online.py` + `tests/test_configs.py`: **86 passed in 70 s**. The new
`decode_online_eta: 0.0` line in all eleven method configs is covered by `test_configs.py`.

## 3. The six records, reproduced

| cfg | η | decoder R² | rollout R² | eff. rank | target rank | `rel` |
|---|---|---|---|---|---|---|
| 7 | 0.0 | 0.2800 | 0.0584 | 14.539 | 43.000 | 0.7186 |
| 7 | 0.1 | 0.2960 | 0.0710 | **1.516** | **2.270** | 0.6325 |
| 7 | 1.0 | 0.4189 | 0.1429 | 14.680 | 35.672 | 0.6065 |
| 16 | 0.0 | 0.2248 | 0.0171 | 30.546 | 56.228 | 0.6407 |
| 16 | 0.1 | 0.2787 | 0.0475 | **1.443** | **2.121** | 0.6496 |
| 16 | 1.0 | 0.4018 | 0.1406 | 13.584 | 32.147 | 0.6057 |
| 19 | 0.0 | 0.2504 | 0.0431 | 4.174 | 21.453 | 0.8129 |
| 19 | 0.1 | 0.3692 | 0.1010 | 6.297 | 15.874 | 0.5872 |
| 19 | 1.0 | 0.4374 | 0.1456 | 14.927 | 38.937 | 0.6412 |

Every figure matches report 044. All six records carry `git_sha 2430c2ac` with `git_dirty: false`,
and that commit is this branch's second. Monotone in η on both read-outs, six of six, as claimed.
Finding 4 holds too: `rel` is better with the term in five of six runs, so decodability is not being
bought at the cost of D-18's own metric.

**§5.3 is confirmed, and the shape of it matters.** Configurations 7 and 16 do lose almost all rank
at η = 0.1 while `val_decoder_r2` rises. BUILD's "a small weight does this and a large one does not"
is exactly right and worth keeping in those words: rank **recovers** at η = 1.0 (1.516 → 14.680,
1.443 → 13.584), so this is a non-monotonicity in η, not a cost of the term. Read as "the term
collapses the representation" it would argue against D-64; the data at the weight that matters
argues the other way. BUILD declining to explain it on three configurations is the right call.

## 4. One thing nobody has said

At η = 1.0 the three configurations **converge**, from very different starting points:

| | cfg 7 | cfg 16 | cfg 19 |
|---|---|---|---|
| eff. rank, η = 0 → 1.0 | 14.5 → 14.7 | 30.5 → 13.6 | 4.2 → 14.9 |
| decoder R² | 0.280 → 0.419 | 0.225 → 0.402 | 0.250 → 0.437 |
| rollout R² | 0.058 → 0.143 | 0.017 → 0.141 | 0.043 → 0.146 |

Three configurations whose effective ranks spanned 4.2 to 30.5 land inside 13.6-14.9, and their
rollout read-outs inside 0.1406-0.1456 — a spread of 0.005 where the baseline spread was 0.041. The
term is determining the latent geometry more than the hyperparameters are. If it is adopted, the
20-configuration sweep buys much less than it did, and that is worth knowing before the sweep is
re-run at full budget. Three points is not a finding, but it is a thing to watch on the next six.

## 5. Notes

1. **"The term misses the floor" overstates what was measured; the grid stopped short.** (E-5.)
   On both read-outs the trend is monotone, **unsaturated**, and bought at no cost in `rel`. The
   best cell is 0.4374 against 0.5 — 87 % — reached at the top of a two-point grid whose steps are
   a factor of ten apart. η = 10 is **three runs at ~290 GCD-s each, 0.24 GCD-h**, against an
   allocation at 0.2 % used.
   BUILD was right not to run it: rule 5 forbids extending a grid to chase a conclusion, and D-64
   pre-committed {0.1, 1.0}. But **D-64 is ORCHESTRATOR's own ruling of last night, not a paper
   pre-registration**, so extending it is ORCHESTRATOR's to do, exactly as D-55 extended D-53. I
   would extend it before declaring branch (c), because branch (c) sets
   `decode_online_eta = 0.0` in every method config and that is the conclusion a quarter of a
   GPU-hour could overturn. If η = 10 also misses, branch (c) stands on three points instead of two
   and the report to Vincent is stronger for it.
2. **Instruction 024 §2's "~0.3 ⇒ cancel the probes" branch is already closed by this PR.**
   Configuration 7 at η = 1.0 has a **lower** target rank than at η = 0 (35.7 against 43.0) and a
   **higher** decoder R² (0.419 against 0.280). So within the 32-43 range rank is not the binding
   constraint, and 0.4374 at target rank 38.9 is itself a measured lower bound on the ceiling of any
   linear read-out of a rank-39 code. The k = 43 PCA ceiling cannot be ≈ 0.3. §2.1 is still worth
   running — it says how much headroom is left, and k = 2 is now the interesting row because that is
   where the η = 0.1 latents sit — but its cancel branch can be struck.
3. **The floor scores the lagging path.** The term optimises `D f(o_T)` (online) while
   `val_decoder_r2` scores `D sg[f_target(o_T)]` (EMA target), so the reported number is the term's
   effect as it reaches the target. I checked whether this could matter: at `ema` 0.996 the half-life
   is ~173 steps against 20,000, and 0.999 gives ~693, so the lag is small and this probably explains
   little of the 0.4374 — but "probably" is doing work there and one extra line in `latent_health`
   (`decode(encode(oT))` beside the existing `decode(prediction_target(oT))`) would settle it. Worth
   adding before the next six runs rather than after.

## 6. Conclusion

PASS-WITH-NOTES. Merging once main is in and CI is green. Note 1 is a recommendation about the
conclusion, not about this PR, which reports what it measured and says so.

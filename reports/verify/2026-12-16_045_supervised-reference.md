---
role: VERIFY
report: 045
date: 2026-12-16
item: Instruction 022 §1 and §5 (D-57, the supervised reference)
build_report: reports/build/2026-12-16_041_instruction-022-5.md
pr: "#37"
commit_checked: 3c4e8ae1c424fe67836bd62931eb19fa195af329
attempt: 1
verdict: PASS-WITH-NOTES
escalate: true
blocking_issues: 0
---

# VERIFY 045: PR #37, the supervised reference, and the decoder-gradient reading

## 1. Verdict

**PASS-WITH-NOTES.** The measurement is comparable, the records are clean, and BUILD's decision not
to fire §1's pre-committed remedy is **correct conduct**, for the reason BUILD gives: §5 item 2
existed to choose the remedy and returned the inverse of the pattern that licensed it.

ORCHESTRATOR asked me to check the §2 reading of `world_model.py:371` directly rather than take it
on trust. **I did, structurally and by measurement, and it is right.** §1 below.

I also have a finding of my own that makes the result sharper than the report states, and one control
nobody has run that decides between the two remaining explanations — the second of which bears
directly on whether D-64 is the right lever. That is note 1 and I am raising it as an E-5.

## 2. The decoder term's gradient reaches `D` and nothing else — confirmed

Structurally: `y = self.target_encode(batch["oT"])` and `target_encode` carries `@torch.no_grad()`,
so `y.requires_grad` is `False`. The decoder term is `((self.decode(y) - batch["xT"]) ** 2)`, whose
only parameters are the decoder's. Nothing upstream of `y` is on that graph.

By measurement, on a small real `WorldModel`, backward from the decoder term alone:

```
y.requires_grad = False
grad mass by module:
   action_embed     0
   critic           0
   decoder          9.83417
   encoder          0
   predictor        0
   target_encoder   0
```

So ORCHESTRATOR's §2 reading holds, and with it the premise of §3's D-64: no term in eq. (wmloss)
asks the representation of `o_T` to be linearly decodable to gene space. The decoder is fitted *to*
a code that end-point, VC and InfoNCE shaped, and never *shapes* it.

## 3. The reference numbers, and comparability

| fit | val gene-space R² | train | note |
|---|---|---|---|
| ridge, `(x_0, plan)` | **0.698426** | 0.753341 | λ = 1,000, interior optimum |
| ridge, plan only | **0.703097** | 0.748848 | slightly *better* than with `x_0` |
| MLP, `(x_0, plan)` | 0.272027 | 0.954724 | best 0.5689 at step 2,000, then overfits |
| MLP, plan only | 0.307718 | 0.943449 | best 0.589732 |

All four records carry `git_sha 06f3a3bb…` with `git_dirty: false`, and that commit is on this
branch. Comparability is the whole claim and it holds on all three axes I could check:

- **Same R² definition.** `gene_space_r2` is byte-for-byte the arithmetic `latent_health` applies the
  floor to — one global sum of squares, the mean taken per gene — so a predictor of the mean scores
  0. I compared the two implementations directly, not only the report's test.
- **Same rows.** `eval_index` reproduces `latent_health`'s truncation (20 × 256), and with 5,000
  validation rows that is all of them, so both numbers are over the same 5,000.
- **Same data.** Graph seed 100 (D-37's tuning graph), the compositional split, 30,000 / 5,000.

Selecting λ on a training slice rather than on the validation split is the right call and worth
recording: tuning the reference on the number it reports would have made it an upper bound on
nothing.

## 4. The result is stronger than the report says

`GRNEndPointDataset.batch` sets `xT = self.oT[idx]`: on GRN-500 **the measurement and the end
observation are the same array**. So `decoder_r2` = 0.2800 is a *reconstruction* score — encode
`o_T`, decode back to `o_T` — while the ridge at 0.70 never sees `o_T` at all and must **predict** it
from the plan.

The reference therefore beats the world model's read-out at a strictly harder task. That rules out
§1's third branch cleanly: the task does permit gene-space prediction well above 0.5, and a
reconstruction scoring 0.28 is not a floor that is mis-scaled, it is a code that is discarding most
of what it was handed. The plan-only ridge matching the full one is also ESC-010 confirmed by
measurement, which is worth a sentence in the paper on its own.

## 5. BUILD's conduct on §1

Correct, and I would have reached the same conclusion. The licensing pattern was "MLP clears 0.5
while ridge sits near 0.28"; the observed pattern is its inverse, so the premise that the read-out's
functional form costs the 0.22 is contradicted by the measurement that was added to test it. §5.1
would reject the outcome regardless, since nothing in an MLP decoder makes the *predictor* reach the
latents the decoder reads. Twenty full-budget configurations, with D-48(b) invalidating every cached
checkpoint, is a high price for a hypothesis the evidence already speaks against. Reporting and
stopping is what instruction 021 §6's delegation is for.

## 6. Notes

1. **The one control nobody has run, and it decides whether D-64 is the right lever.** (E-5.)
   Two explanations survive §5: (a) the code *could* carry gene-space structure and nothing asks it
   to — D-64's premise; (b) the code's **rank** is the binding constraint, in which case no
   decodability term fixes it. These are separable by one measurement that costs seconds of CPU and
   no GPU: the **top-k PCA reconstruction R² of `x_T`** on the same 5,000 validation rows, at
   **k = 43** and **k = 128**, under the same R² definition.
   The reason k = 43 matters: config 7's `val_target_effective_rank` is 43.00, so whatever the
   decoder reads has about 43 usable directions. Top-43 PCA is the **exact ceiling for any linear
   read-out of any rank-43 code**. If that ceiling is ~0.9, then 0.28 is the code discarding
   structure and D-64 is pointed the right way. If it is ~0.3, then 0.28 is already near the best a
   rank-43 code permits, D-64 would raise decodability without raising rank, and the lever is the
   VC term, the EMA or the partition — which is exactly where report 041 §6 points. The ridge's 0.70
   does **not** settle this, because it fits 2,505 features with no bottleneck.
   I cannot run it here (`data/` is git-ignored and GRN-500 is not in this container), but it is one
   `np.linalg.svd` on the `x_T` matrix the reference script already loads.
2. **`decode_online_eta` should be probed against the rank as well as the read-out.** §3 judges the
   gated term on the rollout read-out per §5.1, which is right. I would also record
   `val_target_effective_rank` and `val_effective_rank` for the six probe runs: if the term raises
   `decoder_r2` while the rank is unchanged, that is note 1's branch (b) answering itself from the
   probe, at no extra cost.
3. **`slurm/lumi_gpu_one.sbatch` and `submit.sh`'s `gpu1` kind** are covered by the existing
   directory-globbing template tests (billing share, `exec` inside the container, no hard-coded
   project id) plus two new ones. `tests/test_supervised_reference.py` and `test_submit_sh.py`:
   **151 passed in 21 s**.

## 7. Conclusion

PASS-WITH-NOTES. Merging. §2's reading is confirmed; note 1 is the measurement I would put ahead of
the six probe runs, because it costs seconds and could redirect them.

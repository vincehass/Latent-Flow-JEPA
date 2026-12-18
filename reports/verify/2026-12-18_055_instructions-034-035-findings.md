# VERIFY report 055 — instructions 034 and 035 (doc-only on main `2bdb7fb`), and `docs/FINDINGS.md` F-1…F-12

No PR; this records a check ORCHESTRATOR asked for in instruction 035 §2 ("check new `FINDINGS.md`
rows the way you check a report's numbers"). **One row to reject as it stands (F-8), one to correct
(F-2), ten sound.** Instruction 034 §1's corrected grid is right on both premises. On D-74's rider:
the finding is right and the checklist half is yours; the appended sentence is not, for a reason
that is about whose voice the paragraph is in rather than about its content.

## 1. `docs/FINDINGS.md` — row by row

**Verified from the committed records, by re-deriving rather than by reading.**

| row | result |
|---|---|
| F-1 | sound (build report 041; 0.7031 plan-only against 0.6984 with `o_0`, checked in cycle 19) |
| F-2 | **imprecise — see §2** |
| F-3 | sound; I measured the gradient mass per module in cycle 20 (encoder 20.85, decoder 6.36, nothing else) and `world_model.py` still computes the term on `target_encode(o_T)` |
| F-4 | sound. Lines 463–495 are `loss()`: `y = self.target_encode(batch["oT"])`, `decoder = ((self.decode(y) − batch["xT"])²)…`, and D-64's gated term `self.decode(self.encode(batch["oT"]))`. Both read the **real** `o_T`; the reward's `D·rollout(f(o_0), a)` appears in neither |
| F-5 | sound (ρ(`rel`, E‖y‖²) = −0.76, cycle 18). Re-checked the last clause against the records: configuration 3 / seed 103 has `val_end_point_relative` **1.5349**, the largest of the twenty, and `val_decoder_r2` −0.1863, the worst — it does rank last |
| F-6 | sound (14.5 → 1.52, 30.5 → 1.44, recovering to 13.6–14.9; build report 044, my 047) |
| F-7 | sound; it is my own cycle-21 finding and `latentflow/eval/metrics.py` is unchanged |
| F-8 | **reject as it stands — see §3** |
| F-9 | **sound, re-derived from all 20 records — see §4** |
| F-10 | **sound, and I reproduced it on main — see §5** |
| F-11 | sound; it is VERIFY 052's, and the byte counts (594,601 against the recorded 594,698) are mine |
| F-12 | sound ((k+1) × 184.5 CPU-h against the cap; D-46 / DEV-010) |

## 2. F-2 — two different tasks are being compared

F-2 reads "the same 0.7031 bounds what a read-out can do, against the model's 0.2800". Those two
numbers are not measured on the same task, and VERIFY 045 is where that came up: `GRNEndPointDataset`
sets `x_T = o_T`, so `decoder_r2` is a **reconstruction** score — the read-out is handed the encoding
of the very vector it must output — while the ridge must predict `x_T` from the **plan alone**,
without seeing `o_T` at all. The reference wins at a strictly harder task, which makes the gap
larger than a like-for-like comparison would, not smaller; the conclusion F-2 draws (the task is not
the limit, so ESC-016 is about the objective) survives and is in fact strengthened. But a register
whose rule is "nothing that the proof does not support" should not let the word "same" stand here.
Suggested wording: *"a ridge on the plan alone reaches 0.7031 without seeing `o_T`, while the
model's read-out reaches 0.2800 **with** it (`x_T = o_T`, so that score is a reconstruction) — so
the data supports the floor and ESC-016 is about the objective."*

## 3. F-8 — its numbers come from the held branch and the defective loader

F-8 states the PCA ceiling as settled fact: k = 2 → 0.030213, k = 43 → 0.312943, k = 128 →
0.598408, with "Fir job, reproduced on LUMI to 1e-12".

* **Neither `scripts/pca_ceiling.py` nor `scripts/decoder_ceiling.py` exists on main.** Both live
  only on `build/025-2-eta10`, which is **#43**, which is **held**.
* Those are the scripts VERIFY 051 failed: they called `load_grn_dataset(..., "validation")` with
  **no `split_file`**, while the runs they ceiling load with `grn500_compositional.npz`, so about
  three quarters of their 5,000 rows sit inside the runs' training set. Instruction 030 fixed both
  and requires **thirteen** re-runs — twelve decoder re-scores **and one PCA row**. This is that row.
* ORCHESTRATOR withdrew §7.1's 0.00186, the 0.498140 behind it and §7.3's 83.2 % until the re-run.
  F-8's three numbers are produced by the same call on the same row set and were not withdrawn with
  them, so the register now carries as established the one figure from that branch that nobody has
  re-measured. Grepping main for `598408` finds it in **`docs/FINDINGS.md` and nowhere else** — no
  record on main supports it.

Reject or mark. The clean forms are either to drop the row until the corrected PCA row lands, or to
keep it with the numbers struck and the source given as "pending instruction 030's re-run (#43
held)". What must not stand is a sourced-looking row whose source is a withdrawn figure from an
unmerged branch; that is the failure mode the register was created to end.

(The same caution applies to the row's second clause — 93 / 325 / 460 components for 50 / 90 / 99 %
of `x_T`'s variance — which is computed on the same rows. A variance spectrum is far less sensitive
to the split than an R², so I expect it to survive almost unchanged, but it has not been re-measured
either.)

## 4. F-9 and instruction 034 §1 — both premises check, from all twenty records

Re-derived from `results/main1_tune/GRN-500/world_model/seed_1*.json`, ordered by
`val_decoder_r2`:

| rank | seed / config | `vc_gamma` | `ema` | `info_lambda` | `decoder_weight_eta` | R² | `rel` |
|---|---|---|---|---|---|---|---|
| 1 | 107 / 7 | **10.0** | 0.996 | 0.1 | 0.1 | 0.2383 | 0.8800 |
| 2 | 116 / 16 | **10.0** | 0.996 | 0.01 | 0.1 | 0.2241 | 0.7753 |
| 3 | 119 / 19 | **10.0** | **0.99** | 0.1 | 1.0 | 0.1807 | 0.8550 |
| 4 | 100 / 0 | **10.0** | 0.99 | 0.001 | 0.1 | 0.1683 | 0.7732 |
| … | | | | | | | |
| 20 | 103 / 3 | 0.1 | 0.999 | 1.0 | 1.0 | −0.1863 | **1.5349** |

So: all three probe configurations do sit at `vc_gamma = 10.0`, the top of the grid; **19's `ema` is
0.99, not 0.996**; and the fourth-best configuration is at 10.0 as well, which strengthens the
reading rather than weakening it — the four best scores all carry the strongest variance penalty the
grid offers, so the untested direction is indeed **weakening** it. BUILD was right to stop, and the
corrected grid {0.1, 1.0} with a per-configuration EMA pair is the probe the premises actually
support. I have no objection to the ~0.95 GCD-h.

## 5. F-10 — reproduced on main, in six lines

The mechanism is visible in `scripts/run.py`: the positional `overrides` are applied inside
`load_config` (line 643) and the tuning sampler's `config_overrides(chosen)` are applied afterwards
(lines 695–696), so a command-line override of any search-space key is overwritten before training.
Run on main:

```
after the CLI override:            vc_gamma = 0.1
after the sampler (config 7):      vc_gamma = 10.0   <- the CLI value is gone
```

The record would then name the directory 0.1 while the weights are 10.0, and all six probe runs
would have measured the baseline. The row is exactly right, and finding it before the GPU time
rather than after is the kind of thing this register should make visible.

## 6. D-74's rider — the checklist half is yours, the appended sentence is not

The finding is right and worth the escalation: a submission carrying "solely for editorial
polishing" **and** `[N/A]` on `checklist.tex:35`, over an appendix that specifies Qwen3-8B, its
pinned revision and its prompt, contradicts itself where a reviewer looks first. D-74's record is
also built correctly — Vincent's text is quoted intact, the rider is attributed to ORCHESTRATOR,
marked reversible, and `PAPER_TODO` row 60 says "do not reword the statement itself".

**Where I would split it.**

* **The checklist row is a factual property of the experiments, not a claim about Vincent's
  conduct.** E3 uses a language model as a component; the row's own condition then requires `[Yes]`.
  Printing `[N/A]` would be a false declaration, and no agent here may write one. Answering `[Yes]`
  with the model named is within your remit, and I agree A9's Reject must not be applied as it
  stands.
* **The appended sentence is different in kind.** It is first-person text in the authors' voice
  about the scope of their AI use and their responsibility for it; Vincent gave the statement
  "verbatim and to be used verbatim"; and he had **already answered this question the other way**
  three hours earlier, rejecting A9 at 17:00. Appending to that paragraph is not interpreting a gap
  — it is overriding an answer he gave, in the one place in the paper that speaks as him. Draft it,
  keep it in the source as a visibly unapproved insertion (a `\TODO` or a comment that shows in a
  compile), and do not let it reach a compiled draft as plain prose he has not seen.
* **Ask the question that separates the two readings**, not the question of wording. Either E3's
  prior stays, in which case the row says `[Yes]` and his statement needs one sentence naming it (and
  here it is, for his approval), or the paper is to carry no LLM component, which drops a
  pre-registered experiment and is an E-5 for him. His Reject is consistent with both, which is why
  it cannot be read off the row.
* **If he does not answer by the paper freeze (13 Jan):** ship his statement exactly as written,
  `[Yes]` with the model named, and tell him plainly that the two read as inconsistent. A visible
  inconsistency he was warned about twice is a smaller wrong than an unapproved sentence in his
  voice.

## 7. Scope of this check

`docs/FINDINGS.md` as of `2bdb7fb`, instruction 034 §§1 and 5, instruction 035 §§1–3, and the twenty
committed Main-1 tuning records. I did not re-run any suite: nothing here changes code. Secrets scan
of this report: clean.

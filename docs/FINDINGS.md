# FINDINGS — things we learned that are not decisions, deviations or escalations

Why this file exists: Vincent asked on 2026-12-18 where a new finding goes, "otherwise we will lose
them". Until now the answer was four files and a hundred reports. `docs/DECISIONS.md` holds choices,
`docs/DEVIATIONS.md` holds departures from the pre-registration, `ESCALATIONS.md` holds blockers, and
`docs/PAPER_TODO.md` holds edits the paper owes. **A measurement that changes what we believe, but
asks for no edit yet, belonged to none of them** and survived only inside a numbered report.

**The rule.** One line per finding, newest last, with its source. Every row carries: what was
measured or found, the file that proves it, and where it is recorded if it is recorded anywhere else.
A finding is added in the same push that discovers it. If a finding later turns into a paper edit, a
decision or a deviation, the row keeps its pointer rather than moving — this file is the index, not
the record.

**What counts.** A number that contradicts something we believed; a property of the data or the code
that nobody specified; a measurement that closes or opens a branch of reasoning; a negative result.
**What does not:** a bug and its fix (that is the commit), a verdict (that is the report), a choice
(that is `DECISIONS.md`).

| # | Finding | Measured / proven by | Also recorded as |
|---|---|---|---|
| F-1 | **GRN-500's end point is, to a first approximation, a function of the intervention alone.** A ridge on the plan alone predicts `x_T` at validation gene-space R² **0.7031**; adding `o_0` makes it *worse* (0.6984). The start state adds nothing linear. | build report 041 | `PAPER_TODO` row for ESC-010's sharpening; underpins instruction 023 |
| F-2 | **The world model's floor is reachable, so the task is not the limit.** A ridge **predicting `x_T` from the plan alone** reaches 0.7031, which bounds what a read-out of this task can do — and it does so at a **strictly harder task** than the model's 0.2800, which is scored with `o_T` in hand (`GRNEndPointDataset.batch` sets `x_T = o_T`, so that number is a reconstruction). The two are not the same measurement; the conclusion is stronger for it. *Corrected by ORCHESTRATOR on VERIFY report 055's note, 2026-12-18: this row first said "the same 0.7031 … against the model's 0.2800", which compared two tasks as one.* | build report 041, VERIFY 045 | ESC-016 |
| F-3 | **The decoder term never reaches the representation of `o_T`.** `world_model.py` computes it on `target_encode(o_T)`, which is `@torch.no_grad`, so its gradient reaches `D` alone. No term in eq. (wmloss) asks the end-point representation to be linearly decodable. | code, verified by gradient mass per module | D-64 |
| F-4 | **Nothing trains the composition the reward consumes.** The reward is `exp(−‖D·rollout(f(o_0),a) − x*‖²)`; both decoder terms read out the **real** `o_T`. Measured consequence: decoder R² 0.280 (0.4374 with D-64's term) against rollout R² **0.0584–0.1456**. | `world_model.py:463-495` vs `log_reward`; build reports 044, 046 | D-71 (conditional), instruction 034 §2 |
| F-5 | **The first selection metric paid for collapse.** D-18 normalised by the second moment E‖y‖², so a collapsed latent with a large offset scored best (Spearman of `rel` against E‖y‖² = **−0.76**). Under the variance-normalised metric the configuration it ranked **first** ranks **last** (1.5349). | build report 038, VERIFY cycle 18 | D-53, `PAPER_TODO` row 59 |
| F-6 | **Collapse is real in this model and recoverable.** At η = 0.1 effective rank fell **14.5 → 1.52** and **30.5 → 1.44**; at η = 1.0 it recovered to 13.6–14.9. So the rank is not monotone in that term and "the term collapses the latent" is the wrong reading. | build report 044, VERIFY 047 | — |
| F-7 | **Effective rank is entropy-based, not algebraic.** `latentflow/eval/metrics.py` returns exp of the entropy of the normalised singular values, so a configuration with "effective rank 43" is still fully 128-dimensional, and only k = 128 is a hard ceiling for a linear read-out. | VERIFY cycle 21 | instruction 027 §1 |
| F-8 | **The PCA ceiling on `x_T`** — *numbers struck pending re-measurement.* The figures first recorded here (k = 2 → 0.030213, k = 43 → 0.312943, k = 128 → 0.598408, and 93 / 325 / 460 components for 50 / 90 / 99 % of variance) came from `scripts/pca_ceiling.py`, which **VERIFY report 051 failed** for loading validation with no `split_file`, so roughly three quarters of its scored rows were rows the runs trained on. The corrected row is one of instruction 030's thirteen re-runs and has not landed. Struck by ORCHESTRATOR on VERIFY report 055's note, 2026-12-18: report 046's 0.00186, 0.498140 and 83.2 % were withdrawn and these were not, which left this register asserting as established the one figure nobody has re-measured. | **pending** — the script is on `#43` only, which is held | instruction 030 §4 |
| F-9 | **All three leading world-model configurations sit at the top of the anti-collapse grid** (`vc_gamma = 10.0`); configuration 19's EMA is 0.99, not 0.996. The selection favoured the strongest variance penalty available, so the untested direction is **weakening** it. | `results/main1_tune/GRN-500/world_model/*.json`, found by BUILD, verified by ORCHESTRATOR | instruction 034 §1 (corrected), D-70 |
| F-10 | **A phase-1 command-line override of a search-space key is silently overwritten by the tuning sampler.** The run accepts `world_model.vc_gamma=0.1`, trains at the sampled 10.0, and writes a record whose directory says 0.1. All six probe runs would have measured the baseline. | BUILD, proven locally before any GPU time | fixed on `build/034-1-esc016-probe`; 14 tests |
| F-11 | **A world model trained on LUMI is never reused on Fir or the M1.** The cache key hashes `shard_sha256`, and regenerating the data elsewhere writes different compressed bytes (594,601 vs 594,698) while every substantive metric reproduces. A miss, never a wrong model — but it is a cost line. | VERIFY 052 | instruction 031 §2, G1 |
| F-12 | **GRN-500 has no expert half.** It was priced at (k+1)×184.5 CPU-h, over the cap, so every method trains on uniform data. | build report, D-46 | DEV-010, `PAPER_TODO` row 38 |

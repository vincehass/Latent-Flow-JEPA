# Compute budget (maintained by BUILD, checked by ORCHESTRATOR)

**Allocation on Fir:** default allocation on the group's `_gpu` and `_cpu` accounts (account name is in git-ignored `slurm/fir.env.local`, not here: public repo). GPUs are H100 80GB (D-1). · **Total plan cap:** `<FILL after pilot M1.5>` GPU-h

The appendix figures are *upper bounds* from the preliminary per-run budgets (5 h GRN-500, 1–2 h single-agent robotics, 3 h two-agent; V100), assuming no sharing of trained world models. The pilot (item M1.5) measures the real per-run cost on Fir and this table is then re-planned. Sharing one LF world model across LF-GFN / LF-GFN-⊗ / LF-Joint / LF-CEM / LF-Shoot per seed (as Main-1 specifies) is the main saving.

| Exp | Stated upper bound | Derived (not in paper) | Planned after pilot | Used | Status |
|---|---|---|---|---|---|
| Main-1 | 900 | — | | 0 | |
| Main-2 | 200 | — | | 0 | |
| Main-3 | 900 + tuning | tuning by Main-1 rule: 10 methods × 3 tasks × 20 × 1.5 h = 900 | | 0 | |
| Main-4 | TODO (paper) | measure in pilot | | 0 | |
| Main-5 | TODO (paper) | measure in pilot | | 0 | |
| E1, E2, E11 | not stated | CPU / < 10 | | 0 | |
| E3 | not stated | blocked on D-3 | | 0 | |
| E4 | shares Main-3 | 0 extra | | 0 | |
| E5 | not stated | | | 0 | |
| E6 | 540 | — | | 0 | |
| E7, E8, E9 | not stated | | | 0 | |
| E10 | not stated | ≈ world-model share of Main-1 + Main-3 | | 0 | |
| Ablations | 500 | — | | 0 | |
| **Stated subtotal** | **≥ 3,240** (+ unstated items) | | | **0** | |

## CPU-hours (separate account; the appendix budgets no CPU time at all)

| Item | Measured basis | Planned | Used | Status |
|---|---|---|---|---|
| GRN-500 data generation, uniform plans | **3.258 CPU-s per plan** and 1.346 CPU-s per graph, measured on **Fir** compute nodes by the M1.1 pilot (500 genes, 32 cells, 5 × 1,000 micro-steps, 700 plans in 10 array tasks) → 35,000 plans per seed = 31.67 CPU-h per seed | **316.7 CPU-h** (10 seeds) | 1.35 (the pilot itself) | **measured**, `results/_smoke/pilot-grn-cost/GRN-500/uniform/seed_*.json`. Under the 2,000 CPU-h go-ahead in ruling 002 §3, so BUILD proceeds without an E-4. Peak RSS 132 MB, so 1 GB per task is enough |
| GRN-500 data, compositional top-up (D-22) | 12.51 % of uniform plans knock out a held-out gene pair (seed 0: 4,378 of 35,000), so 35,000 *admissible* plans need ≈40,000 raw ones. 4 extra shards per seed at the same 3.258 CPU-s per plan, with the generator skipping an inadmissible plan **before** its rollout | **≈55 CPU-h** (10 seeds) | 0 | submitted when the first 10 arrays finish. Found while wiring M1.5; cancelling and regenerating would have cost ≈100 CPU-h already spent plus 317 more, so the raw stream is extended instead. Generation total ≈372 CPU-h, still inside ruling 002 §3's 2,000 |
| GRN-500 expert plans + τ calibration | greedy simulator oracle, 5 × 501 segments ≈ 0.72 CPU-h per episode (same measurement) | ≈ **2,200 CPU-h**, *not approved* | 0 | **blocked on ESC-003**: the appendix's exact DP is intractable. Nothing is run until it is answered |
| M1.5 local pilot (M1, 60 genes) | the whole `scripts/run.py` path on a reduced task: 2,300 plans generated, three methods trained and evaluated | ≈0.5 CPU-h | 0.5 | **used**, on the M1, not on the allocation. Under `results/_smoke/`, never aggregated |
| Maze2D-N data (5k+1k per N, 6 values of N) | not yet measured (M2.4) | | 0 | |
| Perturb-seq preprocessing | not yet measured (M3.5) | | 0 | |

**Correction to the B0.3 estimate.** The first GRN row here read 5,469 CPU-h, from
`scripts/bench_sergio.py`: 11.25 s per 1,000 micro-steps, i.e. 56.2 s per plan. That measured
SERGIO's own `simulate()`, which advances **one gene at a time in Python**. The environment does
not and cannot use it (D-13: `simulate()` samples a stationary distribution and cannot express an
intervention followed by 1,000 micro-steps), so M1.1 integrates the same equations vectorised over
genes and cells. The measured result is 3.258 CPU-s per plan **with 32 cells per condition** —
17× cheaper than the B0.3 figure while simulating 32× more cells, i.e. ≈ 550× cheaper per
cell-plan. The B0.3 number was not wrong about SERGIO; it was the wrong basis for the budget, and
`scripts/bench_sergio.py` is kept because it is what pins SERGIO's own cost in `docs/DATA.md`.

**Micro-step count.** The M1.1 pilot also answers whether the appendix's 1,000 integration
micro-steps are needed: a knockout's relaxation completes inside the first 1,000 (three-window
probe, window 1 at 0.0610 against a noise yardstick of 0.0489 — report 006 §4), so fewer would
work. At 317 CPU-h that would save at most ~300 CPU-h while changing an appendix value (E-5), so
it is **not proposed**.

The appendix gives per-run *GPU* budgets but no data-generation cost, so this whole section is a
new line item with no appendix figure to compare against. At 502 CPU-h the uniform half of
GRN-500 is no longer a planning risk; the expert half (ESC-003) is 4× larger than everything else
here and is the number to watch.

Rule (PROTOCOL §7 E-4): item > 125% of plan, or projected total > allocation → escalate.

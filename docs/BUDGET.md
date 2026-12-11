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
| GRN-500 data generation | 11.25 s per 1,000 SERGIO micro-steps, measured in B0.3 (`docs/DATA.md`) → 56.2 s per plan → 547 CPU-h per seed × 10 seeds | **5,469 CPU-h** (≈ 34 h wall on 160 cores) | 0 | measured, **not yet approved**: new row, no appendix figure to compare against |
| Maze2D-N data (5k+1k per N, 6 values of N) | not yet measured (M2.4) | | 0 | |
| Perturb-seq preprocessing | not yet measured (M3.5) | | 0 | |

The GRN-500 row is the one Phase 1 depends on and it is the largest surprise so far: the appendix
gives per-run *GPU* budgets but no data-generation cost, and SERGIO's per-gene Python loop makes
generation a bigger single line item than several of the GPU experiments. It is affordable as a CPU
array job, but it must be queued early (M1.1 is due Wed 16 Dec) and it belongs in the G1 re-plan.
No deviation is proposed: SERGIO is used exactly as the appendix specifies.

Rule (PROTOCOL §7 E-4): item > 125% of plan, or projected total > allocation → escalate.

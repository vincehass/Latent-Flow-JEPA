# Paper edits to make (local paper source only)

The paper source is not in this public repo. BUILD applies these to its local `paper/` copy in M5.1, and VERIFY checks them in the final audit. Keep wording here free of the paper's title or venue.

| # | From | Where in the paper | Edit |
|---|---|---|---|
| 1 | D-10 | the code-release / licence TODO (appendix, end of `app:impl`) and the README | Cite SERGIO with its commit and state that it is GPL-3.0, used unmodified as an external dependency and not distributed with our MIT code. |
| 2 | D-11 | `hyp:partition`, `tab:cipe` caption, ablation list in `app:experiments` | Define "no partition": a single unstructured latent of the same total size d=128 with the InfoNCE term applied to the whole latent; distinct from "λ=0", which keeps the partition and drops InfoNCE. |
| 3 | D-1 | `tab:hparams` (Hardware), `app:common` (Timing), §Protocol in the experiments section | Replace "one NVIDIA V100 32GB" with the GPU actually used (NVIDIA H100 80GB), once M1.5 files the deviation. |
| 4 | VERIFY report 004 note 2 | `tab:hparams` (Intervention info row) | `tab:hparams` says "K=64 negatives" while main.tex §Background defines the InfoNCE bound over K candidates with K−1 drawn negatives and a ceiling of log K. The code follows main.tex (K=64 total: 1 positive + 63 negatives). Make the table say "K=64 candidates (63 negatives from ϱ)". |
| 5 | D-13 | `app:tasks` (GRN-500), `app:impl` | State that the GRN-500 dynamics are SERGIO's chemical-Langevin equations integrated by our own vectorised solver (SERGIO is used to build and calibrate the network and to produce `x_0`), with the production-rate term checked against SERGIO's own routine gene by gene. SERGIO's `simulate()` samples a stationary distribution and cannot express an intervention followed by 1,000 micro-steps. |
| 6 | D-14 | `app:tasks` (GRN-500) | State the cell count: an observation is the mean expression profile over 32 cells sharing the graph and the interventions, with independent noise. The DE-gene F1 column of `tab:cipe` needs a population per condition, and the appendix currently gives no cell count. |
| 7 | ESC-004 | `app:metrics` (Optimality gap), `tab:grn` (Opt. gap column) | Say in what units the GRN-500 optimality gap is reported. `R = exp(-||x_T-x*||^2)` is numerically 0 for every plan on this task (measured: the best achievable plan reaches `||x_T-x*||^2 = 282`, so `R = 4e-123`), so `R̄* - R̄(π)` is 0.000 for every method as literally specified. Pending Vincent's answer in ESC-004. |

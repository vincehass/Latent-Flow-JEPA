# Protocol deviations

Any departure from `paper/appendix.tex` app:design. Results produced under a deviation are usable only after approval. Deviations touching predictions, decision rules, seeds, metrics or tuning budget need Vincent (E-5).

<!-- template
## DEV-NNN — <title>
- Item / experiment:
- Appendix says:
- We do instead, and why:
- Effect on any number or prediction:
- Approved by: ORCHESTRATOR (date) | Vincent (date)
- Paper text to update:
-->

## DEV-001 — the GRN-500 expert is a greedy oracle over the simulator, not dynamic programming
- Item / experiment: M1.1; Main-1 (`tab:grn`: SR's tau and the Opt. gap column), Main-2's expert
  half of the training data, E10.
- Appendix says: SR uses "tau set so that the dynamic-programming expert succeeds on 100% of
  validation episodes", and `app:metrics` calls `R*` "the expert's reward on GRN-500 (the expert
  knows the graph and solves the control problem by dynamic programming)"; `app:tasks` says plans
  are "half uniformly at random and half from the expert".
- We do instead, and why: a **greedy oracle over the true simulator** -- at each of the 5 steps,
  roll out all 501 actions for 1,000 micro-steps from the current population and keep the best by
  `log R` (beam width as in the ESC-003 proposal). Exact DP is intractable as specified: `501^5 =
  3.2e13` ordered plans, a 500-dimensional continuous state with no finite tabulation, and no
  additive stage cost (the reward depends on `x_T` alone), so there is neither an action
  enumeration nor a state space to run DP over. The oracle still "knows the graph" and still
  depends only on `o_0` and the graph, so `ass:unconf` holds for the expert half of the data.
- Effect on any number or prediction: tau and `R*` are defined by a weaker oracle, so the
  optimality gap is measured against a *lower* reference and every gap is a lower bound on the gap
  against an optimal planner. The claim that a looser tau "makes SR higher for every method
  equally" is **withdrawn** (VERIFY report 010, instruction 008 4.3): SR is a bounded, non-linear
  function of the distance distribution, so a looser threshold does not shift every method by the
  same amount and can **saturate** -- if tau is loose enough that several methods reach SR = 1.000,
  the column stops separating them and the comparison LF-GFN is meant to win moves entirely into
  the optimality gap and the other metrics. The *direction* of no prediction changes, but the power
  of the SR comparisons does, and how close to saturation the measured SRs sit must be reported
  with them. The oracle is reported as such wherever `R*` appears.
- Approved by: Vincent (2026-12-12, "agree all"), relayed in ORCHESTRATOR instruction 006 1.
- Paper text to update: `docs/PAPER_TODO.md` #9.

## DEV-002 — the GRN-500 optimality gap (and GRN-500-2A NashConv) are reported in log-reward units
- Item / experiment: M1.4; Main-1 (`tab:grn` Opt. gap), Main-3 (`tab:twoagent` Opt. gap and
  NashConv on GRN-500-2A), E4.
- Appendix says: `R*-R(pi)` with `R = exp(-||x_T-x*||^2)`, and NashConv as a difference of mean
  true rewards.
- We do instead, and why: report both in **log-reward units**, i.e. differences of
  `||x_T-x*||^2`. At 500 genes the stationary fluctuation of the chemical Langevin equation is
  about 2.2 per gene, so `||x_T-x*||^2` is in the hundreds for the *best* reachable plan and
  `exp(-.)` underflows float64: measured `R = 3.6e-123` for the plan that produced `x*` and `0.0`
  for a different uniform plan (ESC-004). Every method's gap and every best-response gain would
  be `0.000 - 0.000`.
- Effect on any number or prediction: **a different estimand, not a change of units**
  (VERIFY report 010, instruction 008 4.2). `log R` is a monotone transform of `R`
  *per episode*, so a per-episode comparison keeps its sign -- but the columns report
  **means over episodes and seeds**, and by Jensen `E[log R] <= log E[R]`, with the gap set by the
  spread of `R` across episodes. `mean(log R* - log R(pi))` is therefore not a monotone function
  of `mean(R*) - mean(R(pi))`: a method whose distance distribution is wide is penalised more in
  log units than in reward units, and two methods' order **can** differ between the two
  quantities. What is reported, and what the Welch tests and the seed bootstrap are applied to, is
  the log-scale estimand throughout; no number is converted between the two scales. The paper must
  say which estimand each column is, and must not describe the change as a reparametrisation.
  NashConv on GRN-500-2A is **0 by construction** under the true reward, and is reported in
  log-reward units -- the same estimand change -- for the same reason.
- Approved by: Vincent (2026-12-12, "agree all"), relayed in ORCHESTRATOR instruction 006 2;
  extended to NashConv by instruction 007 4.
- Paper text to update: `docs/PAPER_TODO.md` #7, #10 and #12.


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
  optimality gap is measured against a *lower* reference. Every gap is therefore a lower bound on
  the gap against an optimal planner, and tau is easier to reach, which makes SR *higher* for
  every method equally -- it cannot favour LF-GFN over a baseline. No prediction's direction
  changes. The oracle is reported as such wherever `R*` appears.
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
- Effect on any number or prediction: a strictly monotone transform of the same pre-registered
  quantity, so the ordering of methods, the sign of every comparison and every Holm decision are
  unchanged; only the units of two columns change. NashConv on GRN-500-2A is **0 by construction**
  under the true reward, and is reported in log-reward units for the same reason.
- Approved by: Vincent (2026-12-12, "agree all"), relayed in ORCHESTRATOR instruction 006 2;
  extended to NashConv by instruction 007 4.
- Paper text to update: `docs/PAPER_TODO.md` #7 and #10.


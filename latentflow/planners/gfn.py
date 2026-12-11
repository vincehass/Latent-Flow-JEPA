"""Factored prefix-tree GFlowNet planner (item M1.3). main.tex §'A factored GFlowNet planner', §'Decentralised execution'.

Variants: LF-GFN (centralised, one head per agent, head i at time t sees z_t and earlier agents' choices at t),
LF-GFN-x (product q = q^1 x ... x q^N, each agent samples its whole plan from z_0), LF-Joint (one step per joint action).
Trajectory balance on the prefix tree with learned log Z; training distribution nu = on-policy mixed with
epsilon uniform; target R~ = R_hat^beta (optional prior factor P0^beta0, default beta0=0); beta annealed 1->16
linearly; per-agent residuals delta_i reported as diagnostics only (global loss is optimised).
Execution: rule S (one sample) and rule B (best of K=32 by model score).
"""
from __future__ import annotations

# BUILD: implement in the item named above. Keep the public names below.

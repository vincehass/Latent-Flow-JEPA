"""GRN-500 and GRN-500-2A (item M1.1). appendix §Tasks. SERGIO, 500 genes, random graphs, mean in-degree 4,
Hill coefficients in [2,4], 1000 integration micro-steps per intervention, actions = no-op or knockout of one of
500 genes, T=5, R=exp(-||x_T-x*||^2). DP expert (knows the graph). Data: 30k train / 5k val plans, half uniform, half
expert. Compositional split: 1,650 of 124,750 pairs never co-occur in training, every gene appears in some
training pair; report single-gene marginal difference between splits. 2A: genes 1-250 agent 1, 251-500 agent 2.
Success threshold tau: smallest tau at which the DP expert succeeds on 100% of validation episodes.
"""
from __future__ import annotations

# BUILD: implement in the item named above. Keep the public names below.

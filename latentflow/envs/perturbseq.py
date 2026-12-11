"""Norman et al. 2019 Perturb-seq (item M3.4). CRISPRa in K562, ~110k cells, 287 perturbations over 112 genes.
SCANPY: drop cells < 1,000 counts, normalise to 10,000, log1p, top 5,000 HVGs. Prediction split: combos held
out in 3 strata (both/one/neither single seen), 5 random splits. Planning: choose <=2 of 112 genes (T=2), only
measured plans scored.
"""
from __future__ import annotations

# BUILD: implement in the item named above. Keep the public names below.

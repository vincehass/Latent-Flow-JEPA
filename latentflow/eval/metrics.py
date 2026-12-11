"""Metrics (item M1.4). appendix §Metric definitions: SR, optimality gap, NashConv (64 opponent samples,
200 candidates = 100 from q^i + 100 uniform, TRUE environment, floored at 0, summed over agents), CJAS (cosine of
flattened Jacobians, finite differences, 1,000 start states), CIPE, DE-gene F1 (Wilcoxon + BH FDR 0.05), PDS, MAE,
trajectory diversity (entropy of first 3 sub-actions over 1,000 samples), effective rank (4096 x d batch).
"""
from __future__ import annotations

# BUILD: implement in the item named above. Keep the public names below.

"""Latent Flow world model (item M1.2). main.tex §'A world model trained on start-end pairs', eq. (wmloss).

Encoder E_theta (MLP for state, 4-block ConvNet for pixels), EMA target encoder, predictor P_phi
(3-layer MLP, width 256, GELU), linear decoder D, latent z=[z_s, z_int] (64+64; 128+128 Perturb-seq),
loss = end-point prediction + eta*decoder + gamma*VC (whole latent) - lambda*InfoNCE (intervention block,
gradients reach the encoder only through z_int; K=64 negatives from rho; noise sigma), variance head
Sigma_omega (2-layer MLP, diagonal, Gaussian NLL). Rollout z_{t+1}=P(z_t,a_t), t=0..T-1.

Public API: WorldModel(cfg).encode(o), .rollout(z0, plan) -> z_T, .decode(z), .reward(z_T, x_star, beta=1,
variance_aware=False), .loss(batch) -> (loss, logs), .ema_update().
"""
from __future__ import annotations

# BUILD: implement in the item named above. Keep the public names below.

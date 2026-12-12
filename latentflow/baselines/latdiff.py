"""LatDiff: a latent diffusion world model, after `ding2024diffusion` (item M2.1).

Source: *Diffusion World Model: Future Modeling Beyond Step-by-Step Rollout for Offline
Reinforcement Learning* (arXiv:2402.03570), which the paper calls DWM. The idea the baseline
tests is the one in its title: predict the future in **one query** instead of composing
single-step predictions, which is the opposite choice from eq. (wmloss)'s step-by-step rollout.

What the paper states, and what is reproduced here:

* Sec. 3: DDPM with epsilon-prediction. The network is trained with
  `E || eps_theta(x^(k), k, (1-b) y + b * null) - eps ||^2`, i.e. an MSE on the noise, with
  classifier-free guidance and a null-conditioning probability (0.25, App. A).
* Sec. 5: "The number of diffusion steps is K=5 for training. For DWM inference, an accelerated
  inference technique is applied with a reduced number of diffusion steps N=3." App. E.3 ablates
  `K in {5, 10, 20, 30, 50, 100}` and an inference ratio `r in {0.2, 0.3, 0.5, 1.0}` with
  `N = ceil(r K)`.
* App. A: a cosine noise schedule (Nichol and Dhariwal), Adam at `1e-4`, batch 64, EMA decay
  0.995 every 10 iterations, sampling temperature 0.5.
* Sec. 4.1: the conditioning is held fixed at every denoising step.

Three adaptations, each in `docs/DEVIATIONS.md`:

* **The pre-registered denoising steps are `{10, 30}`** (`app:impl`), which is a subset of the
  paper's own `K` sweep but not its default (`K=5`, `N=3`). The appendix's value governs; the
  paper's default is noted in `docs/PAPER_TODO.md` so the write-up can say which is which.
* **The model predicts the end latent, not a state-reward sequence.** The paper's `x^(0)` is
  `(r_t, s_{t+1}, r_{t+1}, ...)` over `T = 8` steps, in observation space, conditioned on a
  return-to-go. GRN-500 has no reward in its data (the dataset is reward-free, `app:tasks`) and
  no intermediate observation, so the one-query target is `z_T`, in the same latent space every
  other method predicts in, conditioned on `z_0` and the whole plan. That keeps the comparison
  about *how* the future is predicted, which is the paper's claim, and not about what is
  observed.
* **The paper has no planner.** DWM is used to train a critic for an offline-RL actor (Sec. 4.2,
  verbatim: "DWM only intervenes the critic training"), and our tasks are goal-reaching with no
  reward-labelled data, so no actor can be trained that way. The planner is therefore the same
  categorical CEM as LF-CEM's, at LF-CEM's published settings, which makes LatDiff differ from
  LF-CEM in exactly one component -- the world model -- and leaves the diffusion model as the
  thing under test.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig, _mlp

K_TRAIN = 30            # app:impl's pre-registered denoising steps: {10, 30}
N_INFER = 3             # Sec. 5: N=3 inference steps; App. E.3's r=0.5 gives ceil(0.5 K)
P_UNCOND = 0.25         # App. A
EMA_DECAY = 0.995       # App. A
TEMPERATURE = 0.5       # App. A: "sampling temperature alpha=0.5"


def cosine_alpha_bar(k: int, n: int, s: float = 0.008) -> float:
    """Nichol-Dhariwal cosine schedule's `alpha_bar(k)` for step `k` of `n` (App. A)."""
    def f(t: float) -> float:
        return math.cos((t / n + s) / (1.0 + s) * math.pi / 2.0) ** 2

    return f(k) / f(0)


@dataclass
class LatDiffConfig:
    """`app:impl` fixes the denoising steps; the rest are the paper's."""

    k_train: int = K_TRAIN
    n_infer: int = N_INFER
    p_uncond: float = P_UNCOND
    temperature: float = TEMPERATURE
    guidance: float = 1.0        # the paper's omega; its value is not stated, so it is searched
    clip_denoised: float = 4.0   # in whitened units; see `LatDiffWorldModel`'s docstring
    stats_decay: float = 0.99    # EMA rate of the whitening statistics
    width: int = 256
    layers: int = 3

    @classmethod
    def from_dict(cls, cfg: dict) -> LatDiffConfig:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in cfg.items() if k in known})


class LatDiffWorldModel(WorldModel):
    """A conditional DDPM over `z_T`, conditioned on `z_0` and the plan, in one query.

    The encoder, the action embedding and the linear read-out `D` are the parent class's, so the
    encoder size is ours. What replaces the step-by-step predictor is `eps_theta(z^(k), k, c)`
    with `c = (z_0, plan embedding)`; `rollout` is overridden to *sample* from it, which is what
    makes the planner's `log R_hat` call go through the diffusion model without the planner
    needing to know.

    **The diffusion runs on a whitened target.** The paper diffuses normalised observations and
    clips the predicted `x^(0)` to the data range, which is what keeps a strided reverse process
    stable: each step divides by `sqrt(alpha_bar(k))`, which is of order `1e-2` at the top of the
    schedule, so an unclipped `x^(0)` estimate is amplified roughly `sqrt(1/alpha_bar)` ~ 30x per
    pass and compounds over the strided grid. A latent has no natural range to clip to, so one is
    measured: EMA mean and standard deviation of the target latent over training, whitening
    before the forward process and un-whitening after the reverse one, with `x^(0)` clipped to
    `+-clip_denoised` standard deviations. Without this the sampled end latent diverges -- the
    first GRN-40 smoke measured a relative end-point error of 3.2e16 (build report 015).
    """

    def __init__(self, cfg: WorldModelConfig | dict, diff: LatDiffConfig | None = None):
        super().__init__(cfg)
        self.diff = diff or LatDiffConfig()
        d = self.cfg.latent_dim
        a = self.action_embed.out_dim
        self.plan_embed = _mlp([a, self.diff.width, self.diff.width])
        # eps_theta: (noisy z_T, diffusion step, conditioning) -> noise. The step enters as a
        # sinusoidal encoding through a 2-layer MLP, as in App. A.
        self.step_embed = _mlp([2 * 8, self.diff.width, self.diff.width])
        self.eps_net = _mlp([d + self.diff.width * 3]
                            + [self.diff.width] * (self.diff.layers - 1) + [d])
        self.cond_embed = _mlp([d, self.diff.width, self.diff.width])
        # the null conditioning token of classifier-free guidance, learned
        self.null_cond = torch.nn.Parameter(torch.zeros(self.diff.width))
        bars = torch.tensor([cosine_alpha_bar(k, self.diff.k_train)
                             for k in range(self.diff.k_train + 1)], dtype=torch.float32)
        self.register_buffer("alpha_bar", bars)
        # Whitening statistics of the diffusion target, as EMAs over training. The paper
        # diffuses *normalised* observations and clips the predicted `x^(0)`; our target is a
        # latent of no fixed scale, so the normalisation has to be learned rather than assumed.
        self.register_buffer("z_mean", torch.zeros(d))
        self.register_buffer("z_std", torch.ones(d))
        self.register_buffer("z_stats_seen", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------------- conditioning
    def _sinusoidal(self, k: torch.Tensor) -> torch.Tensor:
        half = 8
        freqs = torch.exp(-math.log(10_000.0) * torch.arange(half, device=k.device) / half)
        arg = k.float().reshape(-1, 1) * freqs.reshape(1, -1)
        return torch.cat([arg.sin(), arg.cos()], dim=-1)

    def plan_conditioning(self, plan: torch.Tensor) -> torch.Tensor:
        """One vector per plan: the mean of its per-step action embeddings, then an MLP.

        The whole plan conditions one query -- that is the paper's "single query" -- so the
        conditioning has to be order-aware. Order comes from the action embedding, which
        `ActionEmbedding` gives per (step, agent); the positional part is the sum over steps with
        the step's sinusoidal encoding added, so two plans that differ only in order differ here.
        """
        b, t, _ = plan.shape
        emb = self.action_embed(plan.reshape(b * t, -1)).reshape(b, t, -1)
        pos = self._sinusoidal(torch.arange(t, device=plan.device))      # (T, 16)
        emb = self.plan_embed(emb) + self.step_embed(pos).unsqueeze(0)
        return emb.mean(dim=1)

    def conditioning(self, z0: torch.Tensor, plan: torch.Tensor,
                     drop: torch.Tensor | None = None) -> torch.Tensor:
        """`c = (embed(z_0), embed(plan))`, with the plan part replaced by the null token where
        `drop` is true -- classifier-free guidance's `(1-b) y + b * null`."""
        cond = self.plan_conditioning(plan)
        if drop is not None:
            cond = torch.where(drop.reshape(-1, 1), self.null_cond.expand_as(cond), cond)
        return torch.cat([self.cond_embed(z0), cond], dim=-1)

    def eps(self, z_noisy: torch.Tensor, k: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.eps_net(torch.cat([z_noisy, self.step_embed(self._sinusoidal(k)), cond],
                                      dim=-1))

    # -------------------------------------------------------------------------------- sample
    @torch.no_grad()
    def update_statistics(self, y: torch.Tensor) -> None:
        """EMA of the target latent's mean and standard deviation (the whitening transform)."""
        d = self.diff.stats_decay
        m, sd = y.mean(dim=0), y.std(dim=0).clamp_min(1e-6)
        if int(self.z_stats_seen) == 0:
            self.z_mean, self.z_std = m.clone(), sd.clone()
        else:
            self.z_mean = d * self.z_mean + (1.0 - d) * m
            self.z_std = d * self.z_std + (1.0 - d) * sd
        self.z_stats_seen = self.z_stats_seen + y.shape[0]

    def whiten(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.z_mean) / self.z_std

    def unwhiten(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.z_std + self.z_mean

    @torch.no_grad()
    def sample_end_latent(self, z0: torch.Tensor, plan: torch.Tensor,
                          generator: torch.Generator | None = None) -> torch.Tensor:
        """The reverse process, on the strided grid of `n_infer` steps (Sec. 5.4).

        Classifier-free guidance combines the conditional and unconditional noise estimates as
        `eps = eps_uncond + omega (eps_cond - eps_uncond)`; `omega = 1` is plain conditioning.
        """
        d = self.diff
        b = plan.shape[0]
        z = torch.randn(b, self.cfg.latent_dim, device=plan.device, generator=generator)
        cond = self.conditioning(z0, plan)
        uncond = self.conditioning(z0, plan, drop=torch.ones(b, dtype=torch.bool,
                                                             device=plan.device))
        grid = torch.linspace(d.k_train, 0, max(2, d.n_infer + 1), device=plan.device)
        grid = grid.round().long().clamp(0, d.k_train)
        for i in range(grid.shape[0] - 1):
            k, k_next = grid[i], grid[i + 1]
            kk = k.expand(b)
            e = self.eps(z, kk, cond)
            if d.guidance != 1.0:
                e_u = self.eps(z, kk, uncond)
                e = e_u + d.guidance * (e - e_u)
            ab, ab_next = self.alpha_bar[k], self.alpha_bar[k_next]
            # DDIM's deterministic step on the strided grid, with the paper's temperature
            # scaling the stochastic part.
            z0_hat = (z - (1.0 - ab).sqrt() * e) / ab.sqrt().clamp_min(1e-8)
            z0_hat = z0_hat.clamp(-d.clip_denoised, d.clip_denoised)
            noise = torch.randn(z.shape, device=z.device, generator=generator)
            z = (ab_next.sqrt() * z0_hat + (1.0 - ab_next).sqrt()
                 * (d.temperature * noise + (1.0 - d.temperature) * e))
        return self.unwhiten(z)

    def set_generator(self, generator: torch.Generator | None) -> None:
        """Make the reverse process draw from the run's generator, not the global RNG.

        `rollout` is called from inside `model_log_reward`, which has no generator argument, so
        the one place to put it is on the model. A run that never calls this still reproduces
        from the global seed, but only if nothing else interleaves draws.
        """
        self._generator = generator

    def rollout(self, z0: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """`z_T` in one query, so that every planner and `model_log_reward` work unchanged."""
        return self.sample_end_latent(z0, plan, generator=getattr(self, "_generator", None))

    # ---------------------------------------------------------------------------------- loss
    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        z0 = self.encode(batch["o0"])
        y = self.target_encode(batch["oT"])            # the diffusion target, stop-gradded
        b = z0.shape[0]
        if self.training:
            self.update_statistics(y)
        y_w = self.whiten(y)
        k = torch.randint(1, self.diff.k_train + 1, (b,), device=z0.device)
        ab = self.alpha_bar[k].reshape(-1, 1)
        noise = torch.randn_like(y_w)
        z_noisy = ab.sqrt() * y_w + (1.0 - ab).sqrt() * noise
        drop = torch.rand(b, device=z0.device) < self.diff.p_uncond
        pred = self.eps(z_noisy, k, self.conditioning(z0, batch["plan"], drop=drop))

        diffusion = ((pred - noise) ** 2).sum(dim=-1).mean()
        decoder = ((self.decode(y) - batch["xT"]) ** 2).sum(dim=-1).mean()
        total = diffusion + self.cfg.decoder_weight_eta * decoder
        logs = {"end_point": float(diffusion.detach()), "diffusion": float(diffusion.detach()),
                "decoder": float(decoder.detach()), "total": float(total.detach())}
        return total, logs

    def ema_update(self, rate: float | None = None) -> None:
        """App. A's EMA decay 0.995, in place of eq. (wmloss)'s 0.996-ish target-encoder rate."""
        super().ema_update(EMA_DECAY if rate is None else rate)

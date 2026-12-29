"""SIGReg-WM: the isotropic-regulariser world model of `maes2026lewm` (item M2.1).

The source paper is *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture
from Pixels* (arXiv:2603.19312), whose contribution is SIGReg, a sketched goodness-of-fit
penalty that pushes the embedding distribution towards `N(0, I)`. The appendix's related-work
paragraph is exactly about this: "Pushing the embedding distribution towards N(0,I), as SIGReg
does, constrains only the *overall* distribution of z, not how z responds to actions." The
baseline exists to test that sentence, so the regulariser has to be the paper's, not a stand-in.

What the paper states, and what is reproduced here (section numbers are the paper's):

* Sec. 3.1 eq. (2)-(3): `L = L_pred + lambda * SIGReg(Z)`, with
  `L_pred = || z_hat_{t+1} - z_{t+1} ||^2` under teacher forcing.
* Sec. 3.1 eq. (6): `SIGReg(Z) = (1/M) sum_m T^(m)`, `h^(m) = Z u^(m)` with `u^(m)` uniform on
  the unit sphere, and `T^(m)` the Epps-Pulley statistic
  `T^(m) = integral w(t) | phi_N(t; h^(m)) - phi_0(t) |^2 dt`, where `phi_N` is the empirical
  characteristic function `(1/N) sum_n exp(i t h_n)`, `phi_0` that of `N(0,1)`
  (`exp(-t^2/2)`), and `w(t) = exp(-t^2 / (2 lambda_w^2))`.
* Appendix A: the integral is a trapezoid rule with nodes uniform on `[0.2, 4]`.
* Sec. 3.1: defaults `M = 1024` projections and `0.1`.

**ESC-022, instruction 104 section 3: `0.1` is the loss weight of eq. (3) and NOT the weight
function's bandwidth, and the paper states no value for the bandwidth anywhere.** The symbol is
overloaded -- `lambda` appears both in `w(t) = exp(-t^2 / (2 lambda^2))` and in
`L_pred + lambda * SIGReg(Z)` -- and the only number attached to either is 0.1, which the text
attaches to the loss. The authors' released implementation settles it: its weight function is
`exp(-t^2 / 2)` with no bandwidth in the class at all, i.e. `lambda_w = 1`, and its trained loss
weight is 0.09. Two further things read off the same source and recorded because our earlier
figures were not reproducible without them:

* the reference scales the statistic by the **sample count** (`* proj.size(-2)`), which this
  module did not; the statistic is `O(1/N)` under the null, so the discrepancy between the two
  implementations was a property of **(code, batch size)** and not of the code. **No figure about
  this penalty means anything without its batch shape stated.**
* its quadrature is 17 nodes on `[0, 3]`, where the paper's appendix says `[0.2, 4]`. Not changed
  here: the paper is what `app:impl` says this baseline reproduces, and the two constants below
  are the ones that decide whether the penalty does anything at all.
* Sec. 3.1, verbatim: "We do not employ stop-gradient, exponential moving averages, or
  additional stabilization heuristics. Gradients are propagated through all components of the
  loss." The target embedding is therefore the **online** encoder's, which is the one real
  structural difference from eq. (wmloss) and the reason this is a different system rather than
  an ablation of ours.

Three things the paper leaves us no choice about, each recorded in `docs/DEVIATIONS.md`:

* Our observations are gene-expression vectors, not pixels, so the ViT-tiny encoder of Sec. 3.1
  is replaced by our MLP encoder at our latent size. That is what "re-implemented at our encoder
  size" in `app:impl` asks for, and it applies to every external baseline equally.
* GRN-500 supervises the **end point only** (the dataset is start-end pairs by construction), so
  the teacher-forcing sum over `t` has a single term, at `t = T`. Nothing is dropped: there is no
  intermediate observation in the data for any method to use.
* The reward of `prop:endpoint`(c) needs the linear read-out `D`, which the paper has no use for.
  Every baseline therefore keeps our decoder term at the same weight `eta`, trained on the
  detached end embedding exactly as ours is. Without it no baseline could be scored at all.
"""
from __future__ import annotations

import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig

# Appendix A: "trapezoid with T nodes uniformly distributed in [0.2,4]". The node count is not
# stated numerically in the paper, so it is a config field, not a magic number.
NODE_LO = 0.2
NODE_HI = 4.0
N_NODES = 32
N_PROJECTIONS = 1024        # Sec. 3.1: "we use M=1024 projections and lambda=0.1"
# The lambda of `w(t) = exp(-t^2 / (2 lambda^2))`. **Was 0.1, read from a sentence that is about
# the loss weight** (see the module docstring): at 0.1 the weight function is
# `exp(-t^2 / 0.02)`, which is 4.5e-9 at the first node of the `[0.2, 4]` grid and smaller at
# every node after it, so the statistic was a data-independent constant over the whole regime the
# paper is about -- 5.039938969e-06 to nine significant figures at std 1e-9 through 1e-3 -- and
# the baseline applied no penalty there. 1.0 is the reference implementation's value, which has no
# bandwidth in its weight function at all. It stays a constructor argument and is in the sweep's
# search space (`configs/methods/sigreg_wm.yaml`), because a grid that cannot move the one
# constant that decides whether the term acts cannot answer what the baseline is for.
BANDWIDTH = 1.0
SIGREG_WEIGHT = 0.1         # Sec. 3.1 default; Appendix G Fig. 16 peaks near 0.09


def epps_pulley(h: torch.Tensor, nodes: torch.Tensor, bandwidth: float) -> torch.Tensor:
    """The Epps-Pulley statistic of `maes2026lewm` Appendix A, for each column of `h`.

    `h` is (N, M): N samples of M one-dimensional projections. Returns (M,).

    `| phi_N(t) - phi_0(t) |^2` is expanded into its real and imaginary parts so that no complex
    arithmetic is needed: `phi_N(t) = mean_n cos(t h_n) + i mean_n sin(t h_n)` and
    `phi_0(t) = exp(-t^2/2)` is real, so the squared modulus is
    `(mean cos - exp(-t^2/2))^2 + (mean sin)^2`.
    """
    t = nodes.reshape(-1, 1, 1)                               # (K, 1, 1)
    arg = t * h.unsqueeze(0)                                  # (K, N, M)
    re = arg.cos().mean(dim=1) - torch.exp(-0.5 * nodes.reshape(-1, 1) ** 2)
    im = arg.sin().mean(dim=1)
    w = torch.exp(-0.5 * (nodes / bandwidth) ** 2).reshape(-1, 1)
    integrand = w * (re ** 2 + im ** 2)                       # (K, M)
    # trapezoid over the node grid, which is uniform by construction
    step = float(nodes[1] - nodes[0]) if nodes.numel() > 1 else 1.0
    quadrature = (integrand[:-1] + integrand[1:]).sum(dim=0) * 0.5 * step
    # The sample-count factor the reference implementation applies (`* proj.size(-2)`) and this
    # module did not (ESC-022, instruction 104 section 3). `| phi_N - phi_0 |^2` is `O(1/N)` under
    # the null, which is the Epps-Pulley statistic's whole point: `N * T` is the quantity with a
    # fixed null distribution, and without the factor the penalty's scale depends on the batch
    # size, so two implementations at different batch shapes cannot be compared and neither can two
    # runs of this one. Measured on this grid: `N * sigreg` is flat at ~4.3e-4 over N = 256..2048
    # while `sigreg` itself falls as 1/N.
    return quadrature * h.shape[-2]


def sigreg(z: torch.Tensor, n_projections: int = N_PROJECTIONS, bandwidth: float = BANDWIDTH,
           n_nodes: int = N_NODES, generator: torch.Generator | None = None) -> torch.Tensor:
    """`SIGReg(Z) = (1/M) sum_m T^(m)` of `maes2026lewm` eq. (6).

    `z` is (N, d). The projections are drawn fresh at every call, as in the paper's Algorithm:
    the penalty is an average over directions, and resampling is what makes Cramer-Wold's
    equivalence (`SIGReg -> 0` iff the law of z is `N(0, I)`) bite in the limit of many steps.
    """
    d = z.shape[-1]
    u = torch.randn(d, n_projections, device=z.device, dtype=z.dtype, generator=generator)
    u = u / u.norm(dim=0, keepdim=True)                       # uniform on the sphere S^{d-1}
    nodes = torch.linspace(NODE_LO, NODE_HI, n_nodes, device=z.device, dtype=z.dtype)
    return epps_pulley(z @ u, nodes, bandwidth).mean()


class SIGRegWorldModel(WorldModel):
    """`L_pred + lambda * SIGReg(z)`, plus our decoder read-out at the shared weight `eta`.

    Differences from `WorldModel.loss` are all the paper's: no EMA target (the prediction target
    is the online encoding of `o_T`), no VICReg variance-covariance term, and no InfoNCE. The
    whole point of the baseline is that an isotropy penalty is *not* an intervention-information
    term, so neither may be smuggled in.
    """

    def __init__(self, cfg: WorldModelConfig | dict, n_projections: int = N_PROJECTIONS,
                 sigreg_weight: float = SIGREG_WEIGHT, bandwidth: float = BANDWIDTH,
                 n_nodes: int = N_NODES):
        super().__init__(cfg)
        self.n_projections = int(n_projections)
        self.sigreg_weight = float(sigreg_weight)
        self.bandwidth = float(bandwidth)
        self.n_nodes = int(n_nodes)

    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        z0 = self.encode(batch["o0"])
        z_T_hat = self.rollout(z0, batch["plan"])
        # Sec. 3.1: no stop-gradient and no EMA. The target is the online encoder's own output,
        # which is why SIGReg has to carry the whole anti-collapse burden.
        z_T = self.encode(batch["oT"])

        pred = ((z_T_hat - z_T) ** 2).sum(dim=-1).mean()
        # The penalty is on the embedding distribution, so it sees both ends of the pair: Sec. 3.1
        # applies it to Z over the whole history, and (z0, z_T) is the whole history we have.
        reg = sigreg(torch.cat([z0, z_T], dim=0), self.n_projections, self.bandwidth,
                     self.n_nodes)
        # our read-out, kept for every baseline at the same weight (see the module docstring)
        decoder = ((self.decode(z_T.detach()) - batch["xT"]) ** 2).sum(dim=-1).mean()

        total = pred + self.sigreg_weight * reg + self.cfg.decoder_weight_eta * decoder
        logs = {"end_point": float(pred.detach()), "sigreg": float(reg.detach()),
                "decoder": float(decoder.detach()), "total": float(total.detach())}
        return total, logs

    def prediction_target(self, obs: torch.Tensor) -> torch.Tensor:
        """The online encoder's own output: this model has no target network to compare against.

        Without this, `end_point_metrics` would score the baseline against the parent class's
        untrained EMA copy, which it never reads -- a number that would mean nothing and that
        D-18's tuning criterion would then select on.
        """
        with torch.no_grad():
            return self.encode(obs)

    def ema_update(self, rate: float | None = None) -> None:
        """A no-op: the paper has no EMA. Kept so the shared training loop needs no branch.

        The target encoder still exists as a buffer of the parent class; it is never read by this
        model's `loss`, and `tests/test_baselines.py` holds it to that.
        """
        return

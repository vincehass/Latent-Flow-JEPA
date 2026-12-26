"""E2's InfoNCE bound, estimated per block: does the intervention block carry A?

The pre-registered construction (``app:extra``, E2, predictions P2-P3) is one line:
"InfoNCE critic K=256 on blocks", with "MI estimates vs log 256 ceiling" as the
metric. Four things that line does not fix, each answered here **provisionally**: the
decision row is VERIFY's to write, as D-79 was for E1, and this module is the proposal plus
the measurement behind it rather than the ruling. A reader should not have to find the row
to know what was done, so the reasoning is here in full:

* **Which critic.** A *fresh* critic per block, trained here, not the world model's
  own ``self.critic``. The trained critic has only ever seen the intervention
  block: ``WorldModel.info_nce`` builds ``z_tilde`` from ``nxt[..., dim_static:]``
  under a partition. Feeding it the static block would score 64 numbers it was
  never fitted on, and a low bound would then be a fact about the critic, not about
  the block -- the exact shape of the E1 mistake D-79 records (probing a real
  property under the wrong name). Equal treatment is what makes a paired comparison
  mean anything, so every block gets its own critic of the same architecture, the
  same optimiser, the same steps and the same K.

* **What the bound is computed on.** The critic is fitted on one half of the held-out
  plans and the bound is evaluated on the other. A bound read off the critic's own
  training data is optimistically biased, and the bias grows with critic capacity --
  so the untrained-block control would look better the harder we trained it, which
  inverts the comparison the experiment exists to make.

* **Which latent, and what is conditioned on.** ``encode(o_0)``, split into blocks; the
  action is the plan's first sub-action, the only one applied at ``z_0``
  (``GRNDataset.rho_samples`` says so and takes ``plans[:, 0, :]``). Not the rolled-out
  latent E1 probes -- a different question about a different quantity, which E1 asks.

  **And the critic gets no conditioning input at all**, so what is estimated is
  ``I(block ; A)`` rather than the training term's ``I(z_tilde_int ; A | z_0)``. This is
  the one place E2 deliberately departs from ``def:info``, and it is not a refinement:
  **conditioning on the whole ``z`` makes the comparison vacuous**, because the whole
  ``z`` contains ``z_int``, so a critic nominally scoring the static block can read the
  action out of the conditioning. Measured on synthetic data where the static block is
  *pure noise* and the intervention block is a clean code of the action (K=16, ceiling
  2.773): conditioned on the whole latent the two score **1.417 and 1.464 nats** -- noise
  indistinguishable from signal. Unconditioned, the comparison is the one P3 is about. A
  conditional version would need the conditioning restricted to the same block, which is a
  third quantity again; it is not run here and is not claimed.

The four answers above are **not** settled by this file. If VERIFY rules the estimand the
other way -- conditional on the same block, say -- the change is one argument to
``info_nce_bound``, which takes ``cond`` for exactly that reason.

* **The ceiling is a ceiling, and a bound that reaches it has stopped measuring.**
  The estimator is the Donsker-Varadhan/InfoNCE lower bound, capped at ``log K`` by
  construction. At K=256 the cap is 5.545. A block reported *at* the cap is
  reported as "at the ceiling, so this is a lower bound and the true MI may be
  larger", never as an MI estimate -- the same disclosure
  ``trajectory_diversity_report`` makes about ``ln n`` (``PROTOCOL.md`` Sec 5.8).

The comparison P3 reads is **intervention against static**, which are equal-dimensional
by construction (``dim_int`` = ``dim_static`` = 64). ``whole`` is reported for
completeness and is **not** a fair third competitor: 128 dimensions carry twice the
critic input, exactly as ``probes.py`` records for its ridge column.

No scikit-learn, for the reason ``probes.py`` gives: it is not a declared dependency.
torch is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

#: K in the appendix's "InfoNCE critic K=256". The world model trains with
#: ``info_k = 64``; E2 is a measurement at the pre-registered K and does not change
#: training.
INFO_K = 256

#: Fixed and identical for every block, so the comparison is paired.
CRITIC_WIDTH = 256
STEPS = 400
LR = 1e-3
WEIGHT_DECAY = 0.0

BLOCKS = ("intervention", "static", "whole")


@dataclass
class BlockMI:
    """One block's bound, with everything needed to read it."""

    block: str
    dim: int
    estimate_nats: float
    ceiling_nats: float
    at_ceiling: bool
    n_eval: int
    k: int
    steps: int
    #: The bound on the critic's own training half, for comparison. A large gap
    #: between this and `estimate_nats` is overfitting, and the reader should see it
    #: rather than have it hidden by the split that prevents it mattering.
    estimate_on_fit_half_nats: float = field(default=float("nan"))

    def as_dict(self) -> dict:
        return {
            "block": self.block,
            "dim": int(self.dim),
            "estimate_nats": float(self.estimate_nats),
            "ceiling_nats": float(self.ceiling_nats),
            "fraction_of_ceiling": float(self.estimate_nats / self.ceiling_nats)
            if self.ceiling_nats > 0 else float("nan"),
            "at_ceiling": bool(self.at_ceiling),
            "n_eval": int(self.n_eval),
            "k": int(self.k),
            "steps": int(self.steps),
            "estimate_on_fit_half_nats": float(self.estimate_on_fit_half_nats),
        }


def _critic(in_dim: int, width: int = CRITIC_WIDTH) -> nn.Module:
    """The same 2-layer MLP shape ``WorldModel`` builds for its own critic."""
    return nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(), nn.Linear(width, 1))


def info_nce_bound(critic: nn.Module, block: torch.Tensor, a_emb: torch.Tensor,
                   cond: torch.Tensor | None = None) -> torch.Tensor:
    """``E[ log( e^{c(x,a_1)} / ((1/K) sum_k e^{c(x,a_k)}) ) ]``, the bound at ceiling ``log K``.

    `block` is (B, d_block), `a_emb` is (B, K, A) with the **true** action at index 0, and
    `cond` is an optional (B, d) conditioning tensor. **E2 passes no conditioning**, and the
    reason is in this module's docstring: conditioning on the whole latent hands every
    block's critic the intervention block.

    A second reason `cond` is not a drop-in refinement, from VERIFY 068: with `cond` passed,
    a critic scoring (block, cond) against negatives drawn from the **unconditional** rho
    bounds ``I(block, cond ; A)``, not ``I(block ; A | cond)``. A genuinely conditional bound
    needs its negatives drawn from ``p(a | cond)``, and this module draws from rho. So for
    ``cond = z``, which contains every block, the conditioned static bound, the conditioned
    intervention bound and the unconditioned ``whole`` bound are **one quantity measured
    three times** -- VERIFY reproduced them agreeing within 0.0014 nats. The argument is
    kept for a caller that supplies both a block-restricted conditioning and matching
    negatives; at ``encode(o_0)`` no such caller exists, since the conditioning would
    determine the block.

    Written as one function so the estimator and its tests score the bound identically and
    the ceiling term lives in exactly one place.
    """
    k = a_emb.shape[1]
    parts = [block.unsqueeze(1).expand(-1, k, -1), a_emb]
    if cond is not None:
        parts.append(cond.unsqueeze(1).expand(-1, k, -1))
    scores = critic(torch.cat(parts, dim=-1)).squeeze(-1)           # (B, K)
    return (scores[:, 0] - torch.logsumexp(scores, dim=1) + math.log(k)).mean()


def _blocks_of(z: torch.Tensor, dim_static: int) -> dict:
    return {
        "static": z[..., :dim_static],
        "intervention": z[..., dim_static:],
        "whole": z,
    }


def block_mi_estimates(
    model,
    z: torch.Tensor,
    actions: torch.Tensor,
    negatives: torch.Tensor,
    *,
    blocks: tuple = BLOCKS,
    steps: int = STEPS,
    lr: float = LR,
    seed: int = 0,
    at_ceiling_tol: float = 1e-2,
) -> dict:
    """Fit one critic per block on half the rows, read the bound on the other half.

    `z` is (B, d) = ``encode(o_0)`` with no gradient attached, `actions` is (B, n_agents)
    the true intervention, and `negatives` is (B, K-1, n_agents) drawn from the same rho.
    The action embedding is the **model's own**, frozen: an embedding fitted per block
    would make the blocks incomparable, and a random one would throw away the structure
    the critic is meant to read the action through.

    Returns ``{block: BlockMI.as_dict()}`` plus a ``_shared`` entry holding what every
    block was measured under, so a record carries its own provenance.
    """
    if negatives.shape[0] != z.shape[0] or actions.shape[0] != z.shape[0]:
        raise ValueError(
            f"z, actions and negatives must agree on the batch: {tuple(z.shape)}, "
            f"{tuple(actions.shape)}, {tuple(negatives.shape)}"
        )
    k = int(negatives.shape[1]) + 1
    n = int(z.shape[0])
    if n < 4:
        raise ValueError(f"need at least 4 rows to split into fit and evaluation halves, got {n}")

    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=generator)
    cut = n // 2
    fit_idx, eval_idx = order[:cut], order[cut:]

    with torch.no_grad():
        candidates = torch.cat([actions.unsqueeze(1), negatives], dim=1)   # (B, K, n_agents)
        a_emb = model.action_embed(candidates).detach()                    # (B, K, A)
    z = z.detach()

    out: dict = {"_shared": {
        "k": k, "ceiling_nats": math.log(k), "steps": steps, "lr": lr, "seed": seed,
        "n_fit": int(len(fit_idx)), "n_eval": int(len(eval_idx)),
        "critic_width": CRITIC_WIDTH, "at_ceiling_tol": at_ceiling_tol,
        "action_embed": "the model's own, frozen",
        "estimand": "I(block; A), unconditioned -- see the module docstring",
    }}

    all_blocks = _blocks_of(z, int(model.cfg.dim_static))
    for name in blocks:
        if name not in all_blocks:
            raise ValueError(f"unknown block {name!r}; expected one of {tuple(all_blocks)}")
        b = all_blocks[name]
        torch.manual_seed(seed)          # same initialisation for every block
        critic = _critic(b.shape[-1] + a_emb.shape[-1]).to(z.device)
        opt = torch.optim.Adam(critic.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = -info_nce_bound(critic, b[fit_idx], a_emb[fit_idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            held = float(info_nce_bound(critic, b[eval_idx], a_emb[eval_idx]))
            fitted = float(info_nce_bound(critic, b[fit_idx], a_emb[fit_idx]))
        out[name] = BlockMI(
            block=name, dim=int(b.shape[-1]), estimate_nats=held,
            ceiling_nats=math.log(k), at_ceiling=held >= math.log(k) - at_ceiling_tol,
            n_eval=int(len(eval_idx)), k=k, steps=steps,
            estimate_on_fit_half_nats=fitted,
        ).as_dict()
    return out


def e2_metrics(estimates: dict) -> dict:
    """The flat metrics a record carries, including the paired difference P3 reads.

    ``mi_gap_nats`` is intervention minus static, the equal-dimensional comparison;
    the ``whole`` column is deliberately absent from it.
    """
    inter, static = estimates.get("intervention"), estimates.get("static")
    flat = {f"mi_{name}_nats": estimates[name]["estimate_nats"]
            for name in BLOCKS if name in estimates}
    flat.update({f"mi_{name}_at_ceiling": estimates[name]["at_ceiling"]
                 for name in BLOCKS if name in estimates})
    if inter is not None and static is not None:
        flat["mi_gap_nats"] = inter["estimate_nats"] - static["estimate_nats"]
        flat["mi_gap_is_a_lower_bound"] = bool(inter["at_ceiling"])
    flat["mi_ceiling_nats"] = estimates["_shared"]["ceiling_nats"]
    flat["mi_k"] = estimates["_shared"]["k"]
    return flat

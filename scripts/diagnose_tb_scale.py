#!/usr/bin/env python
"""How far can trajectory balance converge, against the model reward's dynamic range?

Evidence for VERIFY report 009's blocking issue and for ESC-006. On a 9-plan tree whose reward is
`log R_hat(u) = shift + spread * W[u]` with `W` a fixed 3x3 standard normal draw (so the spread of
`log R_hat` across plans is about `4 * spread` nats), it trains the real phase-2 trainer and
reports the final TB loss for each (spread, beta_end, steps).

Two things it separates, which the single number in VERIFY's check cannot:

* the **offset**: `log R_hat` sits about -1,000 nats from zero on GRN-500 while `log Z` starts at
  0. That is fixed by the baseline of D-31, and `--mode offset` shows it: the same run with and
  without the baseline.
* the **spread**: TB has to represent `log R~ = beta * log R_hat` with the policy's log-probs, so
  what it can fit is bounded by the *tempered* dynamic range `beta * spread`, no matter how many
  steps it is given. `--mode spread` shows that, and it is what ESC-006 is about.
* **what the leftover loss is made of**: at a large tempered spread the target is nearly a point
  mass, and TB asks `log P_F` of a plan the policy has (correctly) abandoned to equal
  `beta * log R_hat - log Z`, which is hundreds of nats below zero. Those plans reach the batch
  only through the epsilon-uniform branch, so the loss keeps a heavy tail while the sampler itself
  is already exact. `--mode sampler` reports both sides -- the TB loss *and* the regret of the
  returned plan against the enumerated optimum -- over 5 training seeds.

Nothing here is a paper number: it is a property of the objective, written under `results/_smoke/`.
"""
from __future__ import annotations

import argparse
import time

import torch

from latentflow.planners.gfn import GFlowNetPlanner, PlannerConfig
from latentflow.planners.train import TBTrainConfig, train_tb
from latentflow.utils.results import save_result

W = torch.randn(3, 3, generator=torch.Generator().manual_seed(1))
SPREADS = (10.0, 1.0, 0.37)
BETA_ENDS = (16.0, 1.0)


def reward(shift: float, spread: float):
    def log_r_hat(plans: torch.Tensor) -> torch.Tensor:
        a = plans[:, :, 0]
        return shift + spread * W[a[:, 0], a[:, 1]]
    return log_r_hat


def run(shift: float, spread: float, beta_end: float, steps: int, init_logz: bool = True,
        logz_lr: float = 1e-2, batch_size: int = 64) -> dict:
    torch.manual_seed(0)
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8,
                                            head_width=32, logz_lr=logz_lr,
                                            beta_start=1.0, beta_end=beta_end))
    history = train_tb(planner, torch.zeros(1, 8), reward(shift, spread),
                       TBTrainConfig(steps=steps, batch_size=batch_size, init_logz=init_logz))
    last = history[-1]
    return {"tb_loss": last["tb_loss"], "residual_mean": last["residual_mean"],
            "log_z": last["log_z"], "logz_baseline": last["logz_baseline"],
            "tempered_spread": beta_end * spread * float(W.max() - W.min())}


PLANS_ALL = torch.tensor([[[i], [j]] for i in range(3) for j in range(3)])
TAIL = 200          # steps of history the tail statistics are taken over
SAMPLER_SEEDS = 5


def sampler_probe(shift: float, spread: float, beta_end: float, steps: int, seed: int,
                  n_eval: int = 1024, k_best: int = 32) -> dict:
    """Train once, then ask the two questions separately: what is the TB loss, and is the plan the
    planner returns the best of the nine? `regret` is in nats of `log R_hat`, so 0 means the
    planner returns an optimal plan; rules S (one sample) and B (best of `k_best`) of `app:rules`.
    """
    log_r_hat = reward(shift, spread)
    log_r_all = log_r_hat(PLANS_ALL)
    best, argmax = float(log_r_all.max()), int(log_r_all.argmax())
    torch.manual_seed(seed)
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8,
                                            head_width=32, logz_lr=1e-2,
                                            beta_start=1.0, beta_end=beta_end))
    history = train_tb(planner, torch.zeros(1, 8), log_r_hat,
                       TBTrainConfig(steps=steps, batch_size=64))
    tail = sorted(d["tb_loss"] for d in history[-TAIL:])
    with torch.no_grad():
        sampled = planner.sample(torch.zeros(n_eval, 8), n_eval, epsilon=0.0)
        log_r_s = log_r_hat(sampled)
        leaf = sampled[:, 0, 0] * 3 + sampled[:, 1, 0]
        log_r_b = log_r_hat(planner.sample(torch.zeros(k_best, 8), k_best, epsilon=0.0)).max()
    return {"tb_loss_last": history[-1]["tb_loss"],
            "tb_loss_tail_mean": sum(tail) / len(tail),
            "tb_loss_tail_median": tail[len(tail) // 2],
            "tb_loss_tail_max": tail[-1],
            "regret_rule_s": best - float(log_r_s.mean()),
            "regret_rule_b": best - float(log_r_b),
            "p_argmax": float((leaf == argmax).float().mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=("offset", "spread", "sampler", "all"))
    ap.add_argument("--shift", type=float, default=-1000.0,
                    help="GRN-500's log R_hat is about -1,000 (pilot median -1,064.7)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--long-steps", type=int, default=20000)
    ap.add_argument("--results-root", default="results/_smoke")
    args = ap.parse_args()
    t0, metrics = time.time(), {}

    if args.mode in ("offset", "all"):
        print(f"the offset: log R_hat = {args.shift} +- 1 nat, beta = 1, {args.steps} steps")
        for init in (True, False):
            out = run(args.shift, 1.0, 1.0, args.steps, init_logz=init)
            metrics[f"tb_loss_baseline_{'on' if init else 'off'}"] = out["tb_loss"]
            metrics[f"log_z_baseline_{'on' if init else 'off'}"] = out["logz_baseline"]
            print(f"  baseline {'on ' if init else 'off'}: TB loss {out['tb_loss']:12.4g}  "
                  f"log Z {out['log_z']:10.1f}  (offset {out['logz_baseline']:10.1f})")

    if args.mode in ("spread", "all"):
        print(f"{'spread':>8} {'beta_end':>9} {'steps':>7} {'tempered':>9} {'TB loss':>12} "
              f"{'rms resid':>10}")
        for spread in SPREADS:
            for beta_end in BETA_ENDS:
                for steps in (args.steps, args.long_steps):
                    out = run(args.shift, spread, beta_end, steps)
                    key = f"tb_loss_spread{spread:g}_beta{beta_end:g}_steps{steps}"
                    metrics[key] = out["tb_loss"]
                    metrics[f"tempered_spread_spread{spread:g}_beta{beta_end:g}"] = \
                        out["tempered_spread"]
                    print(f"{spread:8.3f} {beta_end:9.1f} {steps:7d} "
                          f"{out['tempered_spread']:9.1f} {out['tb_loss']:12.4g} "
                          f"{out['tb_loss'] ** 0.5:10.3f}", flush=True)

    if args.mode in ("sampler", "all"):
        spread, beta_end = SPREADS[0], BETA_ENDS[0]
        print(f"the sampler, at the scale of tests/verify/check_logz_scale.py "
              f"(spread {spread:g}, beta_end {beta_end:g}, {args.steps} steps), "
              f"{SAMPLER_SEEDS} training seeds")
        print(f"{'seed':>5} {'TB last':>10} {'tail mean':>10} {'tail med':>10} {'tail max':>10} "
              f"{'regret S':>9} {'regret B':>9} {'p(argmax)':>10}")
        for seed in range(SAMPLER_SEEDS):
            out = sampler_probe(args.shift, spread, beta_end, args.steps, seed)
            for k, v in out.items():
                metrics[f"sampler_seed{seed}_{k}"] = v
            print(f"{seed:5d} {out['tb_loss_last']:10.4g} {out['tb_loss_tail_mean']:10.4g} "
                  f"{out['tb_loss_tail_median']:10.4g} {out['tb_loss_tail_max']:10.4g} "
                  f"{out['regret_rule_s']:9.4f} {out['regret_rule_b']:9.4f} "
                  f"{out['p_argmax']:10.3f}", flush=True)

    path = save_result(args.results_root, "tb-scale-diagnostic", "synthetic-9-plan-tree",
                       "trajectory_balance", 0, metrics,
                       {"shift": args.shift, "steps": args.steps,
                        "long_steps": args.long_steps, "spreads": list(SPREADS),
                        "beta_ends": list(BETA_ENDS), "mode": args.mode,
                        "sampler_seeds": SAMPLER_SEEDS, "tail_steps": TAIL,
                        "note": "ESC-006 / VERIFY 009 evidence; a property of the objective"},
                       device="cpu", wall_time_s=time.time() - t0)
    print(f"-> {path}")


if __name__ == "__main__":
    main()

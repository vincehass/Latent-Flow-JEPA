"""E5's coordination-game panel: the one place `prop:softnash`(c) is checked exactly (M3.2).

`docs/EXPERIMENTS.md` E5 sweeps `beta in {1,2,4,8,16}` plus a linear `1 -> 16` anneal and reports
NashConv against the bound `T * sum_i log|A_i| / beta`, with a Spearman trend, on three tasks:
the coordination game, Maze2D-2 and GRN-500-2A. **This script is the coordination game only**, and
it is the one of the three that needs neither a world model nor a cluster:

* the game's joint action space is `2^2 = 4` plans, so `CoordinationGame.exact_nashconv` enumerates
  it and NashConv is computed, not estimated -- `latentflow/eval/metrics.py::nashconv` samples
  (64 opponents x 200 candidates) and can only bound it from below;
* `ex:qre` sets `u = log R_hat` equal to the payoff, so the planner trains against the game's own
  exact log-reward and there is no `D z_T` to approximate it with. Phase 1 does not exist here.

That is why E5's other two panels are blocked (Maze2D-2 on ESC-019, GRN-500-2A on the go/no-go in
`docs/BUDGET.md`) and this one is not. The figure is `scripts/fig_e5.py`, which takes the JSON
`--aggregate` writes here; until the other two panels exist it draws one panel, which is the honest
state of the experiment rather than a gap filled in.

The training loop is `tests/test_planners.py::test_trained_product_sampler_stays_under_the_soft_nash
_bound`'s, at the protocol's planner budget and across the protocol's ten seeds instead of one.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from latentflow.envs.coordination import CoordinationGame
from latentflow.planners.gfn import GFlowNetPlanner, PlannerConfig
from latentflow.planners.train import TBTrainConfig, train_tb
from latentflow.stats.trends import softnash_bound
from latentflow.utils.results import peak_rss_mb, save_result
from latentflow.utils.seed import seed_everything

EXPERIMENT = "e5_coordination"
TASK = "coordination"
METHOD = "lf_gfn_product"          # E5 is LF-GFN-(x) alone; the sweep is over beta, not method
BETAS = (1.0, 2.0, 4.0, 8.0, 16.0)
ANNEALED = "annealed"              # the linear 1 -> 16 schedule, reported as one extra point
TB_STEPS = 2000                    # the protocol's phase-2 budget (configs/base.yaml planner.steps)
BATCH_SIZE = 64
# The panel name `scripts/fig_e5.py` titles this task with. Spelled once, and pinned by
# `tests/test_e5_coordination.py` against the figure's own self-test, so the aggregate JSON and the
# figure cannot drift the way `task_label` and `tab:twoagent` nearly did (build report 047 2.2).
PANEL = "Coordination game"


def action_sizes(game: CoordinationGame) -> tuple[int, ...]:
    """One size per agent. `CoordinationGame` stores `n_actions` once because every agent has the
    same menu; the planners and `softnash_bound` both want it per agent."""
    return (int(game.n_actions),) * int(game.n_agents)


def beta_label(beta: float | str) -> str:
    """The sub-experiment directory. `save_result` uses `experiment` verbatim, so two runs that
    differ only in beta would otherwise collide on one path."""
    return ANNEALED if beta == ANNEALED else f"beta_{int(beta) if float(beta).is_integer() else beta}"


def train_one(game: CoordinationGame, beta: float | str, seed: int,
              steps: int = TB_STEPS) -> tuple[np.ndarray, dict]:
    """Train the product sampler and return `(q, diagnostics)`; `q` is per-agent, rows summing to 1.

    `beta_start != beta_end` is the anneal; the fixed points set both to the same value, which is
    what makes them comparable to the bound at that beta rather than to a schedule's endpoint.
    """
    seed_everything(seed)
    b0, b1 = (1.0, 16.0) if beta == ANNEALED else (float(beta), float(beta))
    cfg = PlannerConfig(action_sizes=action_sizes(game), horizon=game.horizon,
                        latent_dim=4, head_width=32, variant="product",
                        explore_eps=0.1, logz_lr=1e-2, beta_start=b0, beta_end=b1)
    planner = GFlowNetPlanner(cfg)

    payoffs = torch.tensor(game.all_payoffs(), dtype=torch.float32)
    lookup = {tuple(p.reshape(-1).tolist()): i for i, p in enumerate(game.joint_plans)}

    def log_r_hat(batch: torch.Tensor) -> torch.Tensor:
        idx = torch.tensor([lookup[tuple(p.reshape(-1).tolist())] for p in batch.numpy()])
        return payoffs[idx]

    z0 = torch.zeros(1, cfg.latent_dim)
    history = train_tb(planner, z0, log_r_hat,
                       TBTrainConfig(steps=steps, batch_size=BATCH_SIZE, policy_lr=5e-3))

    own = torch.tensor(game.own_plans(), dtype=torch.long)
    q = planner.own_plan_log_probs(z0, own).exp().detach().numpy()
    q = q / q.sum(axis=1, keepdims=True)
    tail = history[-20:] if history else []
    diag = {"phase2_steps": float(len(history))}
    if tail:
        diag["tb_loss_final"] = float(np.mean([h["tb_loss"] for h in tail]))
        diag["log_z_final"] = float(np.mean([h["log_z"] for h in tail]))
        diag["beta_final"] = float(tail[-1]["beta"])
    return q, diag


def measure(game: CoordinationGame, q: np.ndarray, beta: float | str) -> dict:
    """Every number the panel and P4 read, computed exactly from `q`.

    The bound is taken from `latentflow/stats/trends.py::softnash_bound`, the same function the
    figure plots, rather than from `game.nashconv_bound` -- they must agree, and
    `tests/test_e5_coordination.py` asserts they do. Reporting the one the figure does not use
    would let a disagreement hide.
    """
    # The anneal ends at 16, so that is the beta its bound is read at; reporting it against beta=1
    # would compare a 16-tempered sampler to a 16x looser bound.
    b = 16.0 if beta == ANNEALED else float(beta)
    bound = float(softnash_bound(game.horizon, list(action_sizes(game)), b))
    nc = float(game.exact_nashconv(q))
    # the quantisation `q` carries in from the planner, in NashConv's own units: payoffs are O(1)
    # here, so one eps of probability is about one eps of NashConv
    eps = float(np.finfo(np.asarray(q).dtype).eps) if np.asarray(q).dtype.kind == "f" else 0.0
    eps = max(eps, float(np.finfo(np.float32).eps))   # q is float32 upstream even if cast since
    qre = game.logit_qre(b)
    return {
        "nashconv_exact": nc,
        "nashconv_bound": bound,
        "below_bound": float(nc <= bound),
        "bound_slack": bound - nc,
        "expected_payoff": float(game.expected_payoff(q)),
        "best_payoff": float(game.best_payoff),
        "f_beta": float(game.f_beta(q, b)),
        # how far the trained sampler is from the exact logit-QRE it is meant to approximate:
        # total variation over each agent's own-plan distribution, worst agent reported
        "qre_total_variation_max": float(np.max(0.5 * np.abs(q - qre).sum(axis=1))),
        "beta_effective": b,
        # --- how much of this number is real, which at beta=16 is a live question
        # `exact_nashconv` is float64, but `q` reaches it from the planner as torch float32, so the
        # probabilities near 1 are quantised at eps = 2^-23 and NashConv inherits that. At beta=16
        # the measured values are exact integer multiples of it (3,3,3,4,4,4,4,5,6,6 x 1.1921e-07
        # over the ten seeds), i.e. the sampler is at the resolution floor of its own output rather
        # than at a value anybody measured. Recording the floor beside the number is what stops
        # `4.7684e-07` being read, or written into a caption, as four significant figures.
        # It changes no verdict here: the bound at beta=16 is 0.0866, five orders of magnitude up.
        "nashconv_resolution": float(eps),
        "nashconv_quanta": float(nc / eps) if eps > 0 else float("nan"),
        "nashconv_at_resolution_floor": float(nc < 100 * eps),
    }


def run(results_root: Path, seeds, betas, steps: int, experiment: str) -> list[Path]:
    game = CoordinationGame()
    written = []
    for beta in betas:
        for seed in seeds:
            t0 = time.time()
            q, diag = train_one(game, beta, seed, steps=steps)
            metrics = {**measure(game, q, beta), **diag}
            cfg = {
                "task": {"name": TASK, "n_agents": int(game.n_agents),
                         "action_sizes": list(action_sizes(game)), "horizon": game.horizon,
                         "payoffs": list(game.payoffs)},
                "method": {"name": METHOD, "variant": "product"},
                "planner": {"steps": steps, "batch_size": BATCH_SIZE,
                            "beta": beta if beta == ANNEALED else float(beta),
                            "log_reward_per_gene": False},
            }
            path = save_result(
                results_root, f"{experiment}/{beta_label(beta)}", TASK, METHOD, seed,
                metrics=metrics, config=cfg, device="cpu", wall_time_s=time.time() - t0,
                extra={"q": q.tolist(), "peak_rss_mb": peak_rss_mb(), "panel": PANEL})
            written.append(path)
            print(f"[e5] beta={beta!s:>8} seed={seed}  NashConv={metrics['nashconv_exact']:.6f}  "
                  f"bound={metrics['nashconv_bound']:.6f}  "
                  f"{'under' if metrics['below_bound'] else 'OVER'}  "
                  f"({time.time() - t0:.1f}s)")
    return written


def aggregate(results_root: Path, experiment: str) -> dict:
    """The JSON `scripts/fig_e5.py --data` reads, built only from records that exist.

    A beta with no records is left out rather than filled: a panel drawn from four betas is a
    partial experiment and says so, where a panel silently interpolated to five is a claim.
    """
    game = CoordinationGame()
    by_beta: dict[str, list[float]] = {}
    res_by_beta: dict[str, list[float]] = {}
    # The figure's SECOND row (instruction 073: the outcome above, the controlled quantity below)
    # is `nashconv_bound` and `bound_slack`, and both are read from the records rather than
    # recomputed from `softnash_bound`, because PROTOCOL 5.12 wants the figure copied from the run
    # that printed it. `fig_e5.py` still computes the bound from the formula and asserts the two
    # agree: the recorded number is what is drawn, the formula is the check on it.
    bound_by_beta: dict[str, list[float]] = {}
    slack_by_beta: dict[str, list[float]] = {}
    below_by_beta: dict[str, list[bool]] = {}
    final_by_beta: dict[str, list[float]] = {}
    annealed: list[float] = []
    annealed_res: list[float] = []
    annealed_bound: list[float] = []
    annealed_slack: list[float] = []
    annealed_below: list[bool] = []
    annealed_final: list[float] = []
    for beta in (*BETAS, ANNEALED):
        d = Path(results_root, experiment, beta_label(beta), TASK, METHOD)
        vals, res = [], []
        bounds_, slacks_, belows_, finals_ = [], [], [], []
        for p in sorted(d.glob("seed_*.json")):
            m = json.loads(p.read_text())["metrics"]
            vals.append(float(m["nashconv_exact"]))
            bounds_.append(float(m["nashconv_bound"]))
            slacks_.append(float(m["bound_slack"]))
            belows_.append(bool(m["below_bound"]))
            # `beta_final` is carried because beta = 16 and the anneal END at the same value and
            # are therefore drawn on top of each other (instruction 073 2.1 requirement 2). A
            # figure cannot say that two coincident markers must coincide; the number can.
            finals_.append(float(m["beta_final"]))
            # VERIFY report 054 note 1, ruled by ORCHESTRATOR instruction 032 3: the records
            # carry the resolution the NashConv was measured at and `figure_data.json` did not,
            # so the two points sitting on the float32 floor were indistinguishable in the plot
            # from measured ones -- and the figure, not the record, is what goes in the paper.
            #
            # BOTH fields are copied, and the FLAG is what the figure marks on. `measure` calls a
            # value floor-bound at `nc < 100 * eps`, and at beta = 16 the measured 4.77e-07 is
            # four quanta ABOVE a bare eps of 1.19e-07 -- so a figure that re-derived the test as
            # "at or below the resolution" would mark nothing and leave exactly the two points
            # report 048 section 4 is about looking measured. Two thresholds for one question is
            # how they come apart; the resolution travels so a reader sees the number, the flag
            # travels so there is one definition of it.
            res.append({"resolution": float(m["nashconv_resolution"]),
                        "at_floor": bool(m["nashconv_at_resolution_floor"]),
                        "quanta": float(m["nashconv_quanta"])})
        if not vals:
            continue
        if beta == ANNEALED:
            annealed, annealed_res = vals, res
            annealed_bound, annealed_slack = bounds_, slacks_
            annealed_below, annealed_final = belows_, finals_
        else:
            key = str(int(beta))
            by_beta[key] = vals
            res_by_beta[key] = res
            bound_by_beta[key] = bounds_
            slack_by_beta[key] = slacks_
            below_by_beta[key] = belows_
            final_by_beta[key] = finals_
    if not by_beta:
        raise SystemExit(f"no records under {Path(results_root, experiment)}; run without "
                         f"--aggregate first")
    spec = {"horizon": game.horizon, "action_sizes": list(action_sizes(game)),
            "nashconv_by_beta": by_beta, "nashconv_resolution_by_beta": res_by_beta,
            "nashconv_bound_by_beta": bound_by_beta, "bound_slack_by_beta": slack_by_beta,
            # `below_bound` is a FILTER OUTCOME, not a result (instruction 073 2.1 requirement 3):
            # it says the bound held, not that the method is good. It travels so the figure can
            # put it on a validity line, and it is deliberately not part of any panel's finding.
            "below_bound_by_beta": below_by_beta,
            "beta_final_by_beta": final_by_beta}
    if annealed:
        spec["nashconv_annealed"] = annealed
        spec["nashconv_annealed_resolution"] = annealed_res
        spec["nashconv_annealed_bound"] = annealed_bound
        spec["bound_slack_annealed"] = annealed_slack
        spec["below_bound_annealed"] = annealed_below
        spec["beta_final_annealed"] = annealed_final
    return {"tasks": {PANEL: spec}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--experiment", default=EXPERIMENT)
    ap.add_argument("--seeds", default="0-9", help="e.g. 0-9 or 0,3,7")
    ap.add_argument("--steps", type=int, default=TB_STEPS)
    ap.add_argument("--aggregate", metavar="OUT.json",
                    help="write the figure data from the records already on disk and stop")
    ap.add_argument("--smoke", action="store_true", help="2 seeds, 200 steps, under results/_smoke")
    args = ap.parse_args()

    if args.aggregate:
        data = aggregate(Path(args.results_root), args.experiment)
        Path(args.aggregate).parent.mkdir(parents=True, exist_ok=True)
        Path(args.aggregate).write_text(json.dumps(data, indent=2, sort_keys=True))
        spec = data["tasks"][PANEL]
        print(f"[e5] wrote {args.aggregate}: betas "
              f"{sorted(spec['nashconv_by_beta'], key=float)}, "
              f"{len(next(iter(spec['nashconv_by_beta'].values())))} seeds each"
              + (f", annealed {len(spec['nashconv_annealed'])} seeds"
                 if "nashconv_annealed" in spec else ", no annealed runs yet"))
        return 0

    if "-" in args.seeds:
        lo, hi = args.seeds.split("-")
        seeds = list(range(int(lo), int(hi) + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",")]
    experiment = args.experiment
    steps = args.steps
    if args.smoke:
        seeds, steps, experiment = seeds[:2], 200, f"_smoke/{experiment}"

    written = run(Path(args.results_root), seeds, (*BETAS, ANNEALED), steps, experiment)
    print(f"[e5] wrote {len(written)} records under "
          f"{Path(args.results_root, experiment)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

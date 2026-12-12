"""GRN-500 and GRN-500-2A (item M1.1). appendix section Tasks.

Spec: SERGIO, 500 genes, random regulatory graphs with mean in-degree 4 and Hill coefficients in
[2,4]; each intervention is followed by **1,000 integration micro-steps**; actions are no-op or
knockout of one of 500 genes; T=5; reward `exp(-||x_T - x*||^2)`. GRN-500-2A splits the genes
1-250 / 251-500 between two agents.

Why this module integrates the dynamics itself
----------------------------------------------
SERGIO's `simulate()` cannot express the task. It samples the *stationary* distribution of a DAG
level by level -- regulators are driven to steady state first, then their means become the
half-responses of the next level -- and it offers no way to say "take this state, knock a gene
out, and advance the whole system by 1,000 steps". The appendix's task needs exactly that, so any
faithful implementation has to drive the integration. This module therefore:

1. calls **SERGIO** once per graph to build the network and calibrate it (half-responses, decay,
   noise amplitude, basal rates) and to produce the unperturbed steady state `x_0`; then
2. integrates the **same** chemical-Langevin equations, vectorised over genes, to roll a plan out.

The equations are SERGIO's, taken from `SERGIO/sergio.py`:

    P_i(x)  = basal_i                                            if i is a master regulator
            = sum_j |K_ij| * hill(x_j; h_ij, n_ij, K_ij < 0)      otherwise
    hill(c; h, n, repressive) = c^n / (h^n + c^n), or 1 - that if repressive
                               (c = 0 gives 0, or 1 if repressive)
    decay_i = lambda_i * x_i
    dx_i    = dt * (P_i - decay_i)
              + sqrt(dt) * q_i * ( sqrt(P_i) dW_p + sqrt(decay_i) dW_d )     ['dpd' noise]
    x_i     = max(x_i + dx_i, 0)                                 [SERGIO clips at 0]

`tests/test_grn.py::test_production_rates_match_sergio_exactly` asserts term 1 against SERGIO's
own `calculate_prod_rate_` for every gene on a random state, which is where all the model content
lives. The step above is a synchronous Euler-Maruyama update of the joint system; SERGIO's
level-by-level schedule is a stationary-sampling device, not a trajectory, so there is nothing to
match there. Recorded as D-13.

A **knockout** forces the gene's production rate to 0. Its concentration then decays at rate
`lambda` and its regulatory influence disappears with it; it is not hard-zeroed, so the relaxation
is what the 1,000 micro-steps actually simulate.

Why a *population* of cells (D-14)
----------------------------------
`tab:cipe` has a **DE-gene F1** column for GRN-500, and the appendix defines DE genes by a
"Wilcoxon rank-sum test with Benjamini-Hochberg FDR 0.05". A rank-sum test needs a sample per
condition, so a single trajectory cannot produce that column at all. An observation is therefore
the **mean profile over `N_CELLS` cells** that share the graph and the interventions but have
independent CLE noise, and the cell matrix is kept where the DE test needs it. This also makes
`x_0` (SERGIO's mean over cells) and `x_T` the same kind of object. The appendix does not state a
cell count; `N_CELLS = 32` is a BUILD choice, recorded as D-14.

Start states (D-17)
-------------------
`o_0` varies across episodes. The appendix stores `(o_0, a_{0:4}, o_5)` per plan, says the expert
"depends only on `o_0` and the fixed graph", and averages CJAS over "1,000 test start states" --
all of which require a distribution over start states, not one fixed profile. The unperturbed
system has a stationary distribution, so `start_state_pool` draws one: `N_POOL_CELLS` cells
integrated from `x_0` for one burn-in segment, with each episode's start population a random
subsample of `N_CELLS` of them.

Reward scale: with 500 genes the stationary CLE fluctuation gives `||x_T - x*||^2` of order
`10^4 / N_CELLS`, so `R = exp(-||x_T - x*||^2)` is 0 in float32 for *every* plan. All reward
arithmetic therefore runs in log space (`log_reward`). SR is unaffected: it thresholds
`||x_T - x*||_2` against tau.
"""
from __future__ import annotations

import contextlib
import csv
import io
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ..utils.seed import make_rng
from .sergio_loader import load_sergio

N_GENES = 500
MEAN_IN_DEGREE = 4
HILL_RANGE = (2.0, 4.0)
MICRO_STEPS = 1000
HORIZON = 5
N_CELLS = 32                   # cells per condition; D-14, needed by the DE-gene F1 column
N_POOL_CELLS = 1024            # start-state pool per graph seed; D-17
DT = 0.01
NOOP = 0                       # action 0 = no-op; action g in 1..n_genes knocks out gene g-1


@dataclass
class GRNGraph:
    """A SERGIO-calibrated network, flattened for vectorised evaluation.

    Edge arrays are parallel: edge e says regulator `edge_reg[e]` acts on `edge_target[e]`.
    """

    n_genes: int
    is_mr: np.ndarray            # (n,) bool
    basal: np.ndarray            # (n,) production rate of master regulators, 0 elsewhere
    decay: np.ndarray            # (n,) lambda
    noise_q: np.ndarray          # (n,) q
    edge_target: np.ndarray      # (E,) int
    edge_reg: np.ndarray         # (E,) int
    edge_k_abs: np.ndarray       # (E,) |K|
    edge_repressive: np.ndarray  # (E,) bool, K < 0
    edge_hill: np.ndarray        # (E,) n
    edge_half: np.ndarray        # (E,) h, SERGIO's calibrated half-response
    steady_state: np.ndarray     # (n,) unperturbed x_0 from SERGIO
    graph_seed: int = -1

    def __post_init__(self) -> None:
        """Build the derived arrays the vectorised rate evaluation needs.

        Edges are grouped by target, so a target's contributions are one contiguous block and the
        sum over regulators is a segmented reduction rather than a scatter-add -- the difference
        matters because this runs once per micro-step per cell.
        """
        tgt = np.asarray(self.edge_target)
        if tgt.size and (np.diff(tgt) < 0).any():
            order = np.argsort(tgt, kind="stable")
            for name in ("edge_target", "edge_reg", "edge_k_abs", "edge_repressive",
                         "edge_hill", "edge_half"):
                setattr(self, name, np.asarray(getattr(self, name))[order])
            tgt = np.asarray(self.edge_target)
        self._tgt_ids, self._starts = (np.unique(tgt, return_index=True) if tgt.size
                                       else (tgt[:0], tgt[:0]))
        deg = np.diff(np.append(self._starts, tgt.size))
        # Every target gets exactly `mean_in_degree` regulators unless it has fewer lower-indexed
        # genes to choose from, so the uniform-degree reshape is the normal path.
        self._uniform_deg = int(deg[0]) if deg.size and bool(np.all(deg == deg[0])) else 0
        self._half_pow = np.power(np.asarray(self.edge_half, dtype=float),
                                  np.asarray(self.edge_hill, dtype=float))

    @property
    def n_edges(self) -> int:
        return int(self.edge_target.size)

    @property
    def mean_in_degree(self) -> float:
        return self.n_edges / self.n_genes

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f.name: np.asarray(getattr(self, f.name))
                                     for f in fields(self)})
        return path

    @classmethod
    def load(cls, path: str | Path) -> GRNGraph:
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        d["n_genes"] = int(d["n_genes"])
        d["graph_seed"] = int(d["graph_seed"])
        return cls(**d)


# --------------------------------------------------------------------------- graph construction
@contextlib.contextmanager
def _legacy_numpy_seed(seed: int):
    """Seed numpy's *legacy* global RNG, then put the caller's state back.

    SERGIO draws every one of its own random numbers from `np.random.*`, so without this a graph
    is not reproducible from `graph_seed` alone -- in particular the calibrated half-responses,
    which are mean regulator expressions from the steady-state run. The surrounding state is
    restored so sampling a graph never perturbs a caller's stream.
    """
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def _write_sergio_inputs(path_targets: Path, path_regs: Path, n_genes: int, mean_in_degree: int,
                         n_mr: int, hill_range: tuple[float, float],
                         rng: np.random.Generator) -> None:
    """SERGIO input files. Gene ids and the regulator count are parsed with int(), so no decimals.

    Gene i may only be regulated by genes of lower index, which makes the graph a DAG -- SERGIO
    requires one (`find_levels_`).
    """
    with open(path_targets, "w", newline="") as fh:
        w = csv.writer(fh)
        for g in range(n_mr, n_genes):
            k = min(mean_in_degree, g)
            parents = rng.choice(g, size=k, replace=False)
            strength = rng.uniform(1.0, 5.0, k) * rng.choice([-1.0, 1.0], k)
            hill = rng.uniform(*hill_range, k)
            w.writerow([g, k] + [int(p) for p in parents]
                       + [round(float(x), 4) for x in strength]
                       + [round(float(h), 4) for h in hill])
    with open(path_regs, "w", newline="") as fh:
        w = csv.writer(fh)
        for g in range(n_mr):
            w.writerow([g, round(float(rng.uniform(0.5, 4.0)), 4)])


def sample_graph(graph_seed: int, n_genes: int = N_GENES, mean_in_degree: int = MEAN_IN_DEGREE,
                 n_mr: int = 20, hill_range: tuple[float, float] = HILL_RANGE,
                 n_cells: int = 10, sampling_state: int = 5, dt: float = DT,
                 decay: float = 0.8, noise_params: float = 1.0,
                 workdir: str | Path | None = None) -> GRNGraph:
    """Sample a network and calibrate it with one SERGIO steady-state run.

    This is the expensive, once-per-graph step: it yields the half-responses the Hill functions
    need and the unperturbed steady state `x_0`. Cost is reported separately from the per-plan
    cost in `docs/BUDGET.md`.
    """
    if n_mr >= n_genes:
        # SERGIO reads the two input files independently and fails with a bare KeyError on the
        # first regulator that is not also a target, which is hard to read. Say it plainly.
        raise ValueError(f"n_mr={n_mr} must be smaller than n_genes={n_genes}")
    sergio = load_sergio()
    rng = make_rng(graph_seed, "grn-graph")
    work = Path(workdir) if workdir else Path.cwd() / f"_grn_graph_{graph_seed}"
    work.mkdir(parents=True, exist_ok=True)
    targets_f, regs_f = work / "targets.txt", work / "regs.txt"
    _write_sergio_inputs(targets_f, regs_f, n_genes, mean_in_degree, n_mr, hill_range, rng)

    sim = sergio(number_genes=n_genes, number_bins=1, number_sc=n_cells,
                 noise_params=noise_params, decays=decay, sampling_state=sampling_state,
                 noise_type="dpd", dt=dt)
    with _legacy_numpy_seed(int(rng.integers(0, 2**31 - 1))), \
            contextlib.redirect_stdout(io.StringIO()):       # SERGIO prints per level
        sim.build_graph(input_file_taregts=str(targets_f), input_file_regs=str(regs_f),
                        shared_coop_state=0)
        sim.simulate()
    return _graph_from_sim(sim, n_genes, graph_seed)


def _graph_from_sim(sim, n_genes: int, graph_seed: int = -1) -> GRNGraph:
    """Flatten a *simulated* SERGIO object into a `GRNGraph`.

    It has to be simulated already: the half-responses in `graph_[g]["params"][c][3]` are the
    mean regulator expressions, which `calculate_half_response_` only fills in during `simulate()`.
    """
    expr = np.asarray(sim.getExpressions())[0]               # (n_genes, n_cells), one bin

    is_mr = np.zeros(n_genes, dtype=bool)
    basal = np.zeros(n_genes)
    tgt, reg, k_abs, rep, hill, half = [], [], [], [], [], []
    for g in range(n_genes):
        node = sim.graph_[g]
        if "rates" in node:
            is_mr[g] = True
            basal[g] = float(np.asarray(node["rates"]).reshape(-1)[0])
            continue
        for reg_idx, strength, coop, half_resp in node["params"]:
            tgt.append(int(g)); reg.append(int(reg_idx))
            k_abs.append(abs(float(strength))); rep.append(float(strength) < 0)
            hill.append(float(coop)); half.append(float(half_resp))

    return GRNGraph(
        n_genes=n_genes, is_mr=is_mr, basal=basal,
        decay=np.asarray(sim.decayVector_, dtype=float).reshape(-1).copy(),
        noise_q=np.asarray(sim.noiseParamsVector_, dtype=float).reshape(-1).copy(),
        edge_target=np.asarray(tgt, dtype=np.int64), edge_reg=np.asarray(reg, dtype=np.int64),
        edge_k_abs=np.asarray(k_abs), edge_repressive=np.asarray(rep, dtype=bool),
        edge_hill=np.asarray(hill), edge_half=np.asarray(half),
        steady_state=expr.mean(axis=1), graph_seed=graph_seed,
    )


# ------------------------------------------------------------------------------------- dynamics
def _hill_frac(conc: np.ndarray, half_pow: np.ndarray, coop: np.ndarray) -> np.ndarray:
    """c^n / (h^n + c^n), with `half_pow = h^n` precomputed. c = 0 gives 0, as SERGIO's `hill_`."""
    conc = np.maximum(conc, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cn = np.power(conc, coop)
        frac = cn / (half_pow + cn)
    return np.where(conc > 0, frac, 0.0)


def hill(conc: np.ndarray, half: np.ndarray, coop: np.ndarray,
         repressive: np.ndarray) -> np.ndarray:
    """SERGIO's `hill_`, vectorised. c = 0 gives 0 (activating) or 1 (repressive)."""
    frac = _hill_frac(conc, np.power(half, coop), coop)
    return np.where(repressive, 1.0 - frac, frac)


def production_rates(x: np.ndarray, graph: GRNGraph,
                     knocked_out: np.ndarray | None = None) -> np.ndarray:
    """P_i(x), for `x` of shape (..., n_genes) -- the trailing axis is genes, the rest cells.

    Master regulators produce at their basal rate; knockouts produce nothing.
    """
    frac = _hill_frac(x[..., graph.edge_reg], graph._half_pow, graph.edge_hill)
    contrib = graph.edge_k_abs * np.where(graph.edge_repressive, 1.0 - frac, frac)
    if graph._uniform_deg:
        sums = contrib.reshape(*contrib.shape[:-1], -1, graph._uniform_deg).sum(axis=-1)
    else:
        sums = np.add.reduceat(contrib, graph._starts, axis=-1)
    rates = np.zeros(np.shape(x), dtype=float)
    rates[..., graph._tgt_ids] = sums
    rates[..., graph.is_mr] = graph.basal[graph.is_mr]
    if knocked_out is not None:
        rates = np.where(knocked_out, 0.0, rates)
    return rates


def cle_step(x: np.ndarray, graph: GRNGraph, rng: np.random.Generator,
             knocked_out: np.ndarray | None = None, dt: float = DT) -> np.ndarray:
    """One Euler-Maruyama micro-step of SERGIO's 'dpd' chemical Langevin equation."""
    rates = production_rates(x, graph, knocked_out)
    decay = graph.decay * x
    noise = graph.noise_q * (np.sqrt(rates) * rng.standard_normal(x.shape)
                             + np.sqrt(np.maximum(decay, 0.0)) * rng.standard_normal(x.shape))
    return np.maximum(x + dt * (rates - decay) + np.sqrt(dt) * noise, 0.0)


def integrate(x: np.ndarray, graph: GRNGraph, steps: int, rng: np.random.Generator,
              knocked_out: np.ndarray | None = None, dt: float = DT,
              record_every: int = 0) -> tuple[np.ndarray, np.ndarray | None]:
    """Advance `steps` micro-steps. With `record_every > 0` also return a trace of profiles."""
    trace = [] if record_every else None
    for s in range(steps):
        x = cle_step(x, graph, rng, knocked_out, dt)
        if record_every and (s + 1) % record_every == 0:
            trace.append(profile(x))
    return x, (np.asarray(trace) if trace else None)


def profile(cells: np.ndarray) -> np.ndarray:
    """The observation: the mean expression profile over cells (D-14). 1-D input passes through."""
    cells = np.asarray(cells)
    return cells if cells.ndim == 1 else cells.mean(axis=tuple(range(cells.ndim - 1)))


def action_to_gene(action: int) -> int | None:
    """Action 0 is the no-op; action g knocks out gene g-1."""
    return None if action == NOOP else action - 1


def initial_cells(graph: GRNGraph, n_cells: int = N_CELLS) -> np.ndarray:
    """A population with every cell at x_0, SERGIO's mean profile: the *seed* of a burn-in.

    Not a start state on its own -- it has no spread. The cells decorrelate during the following
    1,000 micro-steps (1/lambda = 1.25 time units, 125 micro-steps), which is what
    `test_population_reaches_stationarity_within_one_segment` checks and what `start_state_pool`
    uses to build start states.
    """
    return np.tile(np.asarray(graph.steady_state, dtype=float), (n_cells, 1))


def start_state_pool(graph: GRNGraph, graph_seed: int, n_pool: int = N_POOL_CELLS,
                     burn_in: int = MICRO_STEPS, dt: float = DT) -> np.ndarray:
    """A pool of unperturbed cells at stationarity, from which each episode's `o_0` is drawn.

    The appendix stores `(o_0, a_{0:4}, o_5)` per plan and says the expert "depends only on `o_0`
    and the fixed graph", so **`o_0` varies across episodes** (D-17); `app:metrics` likewise
    averages CJAS over "1,000 test start states". The unperturbed system has a stationary
    *distribution*, so a start state is a draw from it: integrate `n_pool` cells from `x_0` for
    one burn-in segment, then each episode's start population is a random `n_cells` subsample.

    One pool per graph seed costs `n_pool / n_cells` plan-segments (32 at the defaults, ~21
    CPU-s), and gives C(1024, 32) distinct start populations -- far more than the 35,000 training
    plans and 100 test episodes need, with no per-episode burn-in.
    """
    rng = make_rng(graph_seed, "grn-start-pool", n_pool, burn_in)
    x = np.tile(np.asarray(graph.steady_state, dtype=float), (n_pool, 1))
    x, _ = integrate(x, graph, burn_in, rng, dt=dt)
    return x


def draw_start_cells(pool: np.ndarray, rng: np.random.Generator,
                     n_cells: int = N_CELLS) -> np.ndarray:
    """One episode's start population: `n_cells` cells drawn without replacement from the pool."""
    pool = np.asarray(pool)
    if n_cells > pool.shape[0]:
        raise ValueError(f"pool has {pool.shape[0]} cells, asked for {n_cells}")
    return pool[rng.choice(pool.shape[0], size=n_cells, replace=False)].copy()


def rollout_plan(graph: GRNGraph, plan, rng: np.random.Generator, x0: np.ndarray | None = None,
                 micro_steps: int = MICRO_STEPS, dt: float = DT, n_cells: int = N_CELLS,
                 record_every: int = 0) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply each action of `plan`, integrating `micro_steps` after each (appendix section Tasks).

    Returns the final cell population, shape (n_cells, n_genes); `profile()` turns it into the
    observation. Knockouts persist: a gene knocked out at step t stays knocked out for the rest
    of the plan, so a plan is a *set* of interventions applied in order.
    """
    x = initial_cells(graph, n_cells) if x0 is None else np.asarray(x0, dtype=float).copy()
    if x.shape[-1] != graph.n_genes:
        raise ValueError(f"x0 has {x.shape[-1]} genes, graph has {graph.n_genes}")
    knocked = np.zeros(graph.n_genes, dtype=bool)
    traces = []
    for action in np.asarray(plan).reshape(-1):
        gene = action_to_gene(int(action))
        if gene is not None:
            knocked[gene] = True
        x, tr = integrate(x, graph, micro_steps, rng, knocked, dt, record_every)
        if tr is not None:
            traces.append(tr)
    return x, (np.concatenate(traces) if traces else None)


def reward(x_T: np.ndarray, x_star: np.ndarray) -> float:
    """R = exp(-||x_T - x*||^2) (appendix section Tasks). Returned in log space by `log_reward`."""
    return float(np.exp(log_reward(x_T, x_star)))


def log_reward(x_T: np.ndarray, x_star: np.ndarray) -> float:
    """log R. Over 500 genes `exp(-||.||^2)` underflows, so this is the usable form."""
    return float(-np.sum((x_T - x_star) ** 2))


def sample_uniform_plan(rng: np.random.Generator, n_genes: int = N_GENES,
                        horizon: int = HORIZON, n_agents: int = 1) -> np.ndarray:
    """A plan drawn uniformly over actions (no-op plus every single-gene knockout).

    For GRN-500-2A, agent i draws from its own half of the genes (1-250 / 251-500).
    """
    if n_agents == 1:
        return rng.integers(0, n_genes + 1, size=(horizon, 1))
    per = n_genes // n_agents
    out = np.empty((horizon, n_agents), dtype=np.int64)
    for i in range(n_agents):
        lo = i * per
        choice = rng.integers(0, per + 1, size=horizon)          # 0 = no-op
        out[:, i] = np.where(choice == 0, NOOP, lo + choice)
    return out

"""The coordination game of main.tex section Background, with *exact* NashConv (item M1.3).

Verbatim: "In the coordination game where two agents each pick A or B and both receive
u(A,A)=2, u(B,B)=1 and 0 otherwise, both agents playing B is a Nash equilibrium (neither gains by
switching alone) but earns 1 instead of 2."

`ex:qre` uses it with `u = log R_hat` equal to the payoff, T=1 and two actions per agent, so
`prop:softnash`(c)'s bound is `eps_i <= log 2 / beta` per agent and
`NashConv <= T * sum_i log|A_i| = 2 log 2 / beta`.

The point of this environment is that the joint action space is small enough to enumerate, so
NashConv, the logit-QRE and the entropy-regularised objective `F_beta` are all computed exactly
rather than estimated -- which is what makes it the one place E5 can check the bound itself
instead of a sampled lower bound on it. `latentflow/metrics` estimates NashConv by sampling
(64 opponents x 200 candidates); `tests/test_coordination.py` checks the estimate never exceeds
the exact value here.

Action 0 is "A", action 1 is "B". The payoff of a plan is `payoffs[k]` if every agent plays
action `k` at every step, and 0 otherwise, so the generalisation to N agents, |A| actions and
horizon T keeps exactly one optimal and `len(payoffs) - 1` suboptimal coordinated equilibria.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

DEFAULT_PAYOFFS = (2.0, 1.0)
MAX_ENUMERATED = 1 << 20          # refuse to enumerate a space that will not fit in memory


@dataclass
class CoordinationGame:
    """Exactly enumerable cooperative game. Defaults are the two-agent game of the paper."""

    n_agents: int = 2
    n_actions: int = 2
    horizon: int = 1
    payoffs: tuple[float, ...] = DEFAULT_PAYOFFS
    _plans: np.ndarray = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if len(self.payoffs) > self.n_actions:
            raise ValueError("more coordinated payoffs than actions")
        if self.n_plans > MAX_ENUMERATED:
            raise ValueError(f"{self.n_plans} joint plans is too many to enumerate exactly")
        self._plans = np.array(
            list(itertools.product(range(self.n_actions),
                                   repeat=self.horizon * self.n_agents)), dtype=np.int64
        ).reshape(-1, self.horizon, self.n_agents)

    # ------------------------------------------------------------------ the game itself
    @property
    def n_own_plans(self) -> int:
        """Plans available to one agent: |A|^T."""
        return self.n_actions ** self.horizon

    @property
    def n_plans(self) -> int:
        """Joint plans: |A|^(N T)."""
        return self.n_actions ** (self.horizon * self.n_agents)

    @property
    def joint_plans(self) -> np.ndarray:
        """(n_plans, T, N) every joint plan, in `itertools.product` order."""
        return self._plans

    def payoff(self, plan: np.ndarray) -> np.ndarray:
        """u(a) for plans of shape (..., T, N). Shared by all agents (cooperative game)."""
        plan = np.asarray(plan)
        out = np.zeros(plan.shape[:-2], dtype=float)
        flat = plan.reshape(*plan.shape[:-2], -1)
        for k, value in enumerate(self.payoffs):
            out = np.where((flat == k).all(axis=-1), float(value), out)
        return out

    def log_reward(self, plan: np.ndarray) -> np.ndarray:
        """`ex:qre` sets `u = log R_hat`, so the payoff *is* the log-reward."""
        return self.payoff(plan)

    def all_payoffs(self) -> np.ndarray:
        """(n_plans,) payoff of every joint plan."""
        return self.payoff(self._plans)

    @property
    def best_payoff(self) -> float:
        return float(max(self.payoffs))

    def nashconv_bound(self, beta: float) -> float:
        """`prop:softnash`(c): NashConv(q_hat) <= (T / beta) * sum_i log|A_i|."""
        return self.horizon * self.n_agents * float(np.log(self.n_actions)) / beta

    # ---------------------------------------------------------- product distributions
    def own_plans(self) -> np.ndarray:
        """(n_own_plans, T) every plan one agent can play."""
        return np.array(list(itertools.product(range(self.n_actions), repeat=self.horizon)),
                        dtype=np.int64)

    def joint_from_own(self, own_index: np.ndarray) -> np.ndarray:
        """Assemble a joint plan (T, N) from one own-plan index per agent."""
        own = self.own_plans()
        return np.stack([own[int(i)] for i in own_index], axis=-1)

    def _check_product(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if q.shape != (self.n_agents, self.n_own_plans):
            raise ValueError(f"expected q of shape {(self.n_agents, self.n_own_plans)}, got "
                             f"{q.shape}")
        if not np.allclose(q.sum(axis=1), 1.0):
            raise ValueError("each agent's distribution must sum to 1")
        return q

    def joint_probabilities(self, q: np.ndarray) -> np.ndarray:
        """Probability of every joint plan under the product `q` (N, n_own_plans).

        `joint_plans` is in `itertools.product` order over (t, agent) pairs, so agent i's own
        plan index is read off the digits of the joint index in base |A|.
        """
        q = self._check_product(q)
        idx = self._own_indices()
        return np.prod(q[np.arange(self.n_agents), idx], axis=1)

    def _own_indices(self) -> np.ndarray:
        """(n_plans, N) the own-plan index of each agent in each joint plan."""
        base = self.n_actions ** np.arange(self.horizon - 1, -1, -1)
        return (self._plans * base[None, :, None]).sum(axis=1)

    def expected_payoff(self, q: np.ndarray) -> float:
        return float(self.joint_probabilities(q) @ self.all_payoffs())

    def exact_nashconv(self, q: np.ndarray) -> float:
        """Exact NashConv of a product distribution: no sampling, no floor needed beyond the spec.

        For agent i, the best-response gain is
        `max_{u^i} E_{q^-i}[u(u^i, u^-i)] - E_q[u]`, floored at 0 (`app:metrics`), and NashConv is
        the sum over agents. The max is over all of agent i's plans, so the gain is exact and
        cannot be negative up to floating point; the floor is kept so the value matches the
        estimator's definition exactly.
        """
        q = self._check_product(q)
        total = 0.0
        joint = self.expected_payoff(q)
        for i in range(self.n_agents):
            total += max(0.0, float(self.best_response_values(q, i).max()) - joint)
        return total

    def best_response_values(self, q: np.ndarray, agent: int) -> np.ndarray:
        """(n_own_plans,) `E_{q^-i}[u(u^i, u^-i)]` for each plan of `agent`."""
        q = self._check_product(q)
        idx = self._own_indices()                             # (n_plans, N)
        others = np.ones(self.n_plans)
        for j in range(self.n_agents):
            if j != agent:
                others = others * q[j, idx[:, j]]
        weighted = others * self.all_payoffs()
        return np.bincount(idx[:, agent], weights=weighted, minlength=self.n_own_plans)

    def entropy(self, q: np.ndarray) -> np.ndarray:
        """(N,) entropy of each agent's own-plan distribution, in nats."""
        q = self._check_product(q)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(q > 0, -q * np.log(q), 0.0)
        return terms.sum(axis=1)

    def f_beta(self, q: np.ndarray, beta: float) -> float:
        """`prop:softnash`(a): F_beta(q) = E_q[u] + (1/beta) sum_i H(q^i)."""
        return self.expected_payoff(q) + float(self.entropy(q).sum()) / beta

    def tempered_target(self, beta: float) -> np.ndarray:
        """(n_plans,) `p_beta(a) = R_hat(a)^beta / Z_beta` with `log R_hat = u`."""
        logits = beta * self.all_payoffs()
        logits = logits - logits.max()
        p = np.exp(logits)
        return p / p.sum()

    def logit_qre(self, beta: float, tol: float = 1e-14, max_iter: int = 100_000,
                  q0: np.ndarray | None = None, damping: float = 0.5) -> np.ndarray:
        """A logit-QRE of `prop:softnash`(b), by damped fixed-point iteration on the soft replies.

        `q^i(u^i) ∝ exp(beta * E_{q^-i}[u(u^i, u^-i)])`. Which equilibrium is reached depends on
        `q0` -- the paper says so explicitly ("the bound says nothing about *which* equilibrium is
        reached: the poor equilibrium (B,B) is also a soft solution for large beta"), so this
        takes a starting point rather than pretending the answer is unique.
        """
        q = (np.full((self.n_agents, self.n_own_plans), 1.0 / self.n_own_plans)
             if q0 is None else self._check_product(q0).copy())
        for _ in range(max_iter):
            new = np.empty_like(q)
            for i in range(self.n_agents):
                logits = beta * self.best_response_values(q, i)
                logits = logits - logits.max()
                e = np.exp(logits)
                new[i] = e / e.sum()
            mixed = (1.0 - damping) * q + damping * new
            if np.abs(mixed - q).max() < tol:
                return mixed
            q = mixed
        return q

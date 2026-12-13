"""Maze2D-N (item M2.4). appendix section Tasks.

Verbatim: "N point masses on an 8x8 walled grid with continuous planar dynamics [d4rl]. Actions
{N,S,E,W,no-op} per agent, impulse 0.2 cell widths, wall restitution 0.4, velocity noise
N(0,0.05 I) (prelim.). A collision between any two agents (||s^i-s^j||<0.08) gives reward -1 and
ends the episode. Goals are in a room different from all starts. N in {1,2,3,4,6,8}; horizon 50
(prelim.). Data: 5,000 training and 1,000 validation episodes per N."

Three things the sentence does not fix, and what this module does about them (D-24):

* **The maze.** "8x8 walled grid ... [d4rl]" is D4RL's `maze2d-medium` layout, which is 8 rows by
  8 columns counting the outer wall. `MEDIUM_MAZE` below is that layout, verified identical in
  D4RL (`d4rl/pointmaze/maze_model.py`, Apache-2.0) and in its maintained successor
  (`gymnasium_robotics/envs/maze/maps.py`), where `1`/`#` is wall and `0`/`O` is free. One grid
  cell is one unit, so "0.2 cell widths" is 0.2 units and the collision radius 0.08 is 8 % of a
  cell.
* **The integrator.** An action applies an impulse to the velocity and the position follows the
  velocity: `v <- damping * (v + 0.2 u + eps)`, `x <- x + v`. **D-40** (ESC-005 answered,
  instruction 011) fixes the two readings the appendix leaves open: `N(0, 0.05 I)` is a
  **standard deviation** of 0.05, and `damping = 0.8`, a fourth constant the appendix does not
  state. Measured, those two together bring the drift of 50 idle steps from 2.89 cell widths to
  1.07, just inside the one-cell success tolerance, which is what makes the end state carry any
  information about the plan at all (`scripts/diagnose_maze_noise.py --mode drift`, DEV-005).
  Restitution still supplies the rest of the dissipation: a wall hit flips the offending velocity
  component and scales it by 0.4. Both readings remain switches -- `noise_is_variance=True` and
  `damping=1.0` restore the literal text -- because ESC-005's alternative 1 (keep the stated
  constants and report what they give) has to stay reproducible.
* **"Rooms".** The medium maze has no labelled rooms, so a room here is a **quadrant** of the
  6x6 interior: the four 3x3 blocks, each intersected with the free cells. Every free cell then
  belongs to exactly one room, each of the four is internally connected (checked in the tests),
  and "a goal in a room different from all starts" means the goal is in a different quadrant,
  which is what makes the episode require crossing the maze. The alternative -- connected
  components after removing the maze's cut vertices -- was rejected after measuring it: it leaves
  10 of the 26 free cells in no room at all (see `junctions`, kept as a diagnostic), so "a
  different room" would be undefined for a start state in a corridor.

The walls are axis-aligned unit squares, so a step is resolved per axis: this is a grid of boxes,
not a mesh, and `_resolve` does the two one-dimensional tests rather than a general sweep.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

# D4RL maze2d-medium: 1 = wall, 0 = free. 8 x 8 including the outer wall.
MEDIUM_MAZE = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 1, 1, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 1, 0, 0, 0, 1, 1, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 1, 0, 0, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
], dtype=bool)

IMPULSE = 0.2                  # cell widths, per action
RESTITUTION = 0.4              # wall
VELOCITY_NOISE = 0.05          # N(0, 0.05 I) -- a variance of 0.05 (see `sigma` below)
COLLISION_RADIUS = 0.08        # ||s^i - s^j|| < 0.08 ends the episode with reward -1
HORIZON = 50
N_AGENTS = (1, 2, 3, 4, 6, 8)
GOAL_TOLERANCE = 1.0           # "within one cell width of its goal"
NOOP = 0
# action 0 = no-op, then N, S, E, W. Row 0 is the top of the array, so "north" is -y.
MOVES = np.array([[0.0, 0.0], [0.0, -1.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])
ACTION_NAMES = ("no-op", "N", "S", "E", "W")
N_ACTIONS = len(MOVES)


@dataclass
class Maze:
    """A wall layout, with the free cells and rooms it induces."""

    walls: np.ndarray = field(default_factory=lambda: MEDIUM_MAZE.copy())

    def __post_init__(self) -> None:
        self.walls = np.asarray(self.walls, dtype=bool)
        self._rooms = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.walls.shape

    def is_wall(self, row: int, col: int) -> bool:
        r, c = int(np.floor(row)), int(np.floor(col))
        if r < 0 or c < 0 or r >= self.walls.shape[0] or c >= self.walls.shape[1]:
            return True
        return bool(self.walls[r, c])

    def free_cells(self) -> np.ndarray:
        """(n, 2) array of (row, col) indices of the free cells."""
        return np.argwhere(~self.walls)

    def cell_centre(self, cell) -> np.ndarray:
        """The continuous position at the centre of a cell, in (x, y) = (col, row) units."""
        row, col = np.asarray(cell).T
        return np.stack([col + 0.5, row + 0.5], axis=-1).astype(float)

    def cell_of(self, pos) -> np.ndarray:
        """The (row, col) cell containing each (x, y) position."""
        pos = np.atleast_2d(np.asarray(pos, dtype=float))
        return np.stack([np.floor(pos[:, 1]), np.floor(pos[:, 0])], axis=-1).astype(int)

    # --------------------------------------------------------------------------- rooms
    def junctions(self) -> np.ndarray:
        """Free cells whose removal would disconnect the maze: the corridors between rooms.

        A cut vertex of the free-cell adjacency graph, found by removing one cell at a time and
        asking whether the rest is still connected. The maze has 36 free cells, so the direct
        test is cheaper than an articulation-point algorithm and much easier to read.
        """
        cells = [tuple(c) for c in self.free_cells()]
        out = []
        for cell in cells:
            rest = [c for c in cells if c != cell]
            if rest and not _connected(rest):
                out.append(cell)
        return np.array(out, dtype=int).reshape(-1, 2)

    def rooms(self) -> np.ndarray:
        """`(rows, cols)` int array: a room id per free cell, -1 for walls (D-24).

        The quadrants of the interior, in reading order: 0 is north-west, 1 north-east, 2
        south-west, 3 south-east.
        """
        if self._rooms is not None:
            return self._rooms
        rows, cols = self.walls.shape
        mid_r, mid_c = rows / 2.0, cols / 2.0
        labels = np.full(self.walls.shape, -1, dtype=int)
        for r, c in self.free_cells():
            labels[r, c] = 2 * int(r >= mid_r) + int(c >= mid_c)
        self._rooms = labels
        return labels

    def room_cells(self, room: int) -> np.ndarray:
        return np.argwhere(self.rooms() == int(room))

    def room_of(self, pos) -> np.ndarray:
        """Room id of each position; -1 in a junction or a wall."""
        cells = self.cell_of(pos)
        return self.rooms()[cells[:, 0], cells[:, 1]]

    @property
    def n_rooms(self) -> int:
        return int(self.rooms().max()) + 1


def _neighbours(cell) -> list:
    r, c = cell
    return [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]


def _connected(cells) -> bool:
    cells = set(map(tuple, cells))
    stack = [next(iter(cells))]
    seen = {stack[0]}
    while stack:
        for nb in _neighbours(stack.pop()):
            if nb in cells and nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == len(cells)


# ------------------------------------------------------------------------------- dynamics
@dataclass
class MazeConfig:
    """The stated constants, plus the two readings D-40 fixes (ESC-005, instruction 011).

    `damping=0.8` and `noise_is_variance=False` are the defaults Vincent accepted; both are
    deviations from the literal appendix text (DEV-005) and both stay switchable, so that the
    literal reading can still be measured.
    """

    n_agents: int = 2
    horizon: int = HORIZON
    impulse: float = IMPULSE
    restitution: float = RESTITUTION
    velocity_noise: float = VELOCITY_NOISE
    collision_radius: float = COLLISION_RADIUS
    goal_tolerance: float = GOAL_TOLERANCE
    damping: float = 0.8            # D-40; 1.0 = none, which is the literal reading
    noise_is_variance: bool = False  # D-40: "N(0, 0.05 I)" is read as a standard deviation of
                                     # 0.05. True reads 0.05 as the variance, i.e. sd 0.2236.
    noise_scale_fn: object = None   # E7: action noise that depends on where the agent is

    @property
    def sigma(self) -> float:
        return float(np.sqrt(self.velocity_noise) if self.noise_is_variance
                     else self.velocity_noise)


@dataclass
class MazeState:
    pos: np.ndarray                 # (n_agents, 2) continuous (x, y)
    vel: np.ndarray                 # (n_agents, 2)
    collided: bool = False
    steps: int = 0

    def copy(self) -> MazeState:
        return MazeState(self.pos.copy(), self.vel.copy(), self.collided, self.steps)

    def flat(self) -> np.ndarray:
        """The observation: positions and velocities of every agent, concatenated."""
        return np.concatenate([self.pos.reshape(-1), self.vel.reshape(-1)]).astype(np.float32)


def _resolve(maze: Maze, pos: np.ndarray, vel: np.ndarray, restitution: float
             ) -> tuple[np.ndarray, np.ndarray]:
    """Move one agent by `vel`, bouncing off walls with `restitution`, one axis at a time.

    Walls are unit squares on a grid, so a move that would end inside one is undone on the
    offending axis only and that velocity component is reflected and scaled. Resolving the axes
    separately is what lets an agent slide along a wall instead of sticking to it.
    """
    pos, vel = pos.astype(float).copy(), vel.astype(float).copy()
    for axis in (0, 1):             # 0 = x (column), 1 = y (row)
        trial = pos.copy()
        trial[axis] += vel[axis]
        row, col = (trial[1], trial[0])
        if maze.is_wall(row, col):
            vel[axis] = -restitution * vel[axis]
        else:
            pos = trial
    return pos, vel


def step(maze: Maze, state: MazeState, actions, rng: np.random.Generator,
         cfg: MazeConfig | None = None) -> MazeState:
    """One step for every agent: impulse, velocity noise, wall bounce, then the collision test.

    `actions` is one action index per agent (0 = no-op, then N, S, E, W). A collision between any
    two agents ends the episode, which is why `collided` is on the state and not only on the
    return value.
    """
    cfg = cfg or MazeConfig(n_agents=state.pos.shape[0])
    if state.collided:
        return state.copy()
    actions = np.asarray(actions).reshape(-1)
    if actions.size != state.pos.shape[0]:
        raise ValueError(f"{actions.size} actions for {state.pos.shape[0]} agents")
    nxt = state.copy()
    noise = rng.normal(scale=cfg.sigma, size=state.vel.shape)
    if cfg.noise_scale_fn is not None:                     # E7: plan-dependent noise
        noise = noise * np.asarray(cfg.noise_scale_fn(state.pos)).reshape(-1, 1)
    for i in range(state.pos.shape[0]):
        v = state.vel[i] + cfg.impulse * MOVES[int(actions[i])] + noise[i]
        v = cfg.damping * v
        nxt.pos[i], nxt.vel[i] = _resolve(maze, state.pos[i], v, cfg.restitution)
    nxt.steps = state.steps + 1
    nxt.collided = bool(_any_collision(nxt.pos, cfg.collision_radius))
    return nxt


def _any_collision(pos: np.ndarray, radius: float) -> bool:
    if pos.shape[0] < 2:
        return False
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    iu = np.triu_indices(pos.shape[0], k=1)
    return bool((d[iu] < radius).any())


def rollout(maze: Maze, state: MazeState, plan, rng: np.random.Generator,
            cfg: MazeConfig | None = None) -> tuple[MazeState, np.ndarray]:
    """Apply a `(T, n_agents)` plan. Returns the end state and the positions along the way.

    A collision freezes the episode: later actions change nothing, which is "ends the episode"
    expressed in a fixed-length open-loop plan (`lem:openloop`: there are no intermediate
    observations to react to anyway).
    """
    cfg = cfg or MazeConfig(n_agents=state.pos.shape[0])
    plan = np.asarray(plan).reshape(-1, state.pos.shape[0])
    trace = [state.pos.copy()]
    cur = state
    for t in range(plan.shape[0]):
        cur = step(maze, cur, plan[t], rng, cfg)
        trace.append(cur.pos.copy())
    return cur, np.stack(trace)


# ------------------------------------------------------------------------------- episodes
def sample_episode(maze: Maze, rng: np.random.Generator, cfg: MazeConfig | None = None,
                   max_tries: int = 1000) -> tuple[MazeState, np.ndarray]:
    """Start positions and goals, with "goals in a room different from all starts" (D-24).

    One goal per agent, all in the same room, and every start in a different room from it.
    Positions are uniform inside their cell, so start states are continuous and not a lattice.
    """
    cfg = cfg or MazeConfig()
    n = cfg.n_agents
    rooms = list(range(maze.n_rooms))
    for _ in range(max_tries):
        goal_room = int(rng.choice(rooms))
        start_rooms = [r for r in rooms if r != goal_room]
        goal_cells = maze.room_cells(goal_room)
        start_cells = np.concatenate([maze.room_cells(r) for r in start_rooms])
        if len(goal_cells) < 1 or len(start_cells) < n:
            continue
        goals = _uniform_in_cells(goal_cells, rng, n)
        starts = _uniform_in_cells(start_cells, rng, n, replace=False)
        if _any_collision(starts, cfg.collision_radius):
            continue
        if _any_collision(goals, cfg.collision_radius):
            continue
        state = MazeState(pos=starts, vel=np.zeros((n, 2)))
        return state, goals
    raise RuntimeError("could not place starts and goals; is the maze too small for n_agents?")


def _uniform_in_cells(cells: np.ndarray, rng: np.random.Generator, n: int,
                      replace: bool = True) -> np.ndarray:
    idx = rng.choice(len(cells), size=n, replace=replace or len(cells) < n)
    chosen = np.asarray(cells)[idx]
    offset = rng.uniform(0.15, 0.85, size=(n, 2))     # not on a cell boundary
    return np.stack([chosen[:, 1] + offset[:, 0], chosen[:, 0] + offset[:, 1]], axis=-1)


def sample_uniform_plan(rng: np.random.Generator, n_agents: int = 2,
                        horizon: int = HORIZON) -> np.ndarray:
    return rng.integers(0, N_ACTIONS, size=(horizon, n_agents))


def cell_path(maze: Maze, start_cell, goal_cell) -> list:
    """Shortest path of free cells from `start_cell` to `goal_cell`, inclusive, by breadth-first
    search over the 4-neighbourhood. `[]` if the goal is unreachable (it never is in this maze,
    whose free cells are one connected component, but a caller may pass a wall)."""
    start, goal = tuple(int(v) for v in start_cell), tuple(int(v) for v in goal_cell)
    if maze.is_wall(*start) or maze.is_wall(*goal):
        return []
    if start == goal:
        return [start]
    frontier, came = [start], {start: None}
    while frontier:
        nxt = []
        for cell in frontier:
            for nb in _neighbours(cell):
                if nb in came or maze.is_wall(*nb):
                    continue
                came[nb] = cell
                if nb == goal:
                    path = [nb]
                    while came[path[-1]] is not None:
                        path.append(came[path[-1]])
                    return path[::-1]
                nxt.append(nb)
        frontier = nxt
    return []


def _direction_index(step_rc) -> int:
    """The action index whose `MOVES` row points along a one-cell (row, col) step."""
    dr, dc = int(step_rc[0]), int(step_rc[1])
    if dr == -1:
        return 1        # N: row decreases, and MOVES[1] is (0, -1) in (x, y)
    if dr == 1:
        return 2        # S
    if dc == 1:
        return 3        # E
    if dc == -1:
        return 4        # W
    return NOOP


def impulse_schedule(cfg: MazeConfig, forward_max: int = 8) -> tuple[int, int]:
    """How many impulses to spend along a one-cell step, and how many braking it, under `cfg`.

    With no damping this is closed form: `k` impulses of size `a` followed by `k` braking ones
    move `a k^2` and leave the agent at rest, so `(2, 2)` moves 0.8 of a cell. D-40's damping of
    0.8 breaks that, because each braking impulse is itself damped: `(2, 2)` then advances only
    0.4147 cells and leaves the agent drifting **backwards** at -0.1037 cells per step, which is
    why `goal_directed_plan` closed the distance on 25 of 40 noiseless episodes under the
    answered constants instead of 40 of 40 (BUILD report 019 3.3).

    So the pair is derived from the dynamics rather than hard-coded: simulate every
    `(forward, brake)` with `forward <= forward_max`, keep those that land within a tenth of a
    cell, and among them take the smallest residual velocity (ties to the fewest actions), so
    that consecutive segments compose instead of inheriting a drift. If none lands that close --
    the undamped case, where the reachable net displacements are 0.2, 0.8, 1.8, ... -- fall back
    to the closest. Measured: `(2, 2)` at damping 1.0, the appendix's literal reading, and
    `(3, 2)` at damping 0.8, which advances 0.9526 cells in five actions and ends at -0.038.
    """
    scored = []
    for forward in range(1, forward_max + 1):
        for brake in range(forward + 1):
            vel = pos = 0.0
            for u in [1] * forward + [-1] * brake:
                vel = cfg.damping * (vel + cfg.impulse * u)
                pos += vel
            scored.append((abs(pos - 1.0), abs(vel), forward + brake, forward, brake))
    close = [s for s in scored if s[0] <= 0.1]
    best = min(close, key=lambda s: (s[1], s[2])) if close else min(scored)
    return best[3], best[4]


def goal_directed_plan(maze: Maze, state: MazeState, goals, rng: np.random.Generator,
                       epsilon: float = 0.1, horizon: int = HORIZON,
                       impulses_per_cell: int | None = None, max_stagger: int = 6,
                       cfg: MazeConfig | None = None) -> np.ndarray:
    """An open-loop plan per agent that aims at its goal, for data generation only (D-26).

    It is **not** an optimality oracle and no metric uses it: `R^star` on this task is the
    best-known reward of a 10x-budget search over methods (appendix, Optimality gap), not an
    expert. Its only job is to put goal-reaching end states in the training set, which uniform
    random plans almost never produce.

    It depends on `state` and `goals` alone -- never on anything observed after the start -- so
    `ass:unconf` holds for the data it generates, exactly as the appendix's GRN expert "depends
    only on o_0 and the fixed graph".

    Construction: breadth-first path over free cells from each agent's start cell to its goal
    cell, then a forward burst along each one-cell step followed by a braking burst against it.
    How long each burst is comes from `impulse_schedule(cfg)`, which derives it from the impulse
    and the damping rather than assuming the undamped arithmetic -- `(2, 2)` with no damping,
    `(3, 2)` at D-40's 0.8. Passing `impulses_per_cell` overrides both counts with one number,
    which is the pre-D-40 behaviour and is kept for the tests that pin it. The tail is no-ops;
    with `epsilon > 0` each action is replaced by a uniform one with that probability, which
    keeps the plan distribution supported everywhere.

    Each agent waits a uniform `0..max_stagger` no-ops before it sets off. Without that, agents
    whose shortest paths cross arrive at the crossing together and the collision freezes the
    episode (measured: it is what holds N >= 4 at a success rate of 0 even with no noise at all),
    so a staggered start is what makes multi-agent episodes reachable at all.
    """
    n = state.pos.shape[0]
    goals = np.asarray(goals, dtype=float).reshape(n, 2)
    plan = np.full((horizon, n), NOOP, dtype=int)
    if impulses_per_cell is None:
        forward, brake = impulse_schedule(cfg if cfg is not None else MazeConfig())
    else:
        forward = brake = int(impulses_per_cell)
    for i in range(n):
        start_cell = maze.cell_of(state.pos[i])[0]
        goal_cell = maze.cell_of(goals[i])[0]
        path = cell_path(maze, start_cell, goal_cell)
        wait = int(rng.integers(0, max_stagger + 1)) if (n > 1 and max_stagger > 0) else 0
        actions = [NOOP] * wait
        for a, b in pairwise(path):
            move = _direction_index((b[0] - a[0], b[1] - a[1]))
            back = {1: 2, 2: 1, 3: 4, 4: 3}.get(move, NOOP)
            actions += [move] * forward + [back] * brake
        actions = actions[:horizon]
        plan[:len(actions), i] = actions
    if epsilon > 0:
        noisy = rng.random(plan.shape) < epsilon
        plan[noisy] = rng.integers(0, N_ACTIONS, size=int(noisy.sum()))
    return plan


# -------------------------------------------------------------------------------- scoring
def success(state: MazeState, goals: np.ndarray, tolerance: float = GOAL_TOLERANCE) -> bool:
    """appendix: "every agent ends within one cell width of its goal with no collision"."""
    if state.collided:
        return False
    return bool((np.linalg.norm(state.pos - np.asarray(goals), axis=-1) <= tolerance).all())


def per_agent_success(state: MazeState, goals: np.ndarray,
                      tolerance: float = GOAL_TOLERANCE) -> np.ndarray:
    """One flag per agent: `1[||s^i_T - g^i|| <= tolerance]`, shape (n_agents,).

    ESC-007, answered by Vincent 2026-12-13 (ORCHESTRATOR instruction 012) and recorded as
    **D-41 / DEV-007**: the pre-registered SR is a **joint** event over agents, so it is about
    `p^N` and falls to 0.000 by N = 4 however the noise constant is read (measured: 0.225 at
    N = 1, 0.025 at N = 2, 0.000 at N = 4 and N = 8). The per-agent rate is reported **beside**
    the joint one, which is never dropped, so that E6's curve against N measures something other
    than the floor.

    Two things this does **not** do, both deliberate and both for the paper to state:

    * It carries **no collision term**, because instruction 012 defines it as the distance alone.
      A collision in this environment is an episode-level event (`MazeState.collided`), so in a
      collided episode an agent that is parked on its goal still scores 1 here while the joint SR
      scores 0. That gap is not small: at N = 8 the collision rate is 0.755 even with no noise at
      all, so the two rates answer different questions and the paper has to say which.
    * It uses `<=`, as `success` and `success_maze` do, not the strict `<` of instruction 012's
      formula. The appendix says "within one cell width"; having the joint and per-agent rates
      disagree on the boundary would be worse than either choice, so they share it.
    """
    dist = np.linalg.norm(state.pos - np.asarray(goals), axis=-1)
    return dist <= tolerance


def log_reward(state: MazeState, goals: np.ndarray) -> float:
    """`-||x_T - x*||^2` over the stacked agent positions, the task family's reward in logs."""
    return float(-np.sum((state.pos - np.asarray(goals)) ** 2))


def reward(state: MazeState, goals: np.ndarray) -> float:
    """appendix: a collision "gives reward -1"; otherwise `exp(-||x_T-x*||^2)` (D-25).

    The appendix states the collision's -1 and not the other branch, so the generic reward of the
    task family is used for it. The two are on one scale: `exp(-.) > 0 > -1`, so a collision is
    worse than any collision-free outcome, which is the ordering the sentence implies.
    """
    if state.collided:
        return -1.0
    return float(np.exp(log_reward(state, goals)))

"""PushT-2 and its mirror-symmetric variant (item M2.4). appendix section Tasks.

Verbatim: "The T-block task of [chi2023diffusionpolicy] with state observations: block pose and
velocities and pusher positions, plus noise N(0,0.01 I) (prelim.). Contact is simulated with
MuJoCo [todorov2012mujoco]. Two pushers, block mass 1.8 (one pusher cannot succeed in the step
budget), continuous actions in [-1,1]^2 per pusher, discretised to a 5x5 grid for the GFlowNet and
for the entropy bound of prop:softnash. Mirror-symmetric variant for E9: start states reflected so
that the two mirror-image pushing solutions have equal value." Success (app:metrics) is "block
position within 0.05 (normalised units) of the goal".

What that fixes, and what it does not (D-27):

* **Normalised units.** The arena is one unit across, centred on the origin, so the success
  tolerance 0.05 is 5% of the arena and the mirror axis is `x = 0`. The T keeps the proportions of
  the original task (a 4x1 bar over a 1x3 stem, in units of the stem's width).
* **The step budget** is not stated. `T = 16` sub-actions, each held for 50 MuJoCo steps of 2 ms
  (0.1 s), so a free pusher at full speed covers 2.36 arena widths in an episode (0.1475 a
  sub-action, measured by `PushT2.travel_per_step`). `T` is
  a config field. It is chosen for the size of the GFlowNet's prefix tree (`T * N` levels) and
  because the goal band has to sit inside what two pushers typically reach, not because the
  calibration forces it: with Coulomb friction one pusher cannot move the block at any budget.
  Under the viscous-only model it *was* forced, and impossible -- at `T = 16` and `T = 18` alike
  the admissible band came out empty (D-27).
* **The action** is a velocity command per pusher, `[-1,1]^2` in arena widths per second, which is
  what makes "continuous actions in [-1,1]^2 per pusher" dimensionally sensible and what the 5x5
  grid discretises ({-1,-0.5,0,0.5,1} per axis).
* **"One pusher cannot succeed."** That is a property of the contact constants, the budget and
  the goal distribution -- none of them stated -- not of the mass, so it is *calibrated*:
  `pusher_force`, `block_damping`, `horizon` and the goal band `[goal_min, goal_max]` are set
  together so that a search finds no single-pusher plan that succeeds while two pushers succeed on
  a healthy fraction. `scripts/diagnose_pusht.py` measures both sides and
  `tests/test_pusht.py::test_one_pusher_cannot_succeed_but_two_can` guards them. The stated mass
  1.8 is held fixed. The mechanism is **Coulomb** friction, not viscous damping: with viscous
  damping alone two pushers deliver twice the force into a linearly damped block, so their
  advantage in reach is a factor of about 1.95 whatever the constants (`--mode sweep`) -- and
  measured against the 0.05 success radius and the spread of reach across start poses, that
  leaves **no** goal band at which one pusher reliably fails and two reliably succeed: the
  furthest one pusher drives the block is 0.193 while two pushers' median is 0.224, and the band
  would have to start above 0.243 and end below 0.224 (`--mode window --frictionloss 0`). `block_frictionloss` fixes that: one pusher's force limit sits *below* the
  breakaway threshold and two pushers' sum sits above it, so one pusher cannot move the block at
  all (0.009 arena widths, against 0.269 for two) and the separation is a step rather than a
  factor.
* **The noise** `N(0,0.01 I)` is on the *observation* (the sentence lists what is observed, then
  the noise), not on the dynamics, so unlike Maze2D (ESC-005) it makes the task partially
  observed rather than uncontrollable. **D-40** (ESC-005 answered, instruction 011) settles the
  **notation**, not one task: `N(0, sigma I)` is read as a standard deviation everywhere it
  appears in `app:tasks`, so `noise_is_variance=False` here and the observation noise is an sd of
  **0.01**, not 0.1. That is a tenth of what the literal reading gives and a tenth of the 0.05
  success radius, so PushT-2's calibration (D-27: 0.000 for one pusher, 0.700 for two) is not
  disturbed -- it was measured on the dynamics, which this does not touch -- but every stored
  PushT-2 `o_T` does change, which is why no PushT-2 data existed before the answer. The literal
  reading stays available as `noise_is_variance=True`.
* **The pose in the observation** is `(x, y, cos theta, sin theta)`, so that no observation jumps
  by 2 pi and so that a mirror reflection is a linear map on observations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ARENA = 1.0                      # one normalised unit across, x and y in [-0.5, 0.5]
SUCCESS_RADIUS = 0.05            # app:metrics: "block position within 0.05 ... of the goal"
BLOCK_MASS = 1.8                 # stated
STEM_WIDTH = 0.06                # the T's unit; bar 4w x 1w, stem 1w x 3w, so the T is 0.24 wide
PUSHER_RADIUS = 0.03
N_PUSHERS = 2
HORIZON = 16                     # sub-actions per episode (D-27)
FRAME_SKIP = 50                  # MuJoCo steps per sub-action
TIMESTEP = 0.002
OBS_NOISE = 0.01                 # "noise N(0,0.01 I)"
GRID = (-1.0, -0.5, 0.0, 0.5, 1.0)       # the 5x5 discretisation, per axis
N_ACTIONS = len(GRID) ** 2               # 25 discrete actions per pusher


def grid_action(index: int) -> np.ndarray:
    """The `index`-th cell of the 5x5 grid over `[-1,1]^2`, row-major in (x, y)."""
    if not 0 <= int(index) < N_ACTIONS:
        raise ValueError(f"action index {index} outside 0..{N_ACTIONS - 1}")
    i = int(index)
    return np.array([GRID[i // len(GRID)], GRID[i % len(GRID)]], dtype=float)


def grid_index(action) -> int:
    """The grid cell nearest a continuous action, so a continuous plan can be scored discretely."""
    a = np.asarray(action, dtype=float).reshape(2)
    i = int(np.argmin([abs(a[0] - g) for g in GRID]))
    j = int(np.argmin([abs(a[1] - g) for g in GRID]))
    return i * len(GRID) + j


@dataclass
class PushTConfig:
    n_pushers: int = N_PUSHERS
    horizon: int = HORIZON
    frame_skip: int = FRAME_SKIP
    timestep: float = TIMESTEP
    block_mass: float = BLOCK_MASS
    # Calibrated, not stated: together these two make "one pusher cannot succeed in the step
    # budget" true while two pushers can. See `tests/test_pusht.py`.
    pusher_force: float = 4.0        # force limit on a pusher's velocity actuator
    block_damping: float = 20.0      # viscous part of the table friction (gravity is off)
    # The Coulomb part, and the reason "one pusher cannot succeed" is structural rather than
    # marginal: a joint force below `block_frictionloss` moves the block not at all. One pusher
    # can deliver at most `pusher_force`, two at most `2 * pusher_force`, so a threshold between
    # them separates them by a step instead of by the factor ~1.95 that viscous damping alone
    # gives. See D-27.
    block_frictionloss: float = 4.3
    block_angular_frictionloss: float = 0.20
    block_angular_damping: float = 2.0
    pusher_damping: float = 0.5
    pusher_kv: float = 30.0
    obs_noise: float = OBS_NOISE
    noise_is_variance: bool = False  # D-40: "N(0,0.01 I)" is read as a standard deviation of
                                     # 0.01. True reads it as the variance, i.e. sd 0.1.
    success_radius: float = SUCCESS_RADIUS
    max_speed: float = 1.5           # arena widths per second at |action| = 1
    # The goal band, also calibrated: a goal nearer than `goal_min` could be reached by one
    # pusher inside the budget, which the stated task says must not happen, and one past
    # `goal_max` is out of two pushers' typical reach, which would make the task hopeless for
    # every method. Both edges are measured, not guessed: see D-27 and scripts/diagnose_pusht.py.
    goal_min: float = 0.13
    goal_max: float = 0.17

    @property
    def sigma(self) -> float:
        return float(np.sqrt(self.obs_noise) if self.noise_is_variance else self.obs_noise)


@dataclass
class PushTState:
    """The simulator state: the block's pose and velocity and each pusher's position."""

    block_pose: np.ndarray           # (3,) x, y, theta
    block_vel: np.ndarray            # (3,) vx, vy, omega
    pusher_pos: np.ndarray           # (n_pushers, 2)
    pusher_vel: np.ndarray           # (n_pushers, 2)
    steps: int = 0

    def copy(self) -> PushTState:
        return PushTState(self.block_pose.copy(), self.block_vel.copy(),
                          self.pusher_pos.copy(), self.pusher_vel.copy(), self.steps)

    def observe(self, rng: np.random.Generator | None = None,
                sigma: float = 0.0) -> np.ndarray:
        """`(7 + 2N,)`: block x, y, cos t, sin t, vx, vy, omega, then pusher positions."""
        x, y, theta = self.block_pose
        obs = np.concatenate([[x, y, np.cos(theta), np.sin(theta)], self.block_vel,
                              self.pusher_pos.reshape(-1)]).astype(np.float64)
        if rng is not None and sigma > 0:
            obs = obs + rng.normal(scale=sigma, size=obs.shape)
        return obs.astype(np.float32)


def model_xml(cfg: PushTConfig) -> str:
    """The MJCF for a top-down planar scene: gravity off, in-plane joints, damped like a table.

    The T is two boxes in one body, with the stated total mass split by area. The block's three
    joints carry the friction a table would supply -- `damping` for the viscous part and
    `frictionloss` for the Coulomb part -- which is why `gravity` is zero: a frictional floor
    contact would need a normal load and a third dimension of dynamics that the task does not
    have. The Coulomb part is what makes one pusher unable to move the block at all, rather than
    merely slower than two (D-27).
    """
    w = STEM_WIDTH
    bar_area, stem_area = (4 * w) * w, w * (3 * w)
    total = bar_area + stem_area
    bar_mass = cfg.block_mass * bar_area / total
    stem_mass = cfg.block_mass * stem_area / total
    half = ARENA / 2
    # The pusher bodies sit at the origin so that their slide joints *are* their coordinates:
    # a body `pos` would offset every qpos and silently move the pushers out of the arena.
    pushers = "\n".join(f"""
    <body name="pusher{i}" pos="0 0 0">
      <joint name="p{i}x" type="slide" axis="1 0 0" damping="{cfg.pusher_damping}"/>
      <joint name="p{i}y" type="slide" axis="0 1 0" damping="{cfg.pusher_damping}"/>
      <geom name="pusher{i}_geom" type="cylinder" fromto="0 0 -0.02 0 0 0.02"
            size="{PUSHER_RADIUS}" mass="0.1" rgba="0.2 0.4 0.9 1"/>
    </body>""" for i in range(cfg.n_pushers))
    # ctrlrange is +-max_speed, not +-1: `step` writes `action * max_speed` into `ctrl`, and a
    # range of +-1 would silently clip every commanded speed above one arena width per second.
    actuators = "\n".join(f"""
    <velocity joint="p{i}x" kv="{cfg.pusher_kv}"
              ctrlrange="-{cfg.max_speed} {cfg.max_speed}"
              forcerange="-{cfg.pusher_force} {cfg.pusher_force}"/>
    <velocity joint="p{i}y" kv="{cfg.pusher_kv}"
              ctrlrange="-{cfg.max_speed} {cfg.max_speed}"
              forcerange="-{cfg.pusher_force} {cfg.pusher_force}"/>"""
                          for i in range(cfg.n_pushers))
    return f"""<mujoco model="pusht2">
  <option gravity="0 0 0" timestep="{cfg.timestep}" integrator="implicitfast"/>
  <default>
    <geom condim="3" friction="0.6 0.005 0.0001" solref="0.01 1"/>
  </default>
  <worldbody>
    <geom name="wall_n" type="box" pos="0 {half} 0" size="{half} 0.01 0.03" rgba=".5 .5 .5 1"/>
    <geom name="wall_s" type="box" pos="0 {-half} 0" size="{half} 0.01 0.03" rgba=".5 .5 .5 1"/>
    <geom name="wall_e" type="box" pos="{half} 0 0" size="0.01 {half} 0.03" rgba=".5 .5 .5 1"/>
    <geom name="wall_w" type="box" pos="{-half} 0 0" size="0.01 {half} 0.03" rgba=".5 .5 .5 1"/>
    <body name="block" pos="0 0 0">
      <joint name="bx" type="slide" axis="1 0 0" damping="{cfg.block_damping}"
             frictionloss="{cfg.block_frictionloss}"/>
      <joint name="by" type="slide" axis="0 1 0" damping="{cfg.block_damping}"
             frictionloss="{cfg.block_frictionloss}"/>
      <joint name="bt" type="hinge" axis="0 0 1" damping="{cfg.block_angular_damping}"
             frictionloss="{cfg.block_angular_frictionloss}"/>
      <geom name="bar" type="box" pos="0 {1.5 * w} 0" size="{2 * w} {0.5 * w} 0.02"
            mass="{bar_mass}" rgba="0.9 0.5 0.2 1"/>
      <geom name="stem" type="box" pos="0 {-0.5 * w} 0" size="{0.5 * w} {1.5 * w} 0.02"
            mass="{stem_mass}" rgba="0.9 0.5 0.2 1"/>
    </body>{pushers}
  </worldbody>
  <actuator>{actuators}
  </actuator>
</mujoco>
"""


class PushT2:
    """The environment. One instance owns one MuJoCo model; states are plain dataclasses, so a
    planner may branch, replay and compare rollouts without cloning the simulator."""

    def __init__(self, cfg: PushTConfig | None = None):
        import mujoco  # imported here: the GRN tasks must not need MuJoCo

        self.cfg = cfg or PushTConfig()
        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_string(model_xml(self.cfg))
        self.data = mujoco.MjData(self.model)
        self.n_pushers = self.cfg.n_pushers
        self._travel: tuple[float, float] | None = None

    # ------------------------------------------------------------------ state <-> simulator
    def _load(self, state: PushTState) -> None:
        self.data.qpos[:3] = state.block_pose
        self.data.qvel[:3] = state.block_vel
        self.data.qpos[3:3 + 2 * self.n_pushers] = state.pusher_pos.reshape(-1)
        self.data.qvel[3:3 + 2 * self.n_pushers] = state.pusher_vel.reshape(-1)
        self._mujoco.mj_forward(self.model, self.data)

    def _read(self, steps: int) -> PushTState:
        n = self.n_pushers
        return PushTState(block_pose=self.data.qpos[:3].copy(),
                          block_vel=self.data.qvel[:3].copy(),
                          pusher_pos=self.data.qpos[3:3 + 2 * n].copy().reshape(n, 2),
                          pusher_vel=self.data.qvel[3:3 + 2 * n].copy().reshape(n, 2),
                          steps=steps)

    # ---------------------------------------------------------------------------- calibration
    def travel_per_step(self) -> tuple[float, float]:
        """`(at_speed, from_rest)`: how far a free pusher moves in one sub-action at `|a| = 1`.

        Measured from the model, not assumed: `pusher_force` caps the acceleration, so a pusher
        out of rest covers less than `max_speed * frame_skip * timestep` and only reaches that
        once it is up to speed. `reference_plan` needs both numbers to know how many sub-actions
        an approach takes; getting them wrong is why an open-loop push can start before the pusher
        is behind the block. Cached: it costs two rollouts of one pusher in free space.
        """
        if getattr(self, "_travel", None) is None:
            state = PushTState(block_pose=np.array([0.0, 0.45, 0.0]), block_vel=np.zeros(3),
                               pusher_pos=np.tile([-0.45, -0.3], (self.n_pushers, 1)),
                               pusher_vel=np.zeros((self.n_pushers, 2)))
            a = np.tile([1.0, 0.0], (self.n_pushers, 1))
            first = self.step(state, a)
            second = self.step(first, a)
            self._travel = (float(second.pusher_pos[0, 0] - first.pusher_pos[0, 0]),
                            float(first.pusher_pos[0, 0] - state.pusher_pos[0, 0]))
        return self._travel

    # ------------------------------------------------------------------------------ dynamics
    def step(self, state: PushTState, actions) -> PushTState:
        """One sub-action: hold the velocity command for `frame_skip` MuJoCo steps."""
        actions = np.asarray(actions, dtype=float).reshape(self.n_pushers, 2)
        if np.abs(actions).max() > 1.0 + 1e-9:
            raise ValueError("actions live in [-1,1]^2 per pusher")
        self._load(state)
        self.data.ctrl[:] = (actions * self.cfg.max_speed).reshape(-1)
        for _ in range(self.cfg.frame_skip):
            self._mujoco.mj_step(self.model, self.data)
        return self._read(state.steps + 1)

    def rollout(self, state: PushTState, plan) -> tuple[PushTState, list]:
        """Apply a `(T, n_pushers, 2)` continuous plan. Returns the end state and the trace."""
        plan = np.asarray(plan, dtype=float).reshape(-1, self.n_pushers, 2)
        cur, trace = state, [state.block_pose.copy()]
        for t in range(plan.shape[0]):
            cur = self.step(cur, plan[t])
            trace.append(cur.block_pose.copy())
        return cur, trace

    def rollout_discrete(self, state: PushTState, plan) -> tuple[PushTState, list]:
        """As `rollout`, for a `(T, n_pushers)` plan of 5x5 grid indices."""
        plan = np.asarray(plan).reshape(-1, self.n_pushers)
        cont = np.stack([[grid_action(a) for a in row] for row in plan])
        return self.rollout(state, cont)

    def rollout_states(self, state: PushTState, plan) -> tuple[PushTState, list[PushTState]]:
        """Apply a continuous plan and return the end state and **every state it passed through**.

        `rollout`'s own trace holds `block_pose` alone -- three numbers -- while an observation is
        `state.observe(rng, sigma)`: block pose, pusher poses and noise. So that trace is not
        `o_t`, and DEV-028's `o_steps` cannot be built from it. This returns the states themselves,
        which is the smallest thing that can be observed later.

        The returned list is `[s_1, ..., s_T]` and **excludes the start state**, matching
        `rollout_states` on `WorldModel`: `o_0` is already stored and t = 0 is not a prediction.

        **This is a second loop over `step` and that is deliberate -- do NOT fold it into
        `rollout`.** The shape looks like #107's two copies of `encoder_is_frozen`, which were one
        predicate written twice and were collapsed for exactly that reason, but here **the
        contracts differ**: `rollout` returns **T+1 block poses including the start**, this returns
        **T states excluding it**. A reader who unifies them has to change one caller's contract to
        do it, and the quiet way to "fix" the mismatch is to drop or add a step at one end. What
        makes that safe is the test rather than this comment -- `tests/test_o_steps_plumbing.py`
        reds at 3 when a step is dropped -- but the comment is here so the refactor is not started.
        """
        plan = np.asarray(plan, dtype=float).reshape(-1, self.n_pushers, 2)
        cur = state
        states: list[PushTState] = []
        for t in range(plan.shape[0]):
            cur = self.step(cur, plan[t])
            states.append(cur)
        return cur, states

    def rollout_discrete_states(self, state: PushTState,
                                plan) -> tuple[PushTState, list[PushTState]]:
        """As `rollout_states`, for a `(T, n_pushers)` plan of 5x5 grid indices."""
        plan = np.asarray(plan).reshape(-1, self.n_pushers)
        cont = np.stack([[grid_action(a) for a in row] for row in plan])
        return self.rollout_states(state, cont)

    # ------------------------------------------------------------------------------ episodes
    def sample_episode(self, rng: np.random.Generator) -> tuple[PushTState, np.ndarray]:
        """A start state and a goal position for the block, both inside the arena."""
        cfg = self.cfg
        pose = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2),
                         rng.uniform(-np.pi, np.pi)])
        # The goal is a point in the calibrated band around the block, inside the arena: too
        # near and one pusher could reach it, too far and two cannot.
        while True:
            angle = rng.uniform(-np.pi, np.pi)
            radius = rng.uniform(cfg.goal_min, cfg.goal_max)
            goal = pose[:2] + radius * np.array([np.cos(angle), np.sin(angle)])
            if np.abs(goal).max() < 0.42:
                break
        pushers = self._free_pusher_positions(pose, rng)
        state = PushTState(block_pose=pose, block_vel=np.zeros(3), pusher_pos=pushers,
                           pusher_vel=np.zeros((cfg.n_pushers, 2)))
        return state, goal

    def sample_symmetric_episode(self, rng: np.random.Generator
                                 ) -> tuple[PushTState, np.ndarray]:
        """E9's mirror-symmetric variant: the configuration is its own mirror image in `x = 0`.

        The block sits on the axis with `theta = 0` (the T is symmetric in `x` there), the goal is
        on the axis, and the two pushers are placed symmetrically. Reflecting the whole state in
        `x = 0` therefore gives the same episode back, so the two mirror-image solutions -- push
        the T from the left, or from the right -- have *equal* value, which is the pathology E9
        studies in LF-CEM's mean execution.
        """
        y0 = rng.uniform(-0.15, 0.15)
        pose = np.array([0.0, y0, 0.0])
        goal = np.array([0.0, y0 + rng.choice([-1.0, 1.0])
                         * rng.uniform(self.cfg.goal_min, self.cfg.goal_max)])
        dx, dy = rng.uniform(0.12, 0.2), rng.uniform(-0.1, 0.1)
        pushers = np.array([[-dx, y0 + dy], [dx, y0 + dy]])[:self.cfg.n_pushers]
        state = PushTState(block_pose=pose, block_vel=np.zeros(3), pusher_pos=pushers,
                           pusher_vel=np.zeros((self.cfg.n_pushers, 2)))
        return state, goal

    def _free_pusher_positions(self, pose: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Pusher starts that are inside the arena and not already inside the T."""
        out = []
        while len(out) < self.cfg.n_pushers:
            p = rng.uniform(-0.4, 0.4, size=2)
            if np.linalg.norm(p - pose[:2]) < 0.25:          # clear of the T's bounding disc
                continue
            if any(np.linalg.norm(p - q) < 3 * PUSHER_RADIUS for q in out):
                continue
            out.append(p)
        return np.stack(out)

    # ------------------------------------------------------------------------------- scoring
    def success(self, state: PushTState, goal) -> bool:
        """app:metrics: "block position within 0.05 (normalised units) of the goal"."""
        return bool(np.linalg.norm(state.block_pose[:2] - np.asarray(goal)) <
                    self.cfg.success_radius)

    def log_reward(self, state: PushTState, goal) -> float:
        """`-||x_T - x*||^2` over the block's position, the task family's reward in logs."""
        return float(-np.sum((state.block_pose[:2] - np.asarray(goal)) ** 2))

    def reward(self, state: PushTState, goal) -> float:
        return float(np.exp(self.log_reward(state, goal)))


# ----------------------------------------------------------------------------- mirror symmetry
def mirror_state(state: PushTState) -> PushTState:
    """Reflect a state in `x = 0`: x and theta flip sign, and the pushers swap sides."""
    pose = state.block_pose.copy()
    pose[0] = -pose[0]
    pose[2] = -pose[2]
    vel = state.block_vel.copy()
    vel[0] = -vel[0]
    vel[2] = -vel[2]
    pos, pvel = state.pusher_pos.copy(), state.pusher_vel.copy()
    pos[:, 0] *= -1
    pvel[:, 0] *= -1
    order = np.argsort(pos[:, 0], kind="stable")             # keep the left-to-right labelling
    return PushTState(pose, vel, pos[order], pvel[order], state.steps)


def mirror_plan(plan) -> np.ndarray:
    """The mirror image of a continuous plan: flip the x component and swap the two pushers."""
    plan = np.asarray(plan, dtype=float).copy()
    plan[..., 0] *= -1
    if plan.shape[-2] == 2:
        plan = plan[..., ::-1, :]
    return plan


def mirror_goal(goal) -> np.ndarray:
    g = np.asarray(goal, dtype=float).copy()
    g[0] = -g[0]
    return g


# ------------------------------------------------------------------- a reference push, open-loop
def _route(start: np.ndarray, target: np.ndarray, block: np.ndarray,
           clearance: float) -> list[np.ndarray]:
    """Waypoints from `start` to `target` that keep clear of the block's bounding disc.

    If the straight segment passes within `clearance` of `block`, go via one point on the far
    side of the block from the segment -- a single detour, so the approach stays short enough to
    leave sub-actions for the push itself.
    """
    seg = target - start
    length = float(np.linalg.norm(seg))
    if length < 1e-9:
        return [target]
    t = float(np.clip(np.dot(block - start, seg) / (length ** 2), 0.0, 1.0))
    nearest = start + t * seg
    offset = nearest - block
    gap = float(np.linalg.norm(offset))
    if gap >= clearance:
        return [target]
    # push the midpoint out to the clearance radius, away from the block
    away = offset / gap if gap > 1e-9 else np.array([-seg[1], seg[0]]) / length
    return [block + 1.25 * clearance * away, target]


def reference_plan(env: PushT2, state: PushTState, goal, rng: np.random.Generator | None = None,
                   epsilon: float = 0.0, lateral: float = 0.05,
                   detour: bool = True) -> np.ndarray:
    """An open-loop plan that approaches the block and pushes it at the goal (D-27).

    Three phases, all computed from the start state and the goal alone, so `ass:unconf` holds for
    the data this generates and for the mirror-symmetry test: swing wide of the block if the
    straight line to the staging point would cross it, get behind the block along the line from
    the block to the goal (offset sideways by `lateral`, so two pushers straddle the centre and
    the push does not spin the T), then drive straight at the goal for the rest of the budget.

    The detour is what makes two pushers worth more than one. Without it a pusher that starts on
    the far side of the T drives *through* the T on its way to the staging point, shoving the
    block away from the goal, and a second pusher placed at a random angle does that about half
    the time. Measured with `--mode window --frictionloss 0`, turning the detour off drops two
    pushers' median displacement from 0.224 to 0.178 -- against 0.130 for one pusher, so barely an
    advantage -- and their worst episode from 0.119 to 0.014, i.e. nothing at all. `detour=False`
    restores that behaviour, which is what the diagnostic compares against.

    It is a data-coverage device and a calibration probe, not an oracle: `R*` on this task is
    "the best-known reward: the maximum over all methods of a 10x-budget search" (app:metrics).
    """
    cfg = env.cfg
    block = np.asarray(state.block_pose[:2], dtype=float)
    goal = np.asarray(goal, dtype=float)
    direction = goal - block
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return np.zeros((cfg.horizon, cfg.n_pushers, 2))
    u = direction / norm
    perp = np.array([-u[1], u[0]])
    stand_off = 2.2 * STEM_WIDTH + PUSHER_RADIUS          # clear of the T's bounding box
    plan = np.zeros((cfg.horizon, cfg.n_pushers, 2))
    # measured, not `max_speed * frame_skip * timestep`: the first sub-action out of rest is
    # shorter because `pusher_force` caps the acceleration, and an approach budgeted from the
    # kinematic figure ends with the pusher still short of the block, pushing at thin air.
    reach, first = env.travel_per_step()
    clearance = 2.6 * STEM_WIDTH + PUSHER_RADIUS          # radius of the T's bounding disc
    for i in range(cfg.n_pushers):
        offset = (i - (cfg.n_pushers - 1) / 2) * 2 * lateral
        target = block - stand_off * u + offset * perp
        start = np.asarray(state.pusher_pos[i], dtype=float)
        waypoints = (_route(start, target, block, clearance) if detour else [target])
        legs, budget = [], cfg.horizon - 1                 # always leave a step to push with
        at = start
        for way in waypoints:
            delta = way - at
            distance = float(np.linalg.norm(delta))
            if distance < 1e-9:
                continue
            # one sub-action of run-up, then `reach` each: n solves first + (n-1) reach >= distance
            n_leg = 1 + int(np.ceil(max(distance - first, 0.0) / reach))
            legs.append((min(n_leg, budget), delta, first + (n_leg - 1) * reach))
            budget -= legs[-1][0]
            at = way
            if budget <= 0:
                break
        t = 0
        for n_leg, delta, covered in legs:
            if n_leg <= 0:
                continue
            plan[t:t + n_leg, i] = np.clip(delta / max(covered, 1e-9), -1.0, 1.0)
            t += n_leg
        plan[t:, i] = u
    if epsilon > 0 and rng is not None:
        noisy = rng.random(plan.shape[:2]) < epsilon
        plan[noisy] = rng.uniform(-1.0, 1.0, size=(int(noisy.sum()), 2))
    return plan

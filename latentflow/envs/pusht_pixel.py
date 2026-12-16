"""Pixel Push-T (item M3.5). appendix `app:tasks`, verbatim:

    "As PushT-2 with a single pusher and 64x64 RGB observations. Action noise sigma in
     {0, 0.1, 0.2, 0.3, 0.5}. End-point-only training sets of {1,5,10,20,50,100,500}
     demonstrations."

D-4 confirmed the resolution as **64x64 RGB**, so the paper's `\\TODO{confirm resolution}` is
settled and 64 is not a placeholder here.

Three things this module is, and one it is not.

* **The dynamics are PushT-2's with exactly one number changed**: `block_frictionloss`, 4.3 -> 2.0,
  recalibrated so that one pusher can succeed (D-52, DEV-013, ESC-015). Everything else -- mass 1.8,
  `pusher_force` 4.0, horizon 16, both damping terms, the goal annulus and the success radius -- is
  PushT-2's value, so `tab:robust` is still a statement about observations and noise rather than
  about a second, differently calibrated environment, and the one departure is nameable in a
  sentence. The reason it is not zero departures: PushT-2's calibration makes "one pusher cannot
  succeed in the step budget" true *by construction* (D-27, `block_frictionloss = 4.3` against a
  single pusher's `pusher_force = 4.0`), and this task has exactly one pusher -- so inherited
  unchanged, the appendix's two sentences make every cell of `tab:robust` 0.00 for every method.
  That is ESC-015; Vincent ruled on 2026-12-16 to keep one pusher and recalibrate. The grid, the
  measurements and the chosen value are in
  `results/_smoke/pusht-calibration/PixelPushT/`. See `single_pusher_can_move_block()` and the note
  on `PixelPushTConfig`.

* **The observation is rendered here, not by MuJoCo.** `render` rasterises the scene with numpy:
  the T as two rotated rectangles, the pusher as a disc, the walls as a border. MuJoCo's offscreen
  renderer would also produce a 64x64 RGB array and does work on a Mac, but it needs a GL context
  (EGL or OSMesa) that a headless LUMI compute node does not reliably provide, and its output
  depends on the GL driver -- so the same seed would give different pixels on Fir and on LUMI. The
  protocol pairs seeds *across* runs and the SERGIO parity work (D-51) is what two clusters
  disagreeing to 1e-14 already cost; disagreeing in the observations themselves is not a risk worth
  taking for lighting that carries no task information in a flat top-down scene. The rasteriser is
  pure integer-indexed numpy: identical bytes on every machine, no driver, no display.
  `tests/test_pusht_pixel.py` checks it against the MJCF's own geometry -- the T's area, extents
  and centroid, computed from `STEM_WIDTH` -- rather than against a MuJoCo render: the model
  declares no camera, so a comparison would be against a default free camera's framing and
  lighting, which is a weaker check than the geometry the rasteriser is supposed to reproduce.

* **Action noise is on the action**, not the observation. PushT-2 carries `obs_noise`
  ("noise N(0,0.01 I)", D-40/DEV-005); `app:tasks` gives pixel Push-T a separate `sigma` over
  actions. Both exist and they are different knobs: `PixelPushTConfig.action_sigma` is the one
  `tab:robust`'s left half sweeps.

What it is **not**: a source of target images. `goal` stays a position, exactly as in PushT-2, and
`success`/`log_reward` read the true simulator state. Rendering a "goal image" would mean choosing a
block orientation at the goal, and `app:metrics` scores position only ("block position within 0.05")
-- so an invented target image would make every method pay for an orientation the metric does not
measure. How a method encodes the goal is a method's business, in `configs/methods/`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..utils.seed import make_rng
from .pusht import (
    ARENA,
    PUSHER_RADIUS,
    STEM_WIDTH,
    PushT2,
    PushTConfig,
    PushTState,
    reference_plan,
)

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Sequence

__all__ = [
    "ACTION_NOISE_LEVELS",
    "BACKGROUND_RGB",
    "BLOCK_RGB",
    "DEMO_COUNTS",
    "PIXEL_BLOCK_FRICTIONLOSS",
    "PIXEL_CHANNELS",
    "PIXEL_RESOLUTION",
    "PUSHER_RGB",
    "WALL_RGB",
    "Demonstration",
    "PixelPushT",
    "PixelPushTConfig",
    "demonstration_images",
    "make_demonstrations",
    "single_pusher_can_move_block",
]

PIXEL_RESOLUTION = 64            # D-4: "64x64 RGB"
PIXEL_CHANNELS = 3
# `app:tasks`, verbatim. Kept as tuples so a config cannot quietly append a sixth noise level or an
# eighth demo count: `tab:robust` has a column per entry and the table is pre-registered.
ACTION_NOISE_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.5)
DEMO_COUNTS = (1, 5, 10, 20, 50, 100, 500)

# The MJCF's own `rgba`, quantised to bytes, so the rasterised scene and a MuJoCo render of it are
# the same scene in the same colours rather than two conventions that happen to look alike.
BLOCK_RGB = (230, 128, 51)       # 0.9 0.5 0.2
PUSHER_RGB = (51, 102, 230)      # 0.2 0.4 0.9
WALL_RGB = (128, 128, 128)       # .5 .5 .5
BACKGROUND_RGB = (0, 0, 0)

WALL_THICKNESS = 0.01            # the MJCF's wall half-size


# D-52 / DEV-013, ESC-015's answer. PushT-2 uses 4.3, chosen so that one pusher cannot move the
# block at all; this task has one pusher, so it needs a value one pusher CAN move the block with.
# Measured by `scripts/calibrate_pusht_pixel.py` over {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5}, 60
# episodes of best-of-96 each: 2.0 is the LARGEST value whose one-pusher success rate reaches 0.5
# (it reaches 0.567, against 0.200 at 2.5 and 0.000 at 3.0), so it is the closest to PushT-2's
# physics that is solvable at all. It is also where the scripted demonstrator peaks (SR 0.500),
# which matters because `tab:robust`'s right half trains on demonstrations from that plan.
#
# **Not tunable per run and not a hyper-parameter.** A table about observation noise cannot have its
# physics vary with a config override, so this is a module constant and `tests/test_pusht_pixel.py`
# pins it. PushT-2's own 4.3 is untouched.
PIXEL_BLOCK_FRICTIONLOSS = 2.0


def _pusht_config() -> PushTConfig:
    """PushT-2's configuration with one pusher and the recalibrated block friction (D-52)."""
    return PushTConfig(n_pushers=1, block_frictionloss=PIXEL_BLOCK_FRICTIONLOSS)


@dataclass
class PixelPushTConfig:
    """Pixel Push-T's own knobs. The dynamics live in `base`, which is PushT-2's config.

    `action_sigma` is the appendix's noise sweep. It is applied to the commanded action, which is
    then clipped back into `[-1,1]^2`: `PushT2.step` refuses an action outside that box, and the
    alternative -- letting noise push a command to 1.3 and be silently scaled by `max_speed` -- would
    make the effective action range depend on sigma, so the noise level and the action limit would
    be confounded. Clipping is recorded rather than assumed: `clipped_fraction` on a rollout says
    how often it bound.
    """

    base: PushTConfig = field(default_factory=_pusht_config)
    resolution: int = PIXEL_RESOLUTION
    action_sigma: float = 0.0

    def __post_init__(self) -> None:
        if self.base.n_pushers != 1:
            raise ValueError(
                f"pixel Push-T has a single pusher ({self.base.n_pushers} given). `app:tasks`: "
                f"'As PushT-2 with a single pusher'. For two pushers use PushT2 directly.")
        if self.resolution < 8:
            raise ValueError(f"resolution {self.resolution} is too small to show the block")
        if self.action_sigma < 0:
            raise ValueError(f"action_sigma must be >= 0, got {self.action_sigma}")


@dataclass(frozen=True)
class Demonstration:
    """One end-point-only demonstration: what was seen at the start, the plan, what it ended as.

    **No intermediate frames, by construction.** This is the whole premise of the paper, so the
    dataclass has no field they could be put in: a demonstration is a start observation, a plan, and
    an end observation. `success` and `goal` come along because `tab:robust`'s right half counts
    demonstrations and a reader needs to know whether they were successful ones.
    """

    start_image: np.ndarray          # (res, res, 3) uint8
    end_image: np.ndarray            # (res, res, 3) uint8
    plan: np.ndarray                 # (T, 1, 2) float64, the actions as commanded
    goal: np.ndarray                 # (2,)
    success: bool
    log_reward: float


class PixelPushT:
    """PushT-2 with one pusher, 64x64 RGB observations and action noise."""

    def __init__(self, cfg: PixelPushTConfig | None = None):
        self.cfg = cfg or PixelPushTConfig()
        self.base = PushT2(self.cfg.base)
        self.resolution = int(self.cfg.resolution)
        self._grid = self._pixel_centres()

    # ------------------------------------------------------------------------------ rendering
    def _pixel_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """World (x, y) of every pixel centre, as two (res, res) arrays.

        Row 0 is the TOP of the image, i.e. the largest y: the usual image convention, so that
        `imshow` of a frame looks like the arena does in a diagram rather than mirrored. Pixel
        *centres* and not corners, so the sampled point is the middle of the square the pixel
        stands for and a shape's rendered extent is symmetric about its true position.
        """
        n = self.resolution
        half = ARENA / 2
        edges = np.linspace(-half, half, n + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        xs, ys = np.meshgrid(centres, centres[::-1], indexing="xy")
        return xs, ys

    def render(self, state: PushTState) -> np.ndarray:
        """The observation: `(res, res, 3)` uint8.

        Painted back to front -- walls, block, pusher -- so a pusher in front of the block occludes
        it, which is what a top-down camera would show and what makes contact visible in the image.
        """
        xs, ys = self._grid
        img = np.zeros((self.resolution, self.resolution, PIXEL_CHANNELS), dtype=np.uint8)
        img[:] = BACKGROUND_RGB

        half = ARENA / 2
        wall = (np.abs(xs) >= half - WALL_THICKNESS) | (np.abs(ys) >= half - WALL_THICKNESS)
        img[wall] = WALL_RGB

        img[self._block_mask(state.block_pose)] = BLOCK_RGB

        px, py = state.pusher_pos[0]
        img[((xs - px) ** 2 + (ys - py) ** 2) <= PUSHER_RADIUS ** 2] = PUSHER_RGB
        return img

    def _block_mask(self, pose: np.ndarray) -> np.ndarray:
        """Which pixels the T covers, from the MJCF's own two boxes, rotated by theta.

        The geometry is read off `model_xml`: with `w = STEM_WIDTH`, the bar is a box at local
        `(0, 1.5w)` of half-size `(2w, 0.5w)` and the stem a box at local `(0, -0.5w)` of half-size
        `(0.5w, 1.5w)`. World points are taken into the block frame by rotating by `-theta`, which
        turns both tests into axis-aligned comparisons.
        """
        xs, ys = self._grid
        x, y, theta = float(pose[0]), float(pose[1]), float(pose[2])
        c, s = np.cos(-theta), np.sin(-theta)
        dx, dy = xs - x, ys - y
        bx = c * dx - s * dy
        by = s * dx + c * dy

        w = STEM_WIDTH
        bar = (np.abs(bx) <= 2 * w) & (np.abs(by - 1.5 * w) <= 0.5 * w)
        stem = (np.abs(bx) <= 0.5 * w) & (np.abs(by + 0.5 * w) <= 1.5 * w)
        return bar | stem

    def observe(self, state: PushTState) -> np.ndarray:
        """The pixel observation. Named to match the state task's `PushTState.observe`.

        No observation noise is added here even though `base.obs_noise` exists: `app:tasks` gives
        the state task `N(0, 0.01 I)` over its 9-vector and the pixel task a `sigma` over *actions*.
        Adding both would apply two different noise models the appendix states for two different
        tasks. See the module docstring.
        """
        return self.render(state)

    # ------------------------------------------------------------------------------- dynamics
    def perturb_action(self, action, rng: np.random.Generator | None):
        """Add `action_sigma` noise and clip to the box. Returns `(noisy_action, n_clipped)`."""
        a = np.asarray(action, dtype=float).reshape(1, 2)
        if rng is None or self.cfg.action_sigma <= 0:
            return a, 0
        noisy = a + rng.normal(scale=self.cfg.action_sigma, size=a.shape)
        clipped = int(np.sum(np.abs(noisy) > 1.0))
        return np.clip(noisy, -1.0, 1.0), clipped

    def step(self, state: PushTState, action,
             rng: np.random.Generator | None = None) -> PushTState:
        """One sub-action, with action noise applied before the simulator sees it."""
        noisy, _ = self.perturb_action(action, rng)
        return self.base.step(state, noisy)

    def rollout(self, state: PushTState, plan,
                rng: np.random.Generator | None = None) -> tuple[PushTState, dict]:
        """Apply a `(T, 1, 2)` plan under action noise.

        Returns the end state and a trace dict holding the block poses, the actions **as actually
        applied**, and how many action components the clip bound -- the applied actions rather than
        the commanded ones, because under noise they are not the same plan and a demonstration that
        stored the commands would mislabel what produced its end image.
        """
        plan = np.asarray(plan, dtype=float).reshape(-1, 1, 2)
        cur = state
        poses = [state.block_pose.copy()]
        applied, n_clipped = [], 0
        for t in range(plan.shape[0]):
            noisy, clipped = self.perturb_action(plan[t], rng)
            n_clipped += clipped
            applied.append(noisy.copy())
            cur = self.base.step(cur, noisy)
            poses.append(cur.block_pose.copy())
        n_components = max(1, 2 * plan.shape[0])
        return cur, {
            "poses": poses,
            "applied": np.asarray(applied).reshape(-1, 1, 2) if applied else np.zeros((0, 1, 2)),
            "n_clipped": n_clipped,
            "clipped_fraction": n_clipped / n_components,
        }

    # ------------------------------------------------------------------------------- episodes
    def sample_episode(self, rng: np.random.Generator) -> tuple[PushTState, np.ndarray]:
        """PushT-2's own episode sampler, unchanged, so the two tasks share a start distribution."""
        return self.base.sample_episode(rng)

    def success(self, state: PushTState, goal) -> bool:
        return self.base.success(state, goal)

    def log_reward(self, state: PushTState, goal) -> float:
        return self.base.log_reward(state, goal)

    def reward(self, state: PushTState, goal) -> float:
        return self.base.reward(state, goal)


def single_pusher_can_move_block(env: PixelPushT | None = None) -> dict:
    """Measure whether one pusher can move the block at all, and by how much.

    This is the question D-27's calibration raises for this task and it is measured rather than
    argued: PushT-2 sets `block_frictionloss = 4.3` against a single pusher's `pusher_force = 4.0`
    precisely so that one pusher cannot move the block, and pixel Push-T has one pusher. If the
    answer is "it cannot", `tab:robust`'s every cell is 0.00 for every method and the table measures
    nothing -- which would be a finding about the task's calibration, not about any method, and is
    why this returns numbers instead of a bool only.

    Returns the block displacement after driving a pusher into the stem at full command.
    """
    env = env or PixelPushT()
    w = STEM_WIDTH
    # The pusher starts just below the stem's bottom edge, on the axis, and drives +y into it.
    state = PushTState(block_pose=np.array([0.0, 0.0, 0.0]), block_vel=np.zeros(3),
                       pusher_pos=np.array([[0.0, -2 * w - PUSHER_RADIUS - 0.01]]),
                       pusher_vel=np.zeros((1, 2)))
    plan = np.tile([0.0, 1.0], (env.cfg.base.horizon, 1, 1))
    end, _trace = env.rollout(state, plan, rng=None)
    moved = float(np.linalg.norm(end.block_pose[:2] - state.block_pose[:2]))
    return {
        "block_displacement": moved,
        "block_rotation": float(end.block_pose[2] - state.block_pose[2]),
        "pusher_displacement": float(np.linalg.norm(end.pusher_pos[0] - state.pusher_pos[0])),
        "moved": bool(moved > 1e-3),
        "horizon": int(env.cfg.base.horizon),
        "pusher_force": float(env.cfg.base.pusher_force),
        "block_frictionloss": float(env.cfg.base.block_frictionloss),
    }


def make_demonstrations(env: PixelPushT, n_demos: int, seed: int = 0,
                        successful_only: bool = False,
                        max_attempts_per_demo: int = 20) -> list[Demonstration]:
    """`n_demos` end-point-only demonstrations, for `tab:robust`'s right half.

    Each is a start image, a plan, and an end image -- **no intermediate observations**, which is
    the training signal the paper claims to work from. The demonstrator is `reference_plan`, the
    same scripted pusher PushT-2 uses, so the demonstrations are the task's own notion of a solution
    rather than a second policy introduced here.

    `successful_only` is **off by default, deliberately.** The appendix says "end-point-only
    training sets of {1,5,...,500} demonstrations" and does not say they succeed; filtering to
    successes would change what a demo count means and, at sigma = 0.5, would quietly make the
    500-demo set draw from a different distribution than the 1-demo set. Every demonstration records
    its own `success`, so a method that wants to filter can, visibly.

    Demonstrations are drawn under the configured `action_sigma`, because that is the environment
    the method will be evaluated in; a noiseless demonstration set paired with a noisy evaluation
    would confound `tab:robust`'s two halves.
    """
    n = int(n_demos)
    if n <= 0:
        raise ValueError(f"n_demos must be positive, got {n_demos}")
    rng = make_rng(seed, "pusht-pixel-demos")
    out: list[Demonstration] = []
    while len(out) < n:
        for _ in range(max_attempts_per_demo):
            state, goal = env.sample_episode(rng)
            plan = reference_plan(env.base, state, goal, rng=rng)
            plan = np.asarray(plan, dtype=float).reshape(-1, 1, 2)
            start_image = env.render(state)
            end, _trace = env.rollout(state, plan, rng=rng)
            demo = Demonstration(
                start_image=start_image,
                end_image=env.render(end),
                plan=plan,
                goal=np.asarray(goal, dtype=float),
                success=env.success(end, goal),
                log_reward=env.log_reward(end, goal),
            )
            if demo.success or not successful_only:
                out.append(demo)
                break
        else:
            raise RuntimeError(
                f"could not produce a successful demonstration in {max_attempts_per_demo} "
                f"attempts at sigma={env.cfg.action_sigma}. With successful_only=True this is "
                f"reachable at high noise; the default (False) does not filter.")
    return out


def demonstration_images(demos: Sequence[Demonstration]) -> tuple[np.ndarray, np.ndarray]:
    """`(starts, ends)` stacked, for feeding a world model a whole demo set at once."""
    if not demos:
        raise ValueError("no demonstrations")
    return (np.stack([d.start_image for d in demos]),
            np.stack([d.end_image for d in demos]))

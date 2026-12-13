"""M2.4: Maze2D-N. appendix section Tasks.

The load-bearing checks are the ones that would let a wrong number into `tab:twoagent`: that no
agent can pass through a wall, that the stated constants are the ones acting, that a collision
really ends the episode, and that "goals are in a room different from all starts" holds for every
sampled episode.
"""
import numpy as np
import pytest

from latentflow.envs.maze2d import (
    COLLISION_RADIUS,
    MEDIUM_MAZE,
    MOVES,
    N_ACTIONS,
    Maze,
    MazeConfig,
    MazeState,
    _any_collision,
    _connected,
    log_reward,
    reward,
    rollout,
    sample_episode,
    sample_uniform_plan,
    step,
    success,
)


@pytest.fixture(scope="module")
def maze():
    return Maze()


# ----------------------------------------------------------------------------- the layout
def test_the_layout_is_d4rls_medium_maze(maze):
    """"8x8 walled grid [d4rl]": `maze2d-medium`, 8 rows by 8 columns with the outer wall."""
    assert MEDIUM_MAZE.shape == (8, 8)
    assert MEDIUM_MAZE[0].all() and MEDIUM_MAZE[-1].all()          # closed at the top and bottom
    assert MEDIUM_MAZE[:, 0].all() and MEDIUM_MAZE[:, -1].all()    # and at the sides
    assert len(maze.free_cells()) == 26
    assert _connected([tuple(c) for c in maze.free_cells()])       # the maze is one maze


def test_every_free_cell_is_in_exactly_one_connected_room(maze):
    """D-24: rooms are the four quadrants of the interior, and each is internally connected."""
    rooms = maze.rooms()
    assert maze.n_rooms == 4
    assert (rooms[~MEDIUM_MAZE] >= 0).all()                        # every free cell has a room
    assert (rooms[MEDIUM_MAZE] == -1).all()                        # and no wall does
    for r in range(maze.n_rooms):
        cells = [tuple(c) for c in maze.room_cells(r)]
        assert len(cells) >= 4
        assert _connected(cells), r
    assert sum(len(maze.room_cells(r)) for r in range(4)) == 26


def test_the_junction_reading_was_rejected_for_a_reason(maze):
    """The measurement D-24 records: cut vertices leave 10 of the 26 free cells in no room."""
    assert len(maze.junctions()) == 10


def test_cells_and_positions_agree(maze):
    assert maze.is_wall(0, 0) and maze.is_wall(7, 7)
    assert not maze.is_wall(1, 1)
    assert maze.is_wall(-1, 3) and maze.is_wall(3, 99)             # outside is wall
    centre = maze.cell_centre([[1, 1]])
    assert np.allclose(centre, [[1.5, 1.5]])                       # (x, y) = (col, row) + 0.5
    assert maze.cell_of([[1.5, 1.5]]).tolist() == [[1, 1]]
    assert maze.room_of([[1.5, 1.5]]).tolist() == [0]


# ---------------------------------------------------------------------------- the dynamics
def test_an_agent_cannot_pass_through_a_wall(maze):
    """1,000 random plans, 8 agents, every recorded position checked against the layout."""
    rng = np.random.default_rng(0)
    cfg = MazeConfig(n_agents=8, horizon=50)
    for _ in range(20):
        state, _ = sample_episode(maze, rng, cfg)
        _, trace = rollout(maze, state, sample_uniform_plan(rng, 8, 50), rng, cfg)
        for pos in trace.reshape(-1, 2):
            assert not maze.is_wall(pos[1], pos[0]), pos


def test_a_wall_hit_reflects_the_velocity_and_scales_it_by_the_restitution(maze):
    """"wall restitution 0.4", on the axis that hit, leaving the other axis alone."""
    # damping 1.0, so that this test sees the restitution alone and not D-40's damping too
    cfg = MazeConfig(n_agents=1, velocity_noise=0.0, impulse=0.0, damping=1.0)
    rng = np.random.default_rng(0)
    # just left of the wall at column 3, moving right and slightly down
    state = MazeState(pos=np.array([[2.9, 1.5]]), vel=np.array([[0.5, 0.05]]))
    nxt = step(maze, state, [0], rng, cfg)
    assert nxt.vel[0, 0] == pytest.approx(-0.4 * 0.5)      # reflected and damped
    assert nxt.vel[0, 1] == pytest.approx(0.05)            # the free axis is untouched
    assert nxt.pos[0, 0] == pytest.approx(2.9)             # and it did not enter the wall
    assert nxt.pos[0, 1] == pytest.approx(1.55)            # but it did slide along it


def test_an_impulse_of_0_2_cell_widths_in_the_named_direction(maze):
    """"Actions {N,S,E,W,no-op} per agent, impulse 0.2 cell widths". North is up, i.e. -y.

    The impulse itself is the stated 0.2; what reaches the velocity is `damping * 0.2`, because
    D-40 applies the damping to the whole updated velocity. Both are asserted, so that a change
    to either constant fails here rather than somewhere downstream.
    """
    rng = np.random.default_rng(0)
    start = np.array([[1.5, 1.5]])
    want_dirs = [[0.0, 0.0], [0.0, -1.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]
    for damping in (1.0, MazeConfig().damping):
        cfg = MazeConfig(n_agents=1, velocity_noise=0.0, damping=damping)
        for action, direction in zip(range(N_ACTIONS), want_dirs, strict=True):
            state = MazeState(pos=start.copy(), vel=np.zeros((1, 2)))
            nxt = step(maze, state, [action], rng, cfg)
            want = damping * cfg.impulse * np.array(direction)
            assert np.allclose(nxt.vel[0], want), (damping, action)
    assert MazeConfig().impulse == 0.2
    assert np.allclose(MOVES[1], [0.0, -1.0])


def test_the_velocity_noise_is_the_stated_normal(maze):
    """"velocity noise N(0, 0.05 I)": D-40 reads 0.05 as the **standard deviation**.

    The literal reading -- 0.05 as the variance, sd sqrt(0.05) -- stays reachable with
    `noise_is_variance=True`, and both are measured off the draws the environment actually makes.
    """
    assert MazeConfig().noise_is_variance is False                   # D-40
    for is_variance, want_sd in ((False, 0.05), (True, float(np.sqrt(0.05)))):
        cfg = MazeConfig(n_agents=1, impulse=0.0, damping=1.0,
                         noise_is_variance=is_variance)
        assert cfg.sigma == pytest.approx(want_sd)
        rng = np.random.default_rng(1)
        vels = []
        for _ in range(4000):
            state = MazeState(pos=np.array([[1.5, 1.5]]), vel=np.zeros((1, 2)))
            vels.append(step(maze, state, [0], rng, cfg).vel[0])
        vels = np.array(vels)
        assert abs(vels.std() - want_sd) < 0.01 * max(1.0, want_sd / 0.05), is_variance
        assert abs(vels.mean()) < 0.01 * max(1.0, want_sd / 0.05), is_variance


def test_with_damping_switched_off_it_is_a_free_point_mass(maze):
    """The literal reading of the appendix: `damping=1.0`, which D-40 replaces as the default."""
    cfg = MazeConfig(n_agents=1, impulse=0.0, velocity_noise=0.0, damping=1.0)
    rng = np.random.default_rng(0)
    state = MazeState(pos=np.array([[1.2, 1.2]]), vel=np.array([[0.1, 0.1]]))
    for i in range(3):
        state = step(maze, state, [0], rng, cfg)
        assert np.allclose(state.pos[0], [1.2 + 0.1 * (i + 1)] * 2)
        assert np.allclose(state.vel[0], [0.1, 0.1])


def test_the_default_damping_is_d40s_and_it_decays_an_idle_velocity(maze):
    """D-40: 0.8 per step, so an idle agent's velocity is a geometric decay, not a constant."""
    assert MazeConfig().damping == pytest.approx(0.8)
    cfg = MazeConfig(n_agents=1, impulse=0.0, velocity_noise=0.0)
    rng = np.random.default_rng(0)
    state = MazeState(pos=np.array([[1.5, 1.5]]), vel=np.array([[0.2, 0.0]]))
    for i in range(3):
        state = step(maze, state, [0], rng, cfg)
        assert state.vel[0, 0] == pytest.approx(0.2 * 0.8 ** (i + 1))
    # and the switch still takes any other value
    other = step(maze, MazeState(pos=np.array([[1.5, 1.5]]), vel=np.array([[0.2, 0.0]])),
                 [0], rng, MazeConfig(n_agents=1, impulse=0.0, velocity_noise=0.0, damping=0.5))
    assert other.vel[0, 0] == pytest.approx(0.1)


# --------------------------------------------------------------------------- collisions
def test_a_collision_ends_the_episode_and_later_actions_change_nothing(maze):
    """"A collision between any two agents (||s^i-s^j||<0.08) gives reward -1 and ends it"."""
    cfg = MazeConfig(n_agents=2, velocity_noise=0.0, impulse=0.0)
    rng = np.random.default_rng(0)
    state = MazeState(pos=np.array([[1.5, 1.5], [1.56, 1.5]]), vel=np.zeros((2, 2)))
    assert _any_collision(state.pos, COLLISION_RADIUS)
    moving = MazeState(pos=np.array([[1.4, 1.5], [1.6, 1.5]]), vel=np.array([[0.08, 0.0],
                                                                            [-0.08, 0.0]]))
    after = step(maze, moving, [0, 0], rng, cfg)
    assert after.collided
    frozen = step(maze, after, [3, 4], rng, cfg)
    assert np.array_equal(frozen.pos, after.pos) and frozen.steps == after.steps
    assert reward(after, np.zeros((2, 2))) == -1.0
    assert not success(after, after.pos)                  # at the goal, but it collided


def test_the_collision_radius_is_exclusive(maze):
    assert _any_collision(np.array([[0.0, 0.0], [0.0, 0.079]]), COLLISION_RADIUS)
    assert not _any_collision(np.array([[0.0, 0.0], [0.0, 0.08]]), COLLISION_RADIUS)
    assert not _any_collision(np.array([[0.0, 0.0]]), COLLISION_RADIUS)


# ----------------------------------------------------------------------------- episodes
@pytest.mark.parametrize("n_agents", [1, 2, 3, 4, 6, 8])
def test_goals_are_in_a_room_different_from_every_start(maze, n_agents):
    """The one sentence about episode layout, checked for every N the appendix lists."""
    rng = np.random.default_rng(n_agents)
    cfg = MazeConfig(n_agents=n_agents)
    for _ in range(30):
        state, goals = sample_episode(maze, rng, cfg)
        assert state.pos.shape == (n_agents, 2) and goals.shape == (n_agents, 2)
        goal_rooms = set(maze.room_of(goals).tolist())
        start_rooms = set(maze.room_of(state.pos).tolist())
        assert len(goal_rooms) == 1
        assert goal_rooms.isdisjoint(start_rooms)
        assert not _any_collision(state.pos, cfg.collision_radius)
        assert np.allclose(state.vel, 0.0)
        for p in np.concatenate([state.pos, goals]):
            assert not maze.is_wall(p[1], p[0])


def test_episodes_are_reproducible_from_the_seed(maze):
    cfg = MazeConfig(n_agents=2)
    a, ga = sample_episode(maze, np.random.default_rng(7), cfg)
    b, gb = sample_episode(maze, np.random.default_rng(7), cfg)
    c, _ = sample_episode(maze, np.random.default_rng(8), cfg)
    assert np.array_equal(a.pos, b.pos) and np.array_equal(ga, gb)
    assert not np.array_equal(a.pos, c.pos)


def test_the_reward_orders_a_collision_below_every_collision_free_outcome(maze):
    """D-25: `exp(-||x_T-x*||^2) > 0 > -1`, which is the ordering the appendix's -1 implies."""
    goals = np.array([[1.5, 1.5], [5.5, 5.5]])
    good = MazeState(pos=goals.copy(), vel=np.zeros((2, 2)))
    assert reward(good, goals) == pytest.approx(1.0)
    assert log_reward(good, goals) == pytest.approx(0.0)
    far = MazeState(pos=np.array([[6.5, 6.5], [1.2, 1.2]]), vel=np.zeros((2, 2)))
    assert 0.0 < reward(far, goals) < reward(good, goals)
    crashed = MazeState(pos=goals.copy(), vel=np.zeros((2, 2)), collided=True)
    assert reward(crashed, goals) == -1.0 < reward(far, goals)


def test_success_needs_every_agent_within_one_cell_width(maze):
    goals = np.array([[1.5, 1.5], [5.5, 5.5]])
    close = MazeState(pos=np.array([[2.4, 1.5], [5.5, 4.6]]), vel=np.zeros((2, 2)))
    assert success(close, goals)
    one_short = MazeState(pos=np.array([[2.6, 1.5], [5.5, 5.5]]), vel=np.zeros((2, 2)))
    assert not success(one_short, goals)


def test_the_observation_is_positions_and_velocities(maze):
    state = MazeState(pos=np.arange(4).reshape(2, 2).astype(float),
                      vel=np.arange(4, 8).reshape(2, 2).astype(float))
    assert state.flat().tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert state.flat().dtype == np.float32


def test_e7_action_noise_can_depend_on_where_the_agent_is(maze):
    """E7 marks half the arena: "action-noise std 0.5 in a marked half, 0 elsewhere"."""
    cfg = MazeConfig(n_agents=2, impulse=0.0,
                     noise_scale_fn=lambda pos: (pos[:, 0] > 4.0).astype(float))
    rng = np.random.default_rng(0)
    state = MazeState(pos=np.array([[1.5, 1.5], [5.5, 5.5]]), vel=np.zeros((2, 2)))
    nxt = step(maze, state, [0, 0], rng, cfg)
    assert np.allclose(nxt.vel[0], 0.0)                    # quiet half: no noise at all
    assert not np.allclose(nxt.vel[1], 0.0)                # noisy half


def test_a_wrong_number_of_actions_is_refused(maze):
    with pytest.raises(ValueError, match="actions for"):
        step(maze, MazeState(pos=np.zeros((2, 2)), vel=np.zeros((2, 2))), [0],
             np.random.default_rng(0), MazeConfig(n_agents=2))

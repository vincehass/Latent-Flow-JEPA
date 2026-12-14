"""D-29's greedy oracle, and the `tau`/`R*` calibration it feeds (ESC-009, instruction 015).

The expensive property -- that the expert beats a uniform plan -- is checked on a real small
SERGIO graph. Everything about *how* `tau` is defined is checked on arrays, because the
definition is where a wrong number would be invisible: a threshold that is off by one episode
still looks like a threshold.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from latentflow.envs.grn import profile, rollout_plan, sample_graph, start_state_pool
from latentflow.envs.sergio_loader import sergio_dir
from latentflow.eval import evaluate_grn, make_grn_episodes, make_grn_target
from latentflow.eval.calibration import (
    CALIBRATION_METHOD,
    Calibration,
    calibrate,
    load_calibration,
    tau_from_distances,
)
from latentflow.eval.greedy_oracle import greedy_oracle_plan, greedy_oracle_plan_fn
from latentflow.eval.metrics import success_rate
from latentflow.utils.results import save_result

has_clone = (sergio_dir() / "SERGIO" / "sergio.py").is_file()
requires_sergio = pytest.mark.skipif(not has_clone, reason="SERGIO clone absent (docs/DATA.md)")

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"n_genes": 60, "n_mr": 5, "mean_in_degree": 3, "n_cells": 5, "sampling_state": 3}
MICRO = 20          # 1,000 in the real task; 20 keeps 61 candidates x 3 steps affordable here
HORIZON = 3


@pytest.fixture(scope="module")
def small_task(tmp_path_factory):
    graph = sample_graph(0, workdir=tmp_path_factory.mktemp("grn"), **SMALL)
    pool = start_state_pool(graph, 0, burn_in=MICRO)
    target = make_grn_target(graph, pool, 54321, horizon=HORIZON, n_cells=SMALL["n_cells"],
                             micro_steps=MICRO)
    episodes = make_grn_episodes(pool, 54321, n_episodes=2, n_cells=SMALL["n_cells"])
    return graph, pool, target, episodes


# ------------------------------------------------------------------ the expert itself
@requires_sergio
def test_greedy_plan_has_the_right_shape_and_legal_actions(small_task):
    graph, _, target, episodes = small_task
    plan = greedy_oracle_plan(graph, episodes[0], target.x_star, horizon=HORIZON,
                              micro_steps=MICRO)
    assert plan.shape == (HORIZON, 1)
    assert plan.dtype == np.int64
    assert np.all((plan >= 0) & (plan <= graph.n_genes)), "action outside 0..n_genes"


@requires_sergio
def test_greedy_plan_is_deterministic_given_the_episode(small_task):
    """The expert reads the simulator, so it must still be a function of (graph, episode, x*)."""
    graph, _, target, episodes = small_task
    a = greedy_oracle_plan(graph, episodes[0], target.x_star, horizon=HORIZON, micro_steps=MICRO)
    b = greedy_oracle_plan(graph, episodes[0], target.x_star, horizon=HORIZON, micro_steps=MICRO)
    assert np.array_equal(a, b)


@requires_sergio
def test_greedy_expert_beats_a_uniform_plan(small_task):
    """The whole point of an expert: it must get closer to `x*` than a plan drawn at random.

    If this fails, `tau` calibrated from it would be *looser* than a random planner's own worst
    case, and every method would score 100% success.
    """
    graph, _, target, episodes = small_task
    x_star = np.asarray(target.x_star)
    greedy = evaluate_grn(episodes, greedy_oracle_plan_fn(graph, x_star, horizon=HORIZON,
                                                          micro_steps=MICRO),
                          graph, target, micro_steps=MICRO, n_cells=SMALL["n_cells"])
    rng = np.random.default_rng(0)
    uniform_d = []
    for ep in episodes:
        for _ in range(5):
            plan = rng.integers(0, graph.n_genes + 1, size=(HORIZON, 1))
            cells, _ = rollout_plan(graph, plan, np.random.default_rng(1), x0=ep.start_cells,
                                    micro_steps=MICRO, n_cells=SMALL["n_cells"])
            uniform_d.append(float(np.linalg.norm(profile(cells) - x_star)))
    assert greedy["distance"].mean() < float(np.mean(uniform_d))


@requires_sergio
def test_greedy_oracle_refuses_the_two_agent_task(small_task):
    graph, _, target, episodes = small_task
    with pytest.raises(ValueError, match="single-agent"):
        greedy_oracle_plan(graph, episodes[0], target.x_star, horizon=HORIZON,
                           micro_steps=MICRO, n_agents=2)


# ------------------------------------------------------------------ what tau means
def test_tau_is_the_smallest_threshold_that_succeeds_everywhere():
    d = np.array([1.0, 2.0, 3.0])
    tau = tau_from_distances(d)
    assert success_rate(d < tau) == 1.0
    # and nothing smaller does: the infimum itself fails the worst episode
    assert success_rate(d < float(d.max())) < 1.0
    assert tau > d.max()


def test_tau_is_the_next_float_not_a_padded_maximum():
    """A 1% or 1e-6 pad would be an invented number. The threshold is exactly nextafter(max)."""
    d = np.array([0.5, 7.25])
    assert tau_from_distances(d) == np.nextafter(7.25, np.inf)


def test_tau_refuses_an_empty_or_diverged_episode_set():
    with pytest.raises(ValueError, match="at least one"):
        tau_from_distances([])
    with pytest.raises(ValueError, match="non-finite"):
        tau_from_distances([1.0, np.inf])


def test_tau_is_pooled_over_seeds_not_averaged():
    """One threshold per task (`app:metrics`), set by the hardest episode of any seed."""
    records = [
        {"seed": 0, "extra": {"per_episode": {"distance": [1.0, 2.0],
                                              "log_reward": [-1.0, -4.0]}}},
        {"seed": 1, "extra": {"per_episode": {"distance": [9.0], "log_reward": [-81.0]}}},
    ]
    cal = calibrate(records)
    assert cal.tau == np.nextafter(9.0, np.inf)
    assert cal.n_episodes == 3
    assert cal.seeds == (0, 1)
    # the per-seed thresholds are kept, and seed 0's is far below the pooled one
    assert cal.tau_per_seed == (np.nextafter(2.0, np.inf), np.nextafter(9.0, np.inf))


def test_r_star_is_the_mean_log_reward_over_every_episode():
    records = [
        {"seed": 0, "extra": {"per_episode": {"distance": [1.0, 2.0],
                                              "log_reward": [-1.0, -4.0]}}},
        {"seed": 1, "extra": {"per_episode": {"distance": [3.0], "log_reward": [-9.0]}}},
    ]
    # the mean over the 3 episodes, NOT the mean of the two per-seed means
    assert calibrate(records).r_star == pytest.approx((-1.0 - 4.0 - 9.0) / 3)


def test_calibrate_refuses_a_record_without_per_episode_arrays():
    with pytest.raises(ValueError, match="per_episode.distance"):
        calibrate([{"seed": 0, "metrics": {"distance_mean": 2.0}}])
    with pytest.raises(ValueError, match="per_episode.log_reward"):
        calibrate([{"seed": 0, "extra": {"per_episode": {"distance": [1.0]}}}])


def test_calibrate_refuses_an_empty_pool():
    with pytest.raises(ValueError, match="no greedy-oracle records"):
        calibrate([])


# ------------------------------------------------------------------ the loader the eval reads
def test_load_calibration_is_none_before_the_oracle_has_run(tmp_path):
    """ESC-009's state. `None` is not an error, and must not become a default tau."""
    assert load_calibration(tmp_path, "grn500-oracle", "GRN-500") is None


def test_load_calibration_round_trips_what_pooling_wrote(tmp_path):
    cal = Calibration(tau=3.5, r_star=-12.25, n_episodes=2000, seeds=tuple(range(10)),
                      tau_per_seed=tuple(float(i) for i in range(10)))
    save_result(tmp_path, "grn500-oracle", "GRN-500", CALIBRATION_METHOD, 0,
                {"tau": cal.tau, "R_star": cal.r_star, "n_episodes": cal.n_episodes},
                {"seeds": list(cal.seeds)}, "cpu", 0.0,
                {"tau_per_seed": list(cal.tau_per_seed)})
    back = load_calibration(tmp_path, "grn500-oracle", "GRN-500")
    assert back == cal


def test_calibration_record_is_not_filed_under_a_method(tmp_path):
    """It must not be picked up as if it were a method's seed results."""
    path = save_result(tmp_path, "grn500-oracle", "GRN-500", CALIBRATION_METHOD, 0,
                       {"tau": 1.0, "R_star": -1.0, "n_episodes": 1}, {"seeds": [0]}, "cpu", 0.0)
    assert path.parent.name == CALIBRATION_METHOD == "calibration"
    assert json.loads(path.read_text())["method"] == "calibration"


# ------------------------------------------------------------------ parallel planning
@requires_sergio
def test_parallel_planning_matches_serial_planning_exactly(small_task):
    """`--workers` must change the wall time and nothing else.

    200 episodes a seed is ~140 CPU-h in series, so the calibration has to run in parallel; the
    usual way a parallel rewrite goes wrong is that work-splitting reaches the RNG and the answers
    drift by an amount too small to notice. Every draw here is keyed on the episode index and the
    step, so this is exact equality, not a tolerance.
    """
    from scripts.greedy_oracle import expert_plans
    graph, _, target, episodes = small_task
    x_star = np.asarray(target.x_star)
    serial = expert_plans(graph, episodes, x_star, HORIZON, MICRO, workers=1)
    parallel = expert_plans(graph, episodes, x_star, HORIZON, MICRO, workers=2)
    assert sorted(serial) == sorted(parallel) == [ep.index for ep in episodes]
    for index in serial:
        assert np.array_equal(serial[index], parallel[index]), f"episode {index} drifted"


# ------------------------------------------------------------------ what --pool refuses
def _oracle_record(root, seed: int, n_episodes: int) -> None:
    from scripts.greedy_oracle import ORACLE_METHOD
    rng = np.random.default_rng(seed)
    d = rng.uniform(1.0, 2.0, size=n_episodes)
    save_result(root, "grn500-oracle", "GRN-500", ORACLE_METHOD, seed,
                {"n_episodes": n_episodes, "tau_seed": tau_from_distances(d)},
                {"task": "grn500"}, "cpu", 1.0,
                {"per_episode": {"distance": d.tolist(), "log_reward": (-d**2).tolist()}})


def _pool(root, *extra):
    return subprocess.run(
        [sys.executable, "scripts/greedy_oracle.py", "--pool", "--results-root", str(root),
         *extra],
        cwd=ROOT, capture_output=True, text=True, check=False)


def test_pooling_refuses_a_canary_sized_record(tmp_path):
    """The canary writes 10 episodes into exactly the place the calibration is read from.

    tau is a maximum, so a 10-episode pool is a looser threshold than a 200-episode one, and the
    record would still say `episode_set: validation` and carry a real git sha. This is the single
    most likely way a wrong tau reaches a table.
    """
    for seed in range(10):
        _oracle_record(tmp_path, seed, n_episodes=10)
    out = _pool(tmp_path)
    assert out.returncode != 0
    assert "fewer than 200 episodes" in out.stdout + out.stderr
    assert not (tmp_path / "grn500-oracle/GRN-500/calibration/seed_0.json").exists()


def test_pooling_refuses_a_missing_seed(tmp_path):
    for seed in range(9):
        _oracle_record(tmp_path, seed, n_episodes=200)
    out = _pool(tmp_path)
    assert out.returncode != 0
    assert "[9] have no greedy-oracle record" in out.stdout + out.stderr


def test_pooling_writes_the_calibration_when_every_seed_is_complete(tmp_path):
    for seed in range(10):
        _oracle_record(tmp_path, seed, n_episodes=200)
    out = _pool(tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    cal = load_calibration(tmp_path, "grn500-oracle", "GRN-500")
    assert cal is not None
    assert cal.n_episodes == 2000
    assert cal.seeds == tuple(range(10))
    assert len(cal.tau_per_seed) == 10
    # the pooled threshold is the largest of the per-seed ones, not their mean
    assert cal.tau == max(cal.tau_per_seed)


# ------------------------------------------------- wall time and CPU time are different numbers
def _burn(n: int) -> int:
    """Measurable CPU in a worker process. Top-level so it pickles."""
    return sum(i * i for i in range(n))


def test_cpu_seconds_counts_the_workers_not_just_this_process():
    """`time.process_time()` would report a fraction of the work at `--workers > 1`.

    Job 10475095 recorded 226.6 wall "seconds_per_episode" at 10 workers. Multiplied by the 2,000
    episodes the calibration needs, that reads as 126 CPU-h against an actual ~1,259 core-h --
    understated tenfold, in the cheap direction, by a metric name that did not say which clock it
    meant. Recording a CPU figure instead is worth nothing unless it really counts the children,
    so this burns known CPU in four worker processes and checks that it is accounted for.
    """
    from concurrent.futures import ProcessPoolExecutor

    from scripts.greedy_oracle import cpu_seconds

    own_before = time.process_time()
    before = cpu_seconds()
    with ProcessPoolExecutor(max_workers=4) as pool:
        assert all(r > 0 for r in pool.map(_burn, [2_000_000] * 4))
    child_cpu = cpu_seconds() - before
    own_cpu = time.process_time() - own_before

    # the parent barely worked; the pool did. `process_time` sees only the parent, which is the
    # whole reason this helper exists.
    assert child_cpu > 0.2, f"workers' CPU not accounted for (got {child_cpu:.3f}s)"
    assert child_cpu > own_cpu, (
        f"cpu_seconds() {child_cpu:.3f}s is not above process_time() {own_cpu:.3f}s, so it is "
        "not counting the workers")


# ------------------------------------------------------------------ episode chunks
def _chunk_record(root, graph_seed: int, start: int, count: int, distances) -> None:
    """A chunk record exactly as `--episode-start` writes one: stem `shard`, chunk id as `seed`."""
    from scripts.greedy_oracle import ORACLE_METHOD, chunk_id
    d = np.asarray(distances, dtype=float)
    save_result(root, "grn500-oracle", "GRN-500", ORACLE_METHOD,
                chunk_id(graph_seed, start, count),
                {"n_episodes": len(d), "tau_seed": tau_from_distances(d)},
                {"task": "grn500", "graph_seed": graph_seed, "episode_start": start,
                 "episode_count": count},
                "cpu", 1.0,
                {"per_episode": {"distance": d.tolist(), "log_reward": (-d**2).tolist()}},
                stem="shard")


def test_a_chunk_id_is_unique_across_seeds():
    from scripts.greedy_oracle import chunk_id
    ids = {chunk_id(seed, start, 20) for seed in range(10) for start in range(0, 200, 20)}
    assert len(ids) == 100, "two chunks share a file name"


def test_a_chunk_that_does_not_tile_is_refused():
    from scripts.greedy_oracle import chunk_id
    with pytest.raises(SystemExit, match="not a multiple of"):
        chunk_id(0, 15, 20)


def test_chunks_of_one_seed_are_concatenated_in_episode_order(tmp_path):
    from scripts.greedy_oracle import merge_chunks

    _chunk_record(tmp_path, 3, 0, 2, [1.0, 2.0])
    _chunk_record(tmp_path, 3, 2, 2, [9.0, 3.0])
    records = [json.loads(p.read_text())
               for p in sorted((tmp_path / "grn500-oracle/GRN-500/greedy_oracle").glob("*.json"))]
    merged = merge_chunks(records, 4)
    assert len(merged) == 1
    one = merged[0]
    assert one["seed"] == 3, "the merged record is keyed on the GRAPH seed, not a chunk id"
    assert one["metrics"]["n_episodes"] == 4
    assert one["extra"]["per_episode"]["distance"] == [1.0, 2.0, 9.0, 3.0]
    # the per-seed threshold is recomputed over the whole seed, not taken from the first chunk
    assert one["metrics"]["tau_seed"] == np.nextafter(9.0, np.inf)


def test_a_missing_middle_chunk_is_refused_not_quietly_pooled(tmp_path):
    """The failure this guards: `n_episodes` still looks plausible and the hardest episode is gone.

    tau is a maximum, so an absent episode lowers the threshold for every method in the paper.
    """
    from scripts.greedy_oracle import merge_chunks

    _chunk_record(tmp_path, 0, 0, 2, [1.0, 2.0])
    _chunk_record(tmp_path, 0, 4, 2, [3.0, 4.0])          # chunk at 2 never ran
    records = [json.loads(p.read_text())
               for p in sorted((tmp_path / "grn500-oracle/GRN-500/greedy_oracle").glob("*.json"))]
    with pytest.raises(SystemExit, match="do not tile"):
        merge_chunks(records, 6)


def test_a_seed_with_both_a_whole_record_and_chunks_is_refused(tmp_path):
    """Pooling both would count the same episodes twice."""
    from scripts.greedy_oracle import ORACLE_METHOD, merge_chunks

    _chunk_record(tmp_path, 0, 0, 2, [1.0, 2.0])
    save_result(tmp_path, "grn500-oracle", "GRN-500", ORACLE_METHOD, 0,
                {"n_episodes": 2}, {"task": "grn500", "graph_seed": 0, "episode_start": None},
                "cpu", 1.0, {"per_episode": {"distance": [1.0, 2.0], "log_reward": [-1.0, -4.0]}})
    records = [json.loads(p.read_text())
               for p in sorted((tmp_path / "grn500-oracle/GRN-500/greedy_oracle").glob("*.json"))]
    with pytest.raises(SystemExit, match="both a whole-seed record and"):
        merge_chunks(records, 2)


def test_pooling_chunked_seeds_gives_the_same_tau_as_whole_seeds(tmp_path):
    """Chunking must change the wall time and nothing else -- the same property as `--workers`."""
    from scripts.greedy_oracle import merge_chunks

    rng = np.random.default_rng(0)
    truth = {seed: rng.uniform(1.0, 20.0, size=4) for seed in range(10)}
    for seed, d in truth.items():
        _chunk_record(tmp_path, seed, 0, 2, d[:2])
        _chunk_record(tmp_path, seed, 2, 2, d[2:])
    records = [json.loads(p.read_text())
               for p in sorted((tmp_path / "grn500-oracle/GRN-500/greedy_oracle").glob("*.json"))]
    from latentflow.eval.calibration import calibrate
    cal = calibrate(merge_chunks(records, 4))
    assert cal.n_episodes == 40
    assert cal.seeds == tuple(range(10))
    assert cal.tau == tau_from_distances(np.concatenate(list(truth.values())))


# ------------------------------------------------- the array template's arithmetic (job 10475801)
def test_the_tau_array_tiles_every_seeds_episode_list_exactly():
    """1,000 tasks must cover 10 x 200 episodes once each -- checked against the real constants.

    The Main-2 array taught this: an index decode that is one task short loses a shard silently,
    and `--pool` would then refuse the whole calibration after 975 CPU-h had been spent.
    """
    from scripts.greedy_oracle import CALIBRATION_EPISODES, CALIBRATION_SEEDS, chunk_id
    text = (ROOT / "slurm" / "fir_tau_array.sbatch").read_text()
    assert "#SBATCH --array=0-999" in text
    assert "--episode-count 2" in text
    assert "#SBATCH --cpus-per-task=1" in text, "worker-parallel tasks are charged 30 % more"
    # One SERGIO workdir per task. `sample_graph` truncates `targets.txt` before SERGIO reads it,
    # so chunks of one seed sharing a directory can read a half-written file.
    assert '--workdir "$SCRATCH_DIR/grn_graph_oracle_${SEED}_${CHUNK}"' in text, (
        "the tau array's chunks share a SERGIO workdir")
    covered: dict[int, set[int]] = {}
    ids = set()
    for task in range(1000):
        seed, chunk = task // 100, task % 100
        start = chunk * 2
        covered.setdefault(seed, set()).update(range(start, start + 2))
        ids.add(chunk_id(seed, start, 2))
    assert sorted(covered) == list(CALIBRATION_SEEDS)
    for seed, episodes in covered.items():
        assert episodes == set(range(CALIBRATION_EPISODES)), f"seed {seed} is not tiled"
    assert len(ids) == 1000, "two chunks would write the same shard file"


def test_the_tau_array_asks_for_enough_wall_time():
    """0.488 CPU-h an episode (job 10475801) x 2 episodes, against the template's own limit."""
    text = (ROOT / "slurm" / "fir_tau_array.sbatch").read_text()
    limit = next(line for line in text.splitlines() if "--time=" in line).split("=")[-1]
    hours, minutes, _ = (int(v) for v in limit.split(":"))
    assert hours + minutes / 60 > 2 * (1755.30 / 3600), "two episodes do not fit the time limit"


def test_the_oracle_writes_the_calibration_where_run_py_reads_it():
    """Two constants in two files, and nothing but this test ties them together.

    `scripts/greedy_oracle.py --experiment` defaults to one name and `scripts/run.py` looks under
    another; the array template passes no `--experiment`, so if either moved, 975 CPU-h of
    calibration would land in a directory nothing reads, and `grn_metrics` would go on quietly
    leaving `success_rate` out of every record (D-33's rule) as though τ had never been computed.
    """
    import scripts.run as run_py
    from scripts.greedy_oracle import main as _  # noqa: F401  (import for the module's side effects)

    source = (ROOT / "scripts" / "greedy_oracle.py").read_text()
    assert f'ap.add_argument("--experiment", default="{run_py.ORACLE_EXPERIMENT}")' in source, (
        f"the oracle's default experiment is not run.py's ORACLE_EXPERIMENT "
        f"({run_py.ORACLE_EXPERIMENT!r})")
    assert "--experiment" not in (ROOT / "slurm" / "fir_tau_array.sbatch").read_text(), (
        "the array overrides the experiment name; this test no longer checks what it claims")


# ------------------------------- one graph dominating the pooled threshold (instruction 016 §6)
def _oracle_record_with_distances(root, seed: int, distances) -> None:
    """A per-seed record whose episode distances are given, so tau_seed is controlled exactly."""
    from scripts.greedy_oracle import ORACLE_METHOD
    d = np.asarray(distances, dtype=float)
    save_result(root, "grn500-oracle", "GRN-500", ORACLE_METHOD, seed,
                {"n_episodes": int(d.size), "tau_seed": tau_from_distances(d)},
                {"task": "grn500"}, "cpu", 1.0,
                {"per_episode": {"distance": d.tolist(), "log_reward": (-d**2).tolist()}})


def test_pooling_flags_a_graph_whose_tau_is_over_twice_the_median(tmp_path):
    """Instruction 016 §6, VERIFY 031 note 2.

    tau is a MAXIMUM over episodes, pooled over seeds, so one graph whose greedy expert reaches
    much further sets the threshold for all ten -- and success rate is measured against that
    threshold. If that happens, SR reads "the planner came within reach of the best of ten graphs'
    experts" rather than "of a typical one", and the report has to say so. The comparison is the
    MEDIAN, because the mean is moved by the very outlier being looked for.
    """
    for seed in range(10):
        # nine graphs around 1.0, one at 5x: the median is unmoved, the pooled maximum is not
        scale = 5.0 if seed == 7 else 1.0
        _oracle_record_with_distances(tmp_path, seed, np.full(3, scale))
    res = _pool(tmp_path, "--episodes", "3")
    assert res.returncode == 0, res.stderr[-2000:]
    assert "exceed twice the median" in res.stdout, res.stdout
    assert "(7," in res.stdout, res.stdout            # named, so the report can name it

    record = json.loads((tmp_path / "grn500-oracle" / "GRN-500" / CALIBRATION_METHOD
                         / "seed_0.json").read_text())
    assert record["metrics"]["n_graphs_over_twice_median_tau"] == 1.0
    flagged = record["extra"]["graphs_over_twice_median_tau"]
    assert [f["seed"] for f in flagged] == [7]
    assert flagged[0]["times_median"] == pytest.approx(5.0)
    # the pooled threshold is the outlier's, which is the thing that matters
    assert record["metrics"]["tau_pooled_over_median"] == pytest.approx(5.0)


def test_pooling_says_so_when_no_graph_dominates(tmp_path):
    """The other half: a check that only ever warns would be ignored within a week."""
    for seed in range(10):
        _oracle_record_with_distances(tmp_path, seed, np.full(3, 1.0 + 0.01 * seed))
    res = _pool(tmp_path, "--episodes", "3")
    assert res.returncode == 0, res.stderr[-2000:]
    assert "no graph exceeds twice the median" in res.stdout, res.stdout
    record = json.loads((tmp_path / "grn500-oracle" / "GRN-500" / CALIBRATION_METHOD
                         / "seed_0.json").read_text())
    assert record["metrics"]["n_graphs_over_twice_median_tau"] == 0.0
    assert record["extra"]["graphs_over_twice_median_tau"] == []

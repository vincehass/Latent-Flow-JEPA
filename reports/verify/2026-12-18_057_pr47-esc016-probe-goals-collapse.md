# VERIFY report 057 — PR #47 (`build/034-1-esc016-probe`, head `3835854`)

**Verdict: PASS-WITH-NOTES, with one required fix.** The code is sound and the three claims
ORCHESTRATOR asked me to test first all hold: no result is committed, `tab:collapse` reads `main1`
and renders every cell `\TBD`, and a baseline that beats LF prints plainly. The required fix is in a
document, not in the code: `docs/PAPER_TODO.md` row 62 carries a demonstrator figure into the paper
that the task's own training data contradicts.

## 1. The three claims I was asked to test first

**No results committed — passes.** Against main, `results/` changes by one file,
`results/e5/figure_data.json`, and the tree is clean. There is no pixel Push-T and no Maze2D phase-2
record anywhere under `results/`. Reports 051 §7 and 052 §2.2 say the smokes are not results and the
repository agrees.

The one results file that did change is correct: the new `nashconv_annealed_resolution` and
`nashconv_resolution_by_beta` blocks equal the 60 E5 records' own
`nashconv_resolution` / `nashconv_quanta` / `nashconv_at_resolution_floor` **verbatim**, checked
entry by entry across all six panels. That closes report 054's note that the figure could not see
the two float32-floor points.

**`tab:collapse` adds no run — passes.** All three columns (`val_effective_rank`, `val_decoder_r2`,
`val_decoder_r2_rollout`) are written at every one of the three full-run record sites
(`scripts/run.py:1375`, `1507`, `1661`, through `_collapse_metrics`), and `measure_latent()` is
called at line 1269, before `seed_everything(derive_seed(args.seed, "phase2"))`, so nothing it draws
can reach phase 2. §4.1's premise was real: the call existed only inside the `--phase1-only` branch,
where an external baseline never appears (D-67).

**A baseline beating LF prints plainly — passes, measured through the real pipeline.** Their test
renders synthetic cells, which cannot catch a sort in the cell-building path, so I built twenty
records per method — nine methods, ten seeds — with PLDM at effective rank 40.0 and decoder
R² 0.62 against LF's 9.0 and 0.28, ran `scripts/aggregate.py` and then `make_tables.py` on them.
PLDM prints `40.0 [40.0, 40.1]` and `0.624 [0.622, 0.627]` in its own row, in specification order,
with no highlighting, no reordering and no mark of LF as best — the only method in the table that
clears either floor is the baseline, and the table says so.

## 2. The required fix: row 62's demonstrator is not the demonstrator the data contains

`docs/PAPER_TODO.md` row 62 (from report 052 §3) tells the paper to print the range `SR_agent` can
express on Maze2D-2 as **0.015 to 0.160**, the top being "the goal-directed demonstrator" over the
100 test episodes, with mean log-reward −19.357.

I reproduced the bottom exactly and the top not at all. On the same 100 episodes at `eval_seed`
12345, with `MazeConfig(n_agents=2, horizon=50, goal_tolerance=1.0)`:

| plan | SR joint | SR\_agent | mean log-reward |
|---|---|---|---|
| no-op | 0.000 | **0.015** | **−35.173** |
| demonstrator at **ε = 0.1** (8 plan streams) | 0.000–0.030 | **0.075–0.135** | −24.74 … −22.99 |
| demonstrator at **ε = 0** (8 plan streams) | 0.000–0.040 | **0.130–0.190** | −21.96 … −19.37 |
| row 62's figures | 0.030 | 0.160 | −19.357 |

Mean start distance **3.9933** cells reproduces to four figures. The row's numbers sit inside the
ε = 0 band and outside the ε = 0.1 one, so the row was measured with a **noiseless** demonstrator.

**The task's own data says which demonstrator belongs at the top of that range, and it is not that
one.** `scripts/gen_maze_data.py` generates the goal-directed half at `EPSILON = 0.1` (D-26). I
regenerated 2,000 episodes of the training stream at `data_seed 0` and read its own statistics:
joint **0.005**, per agent **0.065** — against the committed split's 0.007 / 0.070 the row quotes.
The 50/50 mixture decides it:

* from my ε = 0.1 numbers: 0.5 × 0.101 + 0.5 × 0.0425 = **0.072**;
* from my ε = 0 numbers: 0.5 × 0.185 + 0.5 × 0.0425 = **0.114**.

The data's 0.065–0.070 is the first and not the second. So the row cites the committed split as
agreeing with a figure the split excludes by a factor of about 1.6. D-41's 0.147 agrees with the row
for the same reason it should not be cited as independent support:
`scripts/diagnose_maze_noise.py:78` also plans at `epsilon=0.0`.

Nothing here is a wrong measurement. Both numbers are real; the row does not say which it is, and
the quantity a reader will compare a method against is the demonstrator that produced the training
data. **Required before row 62 reaches the paper:** state ε on the demonstrator row, give 0.075–0.135
as the achievable top at the data's own ε = 0.1 with the ε = 0 figure beside it if it is kept, and
drop or re-word the "committed training split agrees" clause, which supports the ε = 0.1 reading
alone. I would have failed this if the figure were already in a table; it is in a TODO row the paper
has not yet taken, and no committed number depends on it, so the branch merges.

**A second clause of the same row.** It says "no episode starts inside the tolerance". True per
episode — 0 of 100 have every agent inside — but **1 of 200 agent slots does** (minimum start
distance 0.7286 against a tolerance of 1.0), and the column the row is about is the per-agent one,
whose no-op floor is 3 slots of 200. One of the floor's three is an agent that was already home at
`t = 0`. Say per-episode, or give both.

## 3. What reproduced exactly

**Report 051 §6's 200-episode pixel Push-T measurement**, which BUILD had itself walked back from a
4-episode version. At σ = 0, `eval_seed` 12345, 200 episodes, no model:

| plan | block moves | SR | median displacement |
|---|---|---|---|
| continuous reference | **100.0 %** | **0.410** | **0.1191** |
| the same plan quantised to the 5×5 grid | **91.0 %** | **0.340** | **0.0990** |
| uniform random grid plan | 29.5 % (report: 31.0 %, another plan stream) | 0.000 | **0.0000** |

Every figure but the random row's, which is stream-dependent, matches to the last digit, and
0.340 / 0.410 = 0.829 gives §6's 83 %. The exploration point stands: a random plan's reward is flat
on about two thirds of episodes.

**Report 049's two premise findings**, which I had already reproduced on main in report 055: all
three probed configurations draw `vc_gamma = 10.0` and configuration 19 is already at `ema = 0.99`,
so the instruction's pair would have re-run the baseline three times of six; and a CLI
`world_model.vc_gamma=0.1` is overwritten by the sampler, because `load_config` applies the command
line at `run.py:643` and `config_overrides(chosen)` lands on top at 695-696.
`refuse_overrides_the_sampler_owns` is called at line 808 — inside the tuning branch and **outside**
`if not args.phase1_only`, which is where the old guard's blind spot was — and it refuses on the
intersection with `chosen`, so `world_model.decode_online_eta` still passes through.

**ESC-019's two corrections** quote my report 054 figures exactly: [1.16, 6.84] and 4.65 for
`eval_seed` 0's hundred against [1.15, 6.85] and 4.67 for the 5,000; terminal speed 0.154 / 0.442
against 0.151 / 0.438; and 7.23 % becomes "about 7 %" with "34 rows of 5,000" beside it and my
4.17 % on 6 rows recorded as the same claim within sampling noise.

**Report 049 §4's honesty about the shape check.** `test_the_width_check_does_not_catch_a_candidate_prior_of_exactly_the_batch_width`
asserts the gap is open, with a docstring saying that closing it should bring the report up to date.
That is the right shape for a limit that cannot be closed without a ruling, and the question it puts
to ORCHESTRATOR — whether a constant-in-plans `log_prior_fn` is refused outright — is genuinely
above BUILD's line, because a uniform plan prior is legitimate and also constant.

## 4. D-73's masks, checked against each environment's own reward

Not through the branch's tests — against the environments directly, which is the claim ORCHESTRATOR
said it would attack first.

**Pixel Push-T.** `PushTState.observe()` lays out `[x, y, cos θ, sin θ, vx, vy, ω, pusher…]`, nine
floats at one pusher, and `PushT2.log_reward` is `-Σ(block_pose[:2] - goal)²`. Perturbing the source
field of each of the nine slots in turn, the slots that move the reward are **exactly `[0, 1]`** —
the mask. The pushers are appended after the block's seven, so `n_pushers` cannot shift x and y,
which is what the mask's comment claims.

**Maze2D-N, at N = 1, 2, 4 and 8.** `MazeState.flat()` is `[pos, vel]`, width 4N; the mask is
`0 … 2N−1`. Measured at each N: `flat[:2N]` is the position half, moving the positions moves
`log_reward`, and moving the velocities leaves it **exactly** equal, not merely close.

**GRN-500 and GRN-500-2A** return `None`, unmasked, which is right: the reward reads the whole
profile and the target is drawn once per run, so the task is outside ESC-019.

## 5. My own sabotages

Two, both in a second worktree at the same head, both reverted with the tree verified clean.

| sabotage | result |
|---|---|
| `train_tb` pairs goals by `randperm` instead of `goals[rows]` (my own construction, not BUILD's) | **2 failed**: `test_each_step_pairs_a_start_with_the_goal_from_its_own_episode` and `test_a_goal_conditioned_fit_learns_goal_DEPENDENT_behaviour` |
| `episode_goal_vector` transposes a 2-D goal before flattening | **2 failed**: `..._are_flattened_in_observation_order` and `test_the_goal_is_flattened_in_the_order_the_observation_stacks_the_positions` |

The pairing test is the one build report 049 said it would keep if it could keep only one, and it
bites on a different implementation of the same fault than the one it was written against.

## 6. Notes, no fix required

1. **The test that pins §4.1's three columns does not cover the case §4.1 exists for.**
   `test_a_whole_run_writes_a_result_with_full_provenance` is parametrised over `lf_gfn`, `lf_cem`,
   `lf_shoot` — three LF methods — while the reason the call was added is that an **external
   baseline** recorded none of the three. I ran it with the parametrisation pointed at `pldm`: it
   **passes, in 59 s**. So the behaviour is right and the guard is one word wide. Add a baseline to
   the list; the cost is measured.
2. `apply_probe_overrides` records `{"sampled": before}` where `before` falls back to the file
   default for a key no search space owns. On such a key the record would say "sampled" of a value
   nothing sampled. Harmless today (`--probe-override` is refused without a `tune.config_index`, and
   the probe's keys are sampled ones), worth a word in the field name if it is ever used off-grid.

## 7. State

ESC-016's probe (24608084, 24608085) has produced nothing: still PENDING behind ~1,460 jobs. Nothing
in this branch depends on it, and `tab:collapse` filling is what waits for it.

The full suite ran here at `97486ea`: **1,862 passed, 3 skipped, 4 deselected** in 27 m 44 s. The
head then moved to `3835854`, whose whole delta is #43's merge — which I merged myself at
`880768a` — plus `BUDGET.md` §2.1's provenance correction, so no code changed under the suite. The
`docs/DEVIATIONS.md` conflict is resolved correctly: DEV-014 … DEV-018 appear once each and in
number order, and the HTML comment reserving DEV-016 and DEV-017 for a branch that has now merged is
gone, which is right — a stale reservation note is believed by the next reader.

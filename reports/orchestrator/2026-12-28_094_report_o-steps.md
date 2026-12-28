# Report 094 — `o_steps` from the simulator to the loss, for PushT-2

**ORCHESTRATOR, 2026-12-28.** DEV-028's data half. D-85's multi-step term reads
`batch["o_steps"]`, the observations at t = 1 .. T-1, and nothing could produce or deliver them.
This builds that route for PushT-2. **GRN-500's is a smaller change and belongs with its
regeneration**, since `rollout_plan` already takes `record_every` (report 093 §2.1).

## 1. The three properties that make the flag safe to turn on

**The episodes are bit-identical with `--record-steps` on and off.** This is the whole design of the
flag, not a nicety: `PushTState.observe` draws noise, so taking T-1 extra observations from the
episode generator would move the random stream and **every later episode with it** — the corpus
would differ in ways that have nothing to do with the recording. The extra draws come from
`make_rng(data_seed, f"pusht2-{N}-steps", idx)`, derived from the episode's own index, so it is
deterministic and reproduces while being disjoint from `rng`. **Measured, 6 episodes: `o_0`,
`plans`, `o_T`, `goals`, `episode_index` and `is_train` are all bit-identical, and `o_steps` appears
only when asked** — shape (6, 15, 11) = (N, T-1, obs_dim).

**Absent from the batch dict, never present as `None`.** `WorldModel.loss` tests
`"o_steps" not in batch` and raises explanatorily; a key carrying `None` would pass that membership
test and fail several lines later as a `TypeError`, turning a designed refusal into a crash. The
generator does the same: the key is omitted rather than written as a `(0,)`-shaped array, which the
loader's "does this shard carry it" test would read as yes.

**All or nothing across the shards.** A corpus carrying intermediates for some episodes would train
the term on a subset of them, and **which subset would depend on the glob's order**. The loader
raises, naming the shards that have it.

The dataset checks the shape **at construction**, not at the first optimiser step, because a
mis-shaped array broadcasts inside the loss. And `provenance` gains `carries_o_steps`, because
"was this corpus able to feed the multi-step term" is a property of the data a result is read
against, not of the run's config.

## 2. Why the simulator needed changing at all

`envs/pusht.py::rollout` traces **`block_pose` alone** — three numbers — while an observation is
`state.observe(rng, sigma)`: block pose, pusher poses and noise. So that trace is not `o_t` and
`o_steps` cannot be built from it. `rollout_states` / `rollout_discrete_states` return the states
themselves, which is the smallest thing that can be observed later, and the list is `[s_1 … s_T]`,
excluding the start, matching `WorldModel.rollout_states`.

### 2.1 A check whose negative answer had two explanations, and the wrong one was true

I first tested that the start state is excluded by comparing `states[0].block_pose` against
`state.block_pose` and expecting them to differ. **They were equal, and the exclusion still
holds**: on that fixture the first action moves the block by **exactly 0.0**, so the comparison
could not distinguish "the start is in the list" from "the block did not move". The property is
shown by the **count** — T states for a T-step plan — and by `states[0]` equalling
`env.step(state, cont[0])`. The test carries that reasoning, because the next reader will reach for
the pose comparison too.

**VERIFY report 121 then answered the question without the fixture at all, which is the better
instrument and is recorded here because mine was weaker.** Taking the block's xy as one sequence
`[o_0, o_steps..., o_T]`: consecutive moves average **0.0196**; the gap between `o_T` and the last
intermediate is **0.0169**, against **0.2458** under a shuffled control that pairs each `o_T` with
another episode's last intermediate -- **14.5x** -- and the gap between `o_0` and the first
intermediate is **0.0222**. Both end gaps sit at one step's motion, so the slice is right at **both**
ends and the start is excluded. Measured on distances, so neither noise stream enters, and **the
control is what gives 0.0169 a scale**: without it the number is small against nothing.

## 3. Checks

14 tests. Six attempts to break it, each asserted to land: the step noise drawn from the episode
generator (**1**), `o_steps` emitted as an empty array when the flag is off (**1**), `as_dict`
always including the key (**1**), the all-or-nothing check deleted (**1**), the dataset's shape
check dropped (**3**), `rollout_states` including the start state (**2**).

**273 passed** over every test file touching `EndPointBatch`, `load_pusht2_dataset`,
`PushT2EndPointDataset`, `rollout_discrete` or the generator, plus `test_configs.py` — which is in
the neighbourhood deliberately this time, after report 120 showed that choosing files by *what the
objective touches* misses the one pinning the config dict.

## 4. What is still not done

Nothing has been regenerated. The PushT-2 corpus that would feed the term does not exist yet; this
is the route, not the data. Generating it is ~46 CPU-minutes for 6,000 episodes **plus** the
per-step observations, and it must go to its own `--data-root`, never over `data/pusht2`, which is
the corpus every existing PushT-2 record was trained on.

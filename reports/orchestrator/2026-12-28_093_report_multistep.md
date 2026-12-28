# Report 093 — `multistep_eta`: the third recipe change, and the half of it that cannot be built yet

**ORCHESTRATOR, 2026-12-28.** The last of the three changes the requester approved at 01:08 UTC. Default
0.0 and bit-identical there. D-85, DEV-028, `PAPER_TODO` row 84, `tests/test_multistep.py`.

    multistep_eta * (1/(T-1)) sum_{t=1}^{T-1} || z_t - sg[f_target(o_t)] ||^2

## 1. The two choices that keep it from moving anything else

**The sum stops at T-1.** `end_point` already charges t = T, so including it would give the end
point weight `1 + multistep_eta` and `tab:hparams`'s coefficient would stop meaning what it says --
the same class of error as a divisor taken from the wrong width (D-39). The term is strictly
*additional* supervision, never a reweighting of the supervision that exists. The test pins the
**population** by recomputing the reported value both ways and asserting it equals the t = 1..T-1
form **after** asserting the two differ, so a fixture that cannot separate them fails its own check
rather than passing vacuously.

**One rollout, not two.** `rollout_states(z0, plan)` returns (B, T, d) and `rollout` is its last
column -- bit-identical, asserted rather than assumed, the same contract `step` carries inside
`info_nce`. When the term is on, both it and `end_point` read that one pass, so the term cannot
score a trajectory the end-point term did not take. `z_0` is excluded from the states: including it
would charge the encoder for its own output at t = 0.

The targets are `sg[f_target(o_t)]` -- the end-point term's own quantity evaluated earlier -- so the
term trains the predictor and never the target. Asserted on graph membership (`requires_grad`,
`grad_fn`) and at the callee, so a caller that encodes with the online encoder and discards is
caught.

## 2. What is NOT done, and must not be read as done

**No shard carries `o_steps`.** GRN-500 keeps `(o_0, a_0..4, o_5)` and PushT-2 keeps
`o_0/plans/o_T/goals`; both simulators pass *through* the intermediate states, so nothing is lost in
principle and only regeneration recovers them. Required shape: **`(N, T-1, obs_dim)`**, the
observations at t = 1 .. T-1, t = T already being `o_T`.

So the objective **raises** rather than running on end-point data -- by name, and it also refuses a
wrong step count, which would otherwise broadcast one target across every step. A silent fallback
would write a run whose config claims multi-step supervision and whose objective is the published
one, and `results/` cannot tell that from a success. A test asserts that neither corpus's
`EXPECTED_KEYS` promises the key, so the gap is in the suite rather than only in prose.

**Cost of closing it**, neither figure new: PushT-2 ~46 CPU-minutes for 6,000 episodes (measured,
report 082). GRN-500's 413.3 CPU-h were **already spent** on Fir in December, so that arm waits on
the 7 January login window and not on new generation compute -- the same blocker as the γ=0 ten-seed
arm and Main-1's re-run.

### 2.1 What "the simulators pass through the states" is worth, read in the source

The sentence is true of the simulation and **false of the code, in opposite ways on the two tasks**,
so the generator work is not symmetric and the cheaper task is the harder one:

* **GRN-500 can emit them for nothing.** `envs/grn.py::rollout_plan` already takes `record_every`
  and returns a trace of `profile(x)`; at `record_every = MICRO_STEPS` that is one observation per
  plan action, so `o_steps` is `trace[:-1]` and the marginal cost is the arrays, not the
  integration. **The intermediates were discarded for free during the 413.3 CPU-h already spent.**
* **PushT-2 cannot, yet.** `envs/pusht.py::rollout` traces **`block_pose` alone** -- three numbers
  -- while the observation is `state.observe(rng, sigma)`, block pose plus pusher poses plus noise.
  The rollout would have to retain the states. And `observe` draws from the episode generator, so
  recording per-step observations **moves the random stream** and every later episode with it: the
  flag must draw that noise from a generator of its own, or be taken as producing a different
  corpus -- which it does regardless, since the arm requires regeneration.

Recorded here rather than left for whoever writes the generator, because the ~46 CPU-minute figure
prices the *episodes* and not this, and reading it as the whole cost is how an estimate becomes
wrong in our favour.

## 3. Checks

13 tests. Five attempts to break it, each asserted to land: the term also charging t = T (**1**),
the online encoder used for the intermediate targets (**1**), the explicit guard deleted (**1**),
the step-count check dropped (**2**), `rollout_states` including `z0` (**6**).

### 3.1 A sabotage that did not land first time, and what it exposed

Deleting the guard left **13 passed**. The test had matched `pytest.raises(KeyError, match="o_steps")`
-- and `batch["o_steps"]` raises `KeyError('o_steps')` all by itself, so the assertion passed with
the guard gone. **The key's name is not the guard's signature.** What the arm needs is that the
failure be *explanatory*, since the thing being prevented is a quiet fallback, so the match is now
on a phrase only the guard contains and the sabotage lands at 1 failed. **An exception type plus the
name of the thing that is missing is the assertion a language built for you anyway.**


## 4. VERIFY report 120's required fix: the arm was unreachable from every entry point

**`multistep_eta` was declared in no config file.** `tests/test_configs.py` is 102 passed on main
and **26 failed** on `d821808`, once per method file in each of its two declaration tests -- and the
consequence is larger than a red test: `apply_override` refuses a key no config declares, so the arm
could not be reached by YAML **or** by `--probe-override`. **F-16's shape with the override route
additionally closed.** Fixed by declaring `multistep_eta: 0.0` beside `decode_rollout_eta` in all
thirteen method YAMLs, same idiom, D-85 named -- not `KNOWN_UNDECLARED`, which is for
construction-time fields while this one is read in `loss`.

Measured after the fix rather than asserted: `apply_override(cfg, "world_model.multistep_eta=0.5")`
now returns 0.5, and the negative control still holds -- a misspelling is refused. 115 passed over
`test_configs.py` and `test_multistep.py`.

**Why my own suite missed it is #78 again**, and the diagnosis is VERIFY's: the neighbourhood was
chosen by *what the objective touches*, and the file that reds is the one pinning the **config
dict**, which the objective does not touch. `test_multistep.py` alone is 13 passed.

### 4.1 The same question asked of the sibling branch, which is the cheap half of this

`encoder_frozen` (#107) could have carried the identical fault, so it was checked rather than
assumed: `tests/test_configs.py` is **102 passed** on `orch/093`. The two differ for a reason worth
keeping -- **`encoder_frozen` is read in `__init__` and `multistep_eta` in `loss`**, and the
declaration test is about the fields the objective reads. A fault found in one branch is a query to
run against every branch open at the time.

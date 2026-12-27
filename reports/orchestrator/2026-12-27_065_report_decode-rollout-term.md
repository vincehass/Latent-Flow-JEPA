---
kind: report
number: 065
date: 2026-12-27
agent: orchestrator
item: "D-71 — ESC-016's fourth lever, activated on Vincent's card"
branch: orch/065-decode-rollout-term
---

## 1. Why this exists now

Vincent answered the ESC-016 card at 01:18 UTC with option A, "Try the fourth lever, then decide".
Three levers have missed D-53's floor: the original sweep at decoder R² 0.2800 (report 032), the
`vc_gamma` grid at 0.2781 (076, where weakening the term proved monotonically worse and 10.0 came
out the optimum of its own grid), and the EMA grid at 0.2894 (078, a real lever at +0.1189 and still
short). D-64's gated online decoder reached 0.4374 (report 041) and is the closest, and report 041's
exact least-squares ceiling on that latent is **0.4942** — already under the 0.5 floor, so more of
that term cannot clear it.

The fourth lever is D-71, pre-specified in instruction 034 §2 on 18 December, **before any of the
three missed**. It was not implemented: nothing in `latentflow/` or `configs/` mentioned
`decode_rollout_eta` until this branch. That makes it a code-only item, so it is written here rather
than queued for BUILD, and the probe can start on the next paste instead of waiting for one.

## 2. The term

```
decode_rollout_eta * E|| D rollout(f(o_0), a) - x_T ||^2        # default 0.0
```

Same decoder `D` as both existing decoder terms, no new parameters, so `val_decoder_r2` keeps
measuring the same read-out on the same target and the floor's numbers stay comparable with reports
032, 035, 041, 076 and 078.

**What distinguishes it from D-64's term is the argument, and that is the whole point.**
`decode_online_eta` decodes `f(o_T)`, an encoding of the **real** end observation. This decodes
`rollout(f(o_0), a)`, the **predicted** latent. The planner's reward is
`R̂ = exp(−‖D ẑ_T − x*‖²)` over exactly that composition, and no pre-registered term trains it: the
end-point term matches the prediction to the target **in latent space**, and both decoder terms read
out the real `o_T`. The measured gap is the evidence — decoder R² reaching 0.2894, and 0.4374 with
D-64's term, against **rollout R² of 0.0584 to 0.1456** — and D-53 fails on the rollout limb in every
configuration ever run.

`z_T_hat` is **reused** from the end-point term rather than rolled out again. One rollout, so this
term's gradient and the end-point term's reach the encoder and predictor through the same graph.
Decoding a re-rolled latent gives the same number and a different gradient, which is why the tests
below record the call at the callee rather than checking the loss.

## 3. The decision rule, fixed before the runs

DEV-021 states it, and **it stands there in its corrected form after VERIFY's required fix** — what
I first wrote was weaker than the floor it claimed to restate, in the one place that matters.

I named two conditions and called them "both limbs of D-53". **There are four**, and the two I
dropped are the rank floors — the conditions that catch representation collapse, which is the whole
subject of this escalation. D-53(b) reads *effective rank of `z_T` ≥ 0.1·d (≥ 13) **and** decoder
R² ≥ 0.5*; **D-56** adds `val_target_effective_rank` ≥ 0.1·d on the EMA target; and **rollout
R² ≥ 0.3 is not D-53's at all**, it is D-70's reading through instruction 022 §5.1. So my pair
substituted one limb for another and lost two.

Not a formality. Over the **30 records at tuning seeds 107, 116 and 119 — the three configurations
this probe runs on** — `val_effective_rank` is **below 13 in 18**, with 1.04, 1.05, 1.10, 1.14 and
1.44 among the lowest against a 13-of-128 floor, and the target rank is below floor in **8 of 30**.
Over every `method=world_model` record in the repository it is **35 of 49** and **23 of 49**. A
configuration reaching decoder 0.5 and rollout 0.3 **on a rank-1.04 latent** passed the rule as
written and fails D-53(b) and D-56. `tab:collapse` is built on the rank limbs.

**The first version of that sentence had no population and I am recording why, because it is a third
fault and not a typo** (VERIFY's second fix here). It said "33 probe records carrying a `vc_gamma`",
a set selected on **a field's presence in a config** — which swept in `lf_cem` and `lf_gfn` records
and corresponds to nothing a reader would reconstruct; VERIFY tried three plausible populations and
got 49, 30 and 29, none of them 33. **A config declaring a field is not a statement about what the
runs varied**, which is cycle 37's fault exactly, and the reason it went unchecked is that the
figure came out *favourable to my own argument* — 22 of 33 understates the 35 of 49 it was standing
in for. **A number that supports the point you are making is the one you stop auditing**, and an
unstated denominator is where that stops being visible to anyone else.

**Second, same family: the example did not instantiate its own rule.** I cited report 041's 0.4374 as
"clearing the decoder limb alone". **It cleared no limb** — D-65 says of that grid "it clears
neither", 0.4374 against 0.5 and 0.1456 against 0.3. Withdrawn; instruction 022 §5.1 carries the
ruling on its own.

**The shape, and it points the opposite way to §5's:** there a test standing where an old mistake
happened caught me for free. Here I restated a floor from memory of its *purpose* rather than from
the rows that rule it, and the restatement came out easier in exactly the direction my own probe
benefits from — with nothing standing where that mistake would land, because a rule written into a
register is not executed by anything. **A floor is quoted from the register that owns it, limb by
limb, with each limb's row named.** That is `PROTOCOL.md` item 18 applied to a conjunction, and item
14 is the reason: the document citing a floor is not the document ruling it.

Written here rather than after the results because the three previous levers taught the lesson
twice: a criterion chosen once the numbers are in is selection, and the one place post-hoc axis
choice is harmless is against an **absolute** floor, which is VERIFY's reason from instruction 047
and better than the one I gave at the time. **Writing the rule early is necessary and was not
sufficient — an early rule quoted wrongly is an early rule that has been loosened, and the loosening
is harder to see than a late one because the timestamp vouches for it.**

## 4. Checks

`tests/test_decode_rollout.py`, 9 tests. **236 passed** on the loss neighbourhood
(`test_decode_rollout + test_decode_online + test_vc_gamma_zero + test_world_model + test_baselines +
test_dino_wm + test_data_and_wm_training + test_configs`) in 3:00.

Sabotages, each shaped like a plausible next edit rather than a plain break:

| | edit | result |
|---|---|---|
| S1 | the term removed outright | **5 failed** |
| S2 | rolled out again instead of reusing `z_T_hat` (same loss, different graph) | 1 failed |
| S3 | the rollout detached before decoding | 2 failed |
| S4 | `f(o_T)` decoded instead of the rollout, i.e. D-64's term renamed | 3 failed |
| S5 | the guard reading `decode_online_eta` | **6 failed** |
| S6 | computed unconditionally, added conditionally | 1 failed |
| S7 | the default flipped to 1.0 | 1 failed |

Restored: 9 passed.

The positive-control discipline from VERIFY's fix on #75 is carried in: every absence assertion is
paired with a presence assertion at a nonzero weight and the pairing is asserted, so a spy that
stops reaching its call site says so instead of reporting a pass. One absence claim is **weaker than
it looks and is written as what it is**: at `eta = 0` a gradient still reaches the rollout, because
the end-point term puts it there, so the test compares the two gradients rather than asserting an
absence it cannot show.

## 5. The test that was already there, and it would have cost a night

`tests/test_configs.py::test_every_coefficient_the_objective_reads_is_declared_in_the_config` went
**red on all eleven method files** the moment the field existed, before I had thought about YAML at
all. Its docstring says why it exists: this is exactly how D-64's `decode_online_eta` "reached LUMI
as six jobs that each died in eleven seconds" (report 044), because a coefficient can be a
`WorldModelConfig` field, reach `world_model_kwargs`, reach the cache key and change the loss, and
still be unaddressable from the command line. Every test that constructs the config directly passes;
only a real run fails, at argument-parsing time, before anything is logged.

I would have written the field, the term, the tests and the report, handed BUILD a probe command,
and watched six jobs die. **The test caught it in 27 seconds.** `decode_rollout_eta: 0.0` is now
declared in all eleven files and `test_configs.py` is **74 passed**.

Worth recording as the general form: the useful regression test is the one standing where the
**previous** mistake happened, and it does not need to be about the thing you are building. This one
is about a class of mistake, and the class recurred on its next member.

## 6. The CI failure, which was mine and is the same lesson as #70's

CI went red on `tests/test_task_dims.py`, two tests, both on the same assertion:
`GRN500_KWARGS` **pins the literal `world_model_kwargs` dict** and a new field changes it.

**I picked the suite selection by what the loss function touches and missed the file that pins the
configuration dict** — which is exactly report 057's lesson, *choose neighbours by what the diff
touches, including the tests of the files it touches*, and I had written that sentence myself. This
time I enumerated instead of guessing: every test naming a loss coefficient, and every test that
reads a method config or builds a `WorldModelConfig` — 17 and 32 files. **One pinned the dict.**

**Whether moving the pin is safe, which is the part worth checking rather than just making green.**
The test's docstring says the dict *is* the world-model cache key, and that moving it means "every
cached model misses, every `wm_cache.hit` in a committed record becomes unreproducible". Read
literally that forbids this change. It does not, and the reason is in the key itself:
`world_model_spec` puts **`git_state_at_import()`** in the spec (`wm_cache.py:95`), so **every commit
already invalidates the whole cache**, and a committed record is replayed by checking out the sha it
names — at which `decode_rollout_eta` does not exist. The exposure the docstring guards is a dict
that moves **at the same commit**: a refactor advertised as behaviour-neutral that silently changes
the key. A deliberate field, added with a commit and gated off by default, is a cache miss on work
not yet done, which `wm_cache.py`'s own header calls a cost in time and never in correctness.

So the pin's job is to make such an addition **declare itself by failing**, which it did. The
docstring now says that, names both deliberate movements (`decode_online_eta` under D-64 and this one
under D-71), and asks for the decision to be named in the same commit as the field.

**One test added rather than only repaired.** `tests/test_probe_overrides.py` proves
`world_model.decode_online_eta` survives the override guard, and §7's six runs are
`world_model.decode_rollout_eta=1.0` and `=10.0` — **a guard is not known to cover a key it has never
been given** (item 16). The new case asserts both values reach `cfg` and neither appears in the
sampled configuration. Without it, the probe's launch command rests on a sibling.

Re-run after the fix: **134 passed** on `test_task_dims + test_probe_overrides + test_ceiling_split +
test_configs + test_decode_rollout`; **277 passed, 6 skipped** on the cache, inheritance, tuning,
selection and table group; **194 passed** on the model and baseline group.

## 7. Registers

`docs/DEVIATIONS.md` gains **DEV-021**, approved by me on the card's warrant for the **probe only**,
with §3's rule in it. `docs/DECISIONS.md` **D-71** moves from conditional to activated, keeping its
original conditional wording in place beneath rather than overwriting it, because instruction 034 and
reports 041 and 063 cite it. DECISIONS 81 rows / 0 malformed, `PAPER_TODO` 78 / 0, counted by
splitting on unescaped pipes only.

## 8. What BUILD does next

Six runs: configurations 7, 16, 19 (seeds 107, 116, 119) × `decode_rollout_eta ∈ {1, 10}`, full
budget, on top of the incumbent `vc_gamma = 10.0` and the EMA each configuration already carries.
At GRN-500's measured 23.628 s per 1,000 steps that is 7.88 M1-minutes a run, **≈ 48 minutes** plus
overhead. The η = 0 control needs no new run: the existing records at those three configurations are
it.

## 9. Escalations

None. ESC-016 stays open until the probe is read.

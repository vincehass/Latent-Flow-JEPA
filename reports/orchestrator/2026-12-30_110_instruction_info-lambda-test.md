# Instruction 110 — the `info_lambda` test, nine runs on GRN-500

_Requested by **the requester** · 2026-12-30_

The design and the pass rule for this arm were merged in PR 139, before the arm existed, which is
what D-89 requires. They are in `docs/analysis/2026-12-30-shared-component-and-the-info-lambda-test.md`
Read that file first; this one says only how the nine runs are launched and what to report.
**It does change one paragraph of that design, in the same branch and not silently** — §2 below says
which and why — and it changes **nothing** about the pass rule, which D-89 is the rule for.

## 0. Queue position, and who decided it

This goes **ahead of instruction 109's PushT-2 baseline runs** and behind anything already running,
instruction 108's ranking measurement included. That order is the coordinator's call on the grounds
that the requester's own message makes finding the cause of the collapse the priority and 1.2 hours
barely moves the baselines; it is not a new answer from them, and they may reverse it. **Do not
interrupt a run to start this.** It is deliberately not folded into 109's paste, because one failure
should not block twelve PushT-2 runs and nine GRN-500 ones at once.

## 1. The nine runs

Three `info_lambda` values at each of three tuned configurations, every other field held at that
configuration's own value.

| configuration | seed | `info_lambda` values |
|---|---|---|
| 7 | 107 | 0.001, 0.01, 1.0 |
| 16 | 116 | 0.001, 0.01, 1.0 |
| 19 | 119 | 0.001, 0.01, 1.0 |

```
scripts/run.py --experiment i110_info_lambda/lambda<X> --task grn500 --method world_model \
  --seed <S> --phase1-only --wm-steps 20000 \
  tune.config_index=<J> protocol.tuning_budget_fraction=1.0 \
  --probe-override world_model.info_lambda=<X>
```

with `(J, S)` one of `(7, 107)`, `(16, 116)`, `(19, 119)` and `X` one of `0.001`, `0.01`, `1.0`.

**`--probe-override`, not a plain override.** `world_model.info_lambda` is a key the sampler owns —
the search space in `configs/methods/world_model.yaml` holds `[0.001, 0.01, 0.1, 1.0]` — and
`refuse_overrides_the_sampler_owns` exists because a plain override of such a key is accepted,
trained at the sampled value, and written into a directory named for the value that was asked for.
The probe route records what it changed in `extra.tune.probe_overrides`, which is the provenance this
arm needs.

**`protocol.tuning_budget_fraction=1.0` is not optional.** Without it the run trains 10,000 steps and
`config.train.steps` still reads 20000. That is F-17, and it is the fault this arm was corrected for
before it was written.

**All three values are overridden in every cell, including where the configuration already carries
one of them.** No cell is the unmodified configuration, so none is privileged and all nine carry a
`probe_overrides` entry.

## 2. Why this is not "one configuration across three run seeds", which is the better design

That is what the design document asked for and it cannot run on this machine, which was found by
reading the runner rather than by trying it.

- `scripts/run.py:944` refuses `tune.config_index=J` at any seed other than `tuning_seed(J)`, i.e.
  100 + J, so inside the tuning path a configuration and a run seed cannot be varied independently.
- Outside the tuning path, `scripts/run.py:918` sets `data_seed = args.seed` — "a final run's data and
  graph are its own seed's" — and `load_grn_dataset` and `graph_spec` both take that seed. A final run
  at seed 3 therefore wants GRN-500 `seed_3`'s shards and graph, and **only `seed_100` is on the
  Mac.** A final run on this machine can only be seed 100, which is one seed, not three.

So the three tuned configurations are the only way this project varies seeds on GRN-500 at all, which
is why stage A did it that way too. **The consequence for what may be claimed, which belongs in the
report and not only here: the pairing is WITHIN a configuration.** Each configuration gives one
paired triple with everything but `info_lambda` held fixed, and the three triples differ from each
other in `info_sigma`, `decoder_weight_eta` and `ema` as well as in seed — four fields, counting
`info_lambda` itself. **Fifteen of the nineteen keys in `config.world_model` of
`results/i106_rollout_40k/decode_rollout_eta0.0/GRN-500/world_model/seed_{107,116,119}.json` are
identical across all three**, `vc_gamma: 10.0` and `partition` among them, and the four that differ
are `decoder_weight_eta`, `ema`, `info_lambda` and `info_sigma`. The path is part of the count: those
three records each carry 19 keys there, and a count over `configs/methods/world_model.yaml`, whose
search space holds five, is a different number.

**And the nine runs sit beside no existing record.** Stage A's three controls carry `info_lambda`
0.1, 0.01 and 0.1 — the quantity under test is *assigned by the seed* in that population — so there
is no "stage A control configuration" to compare against, and no sentence may present these nine as
an extension of those twelve.

## 3. Check before launching, rather than asserting

The twenty-four stage A and B records all carry `tune.data_seed: 100`, `graph_cache.spec.seed: 100`
and the train fingerprint `75fd761ce1dc` over 20 shards, so stage B added no corpus. What is actually
on that disk cannot be seen from here. **Confirm `seed_100`'s shards are present and report the
fingerprint the first run prints.** If it is not `75fd761ce1dc`, stop and say so before the other
eight.

## 4. What to report

Per run: the measured wall, `extra.tune.probe_overrides`, and **the last `step` in
`wm_history_tail`**, which must read 19999. That last item is the only evidence in the record that
20,000 steps ran: a record with no `tune` block satisfies `full_budget_violations` by construction and
a clean budget limb on it has measured nothing.

Then, for each configuration, the paired differences in `val_target_var_fraction` between
`info_lambda` 1.0 and 0.001, and beside them `val_decoder_r2_rollout`, `val_decoder_r2`,
`val_effective_rank` and `val_centered_effective_rank`. **Differences, never ratios:**
`val_target_var_fraction` reaches 4e-5 in this corpus.

`val_target_var_fraction` and `val_centered_effective_rank` exist only from `a84a89a`, so these are
the first records in the project to carry them. If a run writes no such key, stop: the branch is
behind main and the arm's primary quantity is missing.

## 5. Cost

Nine runs at 20,000 steps. The six 20,000-step runs behind stage A measured 466.9, 496.8, 519.2,
520.9, 522.3 and 528.6 s, median 520.1, and the evaluation count is pinned at ten at any budget, so
**nine runs is 1.17 to 1.32 Mac-hours**. Report the measured wall; if it lands outside that, say which
component moved rather than quoting a ratio.

No cache hit is expected: `TRAIN_KEY_FIELDS` carries `steps`, and these are 20,000-step runs where
stage A's are 40,000.

## 6. What the result may say

Exactly what the merged design says and no more. The claim a pass licenses is about our objective at
matched budget on GRN-500 at data seed 100; it says nothing about the planner, nothing about PushT-2,
and nothing about whether removing the term helps. A null is a result and retires a candidate
explanation for the rank column's seed instability.

One reading is available to the result in advance and must stay available: these runs are at 20,000
steps and the twenty records the hypothesis came from ran at 10,000, so a disagreement between the two
can be the budget rather than the term.

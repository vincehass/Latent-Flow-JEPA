---
report: 097
author: ORCHESTRATOR
date: 2026-12-28
item: M2.2
branch: orch/098-tune-path-and-frozen-reach
---

# Report 097 — the frozen arm could not be run, and a record path that confirms itself

Two small things, both found by somebody else, both of the kind that leave no trace when they are
wrong.

## 1. `encoder_frozen` was unreachable from every entry point

VERIFY report 120 found that `multistep_eta` was declared in no config file, so D-85's arm could not
be run from YAML or from `--probe-override`. I fixed that flag and did not ask the same question of
its sibling. **The answer is that `encoder_frozen` had the identical fault and shipped with it in
#107, merged.** Measured rather than read:

```
world_model.encoder_frozen -> REFUSED: KeyError "override 'world_model.encoder_frozen' names a key
                              no config file declares."
world_model.multistep_eta  -> 0.5
```

`apply_override` refuses an undeclared key **by design**, so that a misspelling cannot quietly
create a setting (`world_model.encoder_frozn` is refused in the same words today). The consequence
is that a dataclass default is not a way to run anything: until this change the arm could be reached
only by editing source, and **no `selected.json`, no `tab:hparams` cell and no record could ever have
named it.** D-84 is a ruling about an arm that did not exist at any address.

Declared `false` in **all thirteen** method configs, beside `decode_rollout_eta`, and pinned in
`GRN500_KWARGS`, which is the second file that pins the config dict and the file #108 went red on.

**The reachability test asserts the PAIR, not the flag.** D-84 refuses `encoder_frozen` at a
non-zero `vc_gamma`, and `vc_gamma` defaults to 1.0, so `--probe-override
world_model.encoder_frozen=true` alone is *correctly* an error. A test that checked the single
override would have passed on a flag that still cannot be used for anything; it checks that the
override arrives as a real `bool` and that the pair builds a model whose encoder is frozen.

Three sabotages land: removing the declaration from one config **4 failed**, shipping it on **4**,
leaving `GRN500_KWARGS` unchanged **2**. 49 passed clean on the two files, **582 passed** over every
test file that mentions the config dict or the method configs, selected by grep rather than by
memory — which is the practice VERIFY report 121 corrected its own report 120 to state.

### 1.1 The cost I expected to have to price, and do not

Adding a key to the `world_model` block changes `world_model_spec`, so I went to measure how many
cached phase-1 checkpoints it orphans — a real cost in a four-day window. It orphans none, because
the key already contains `git_state_at_import()`: **any commit invalidates the whole cache**, and
`wm_cache.py` says so in a comment ("a campaign that spans two commits retrains, which is the right
answer: different code is a different model"). So the config-key change is subsumed by a change the
merge makes anyway, and the same is true of #108. Stated because the objection is the obvious one
and the answer is not guessable from the diff.

## 2. A record path that is confirmed by its own siblings

BUILD found that instruction 090 §1 wrote the probe's provenance as `tune.probe_overrides` and
`tune.data_seed`, and reported an empty dict from that address. The data is exactly as the
instruction describes. The address is not: a record carries **two** dicts here, and

```
config.tune  = {"config_index": 7, "data_seed": 100}
extra.tune   = 15 keys, including probe_overrides
```

so `data_seed` and `config_index` resolve under **either** path while `probe_overrides` resolves
under only one. A reader in the wrong dict is told *the probe recorded nothing it changed* — a
finding — rather than *this path is wrong*.

This is the container form of the `sr_2_pusher` lesson, and the harder one to see: there the name did
not exist anywhere, so nothing resolved; here the shared keys resolve normally and only the
distinguishing key is missing. **`PROTOCOL.md` item 23**, with the same free positive control the
PushT-2 note identified — a sibling resolving while its neighbour returns nothing is the cheapest
evidence that the container, not the measurement, is what is absent.

Corrected **in instruction 090 itself**, with the two dicts quoted, since that is the document BUILD
opens.

## 3. What this does not claim

Neither item moves a number, and no record changes meaning. The frozen arm still has **no run**: it
is now possible to order one, which it was not. Seed 107's γ=0 record (BUILD, 04:19 UTC) supports
§1.1 of instruction 090 at the first of three seeds — `val_decoder_r2` **+0.0065**, the lowest of the
four corners, `val_effective_rank` **1.0261** — and one seed of three is not a verdict; the rollout
read-out had no prediction attached and is not being read post hoc.

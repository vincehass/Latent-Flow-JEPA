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

## 4. Added on VERIFY report 123 2 — the test that would have caught both flags

The tests that exist walk the call closure of `WorldModel.loss`, so a field `loss` never touches is
invisible to them, and `encoder_frozen` is read in `__init__` alone. **A scope narrower than the
question is the fault those tests were themselves written about, one level up.**

`test_every_dataclass_field_is_declared_or_carries_a_reason` walks `__dataclass_fields__` instead:
**29 fields, 17 declared in the merged config, 12 not.** The twelve are not one gap, and
`UNDECLARED_BY_DESIGN` is a map rather than a list so each has to say which of three things it is:

| group | fields | status |
|---|---|---|
| the task's own dimensions, from `task_dims` | `obs_dim`, `action_sizes`, `horizon`, `measure_dim` | correct, must stay |
| declared one level down | `predictor_layers`, `predictor_width` | **settable** as `world_model.predictor.{layers,width}`, checked |
| architecture widths | `encoder`, `encoder_layers`, `encoder_width`, `action_embed_dim`, `info_critic_width`, `variance_head_width` | **genuinely unreachable** |

**The third group is a finding and is recorded rather than closed.** Six architecture widths can be
set from no config file and no override, so every run ever recorded used their dataclass defaults —
**a `tab:hparams` or `app:impl` figure for any of them is quoting a Python default, not a
configuration.** Declaring them would change nothing a run does and nothing in the project needs to
vary them; what the exemption buys is that the next person wanting to sweep an encoder width finds
out here instead of from a silent refusal.

Group 2 has its own test, because *"it is declared somewhere else"* is exactly what a wrong
exemption says, and it is the one claim in that map that can be checked rather than asserted.

### 4.1 The docstring that said this was already handled

`tests/test_configs.py` claimed the construction-time case was *"on `KNOWN_UNDECLARED` by name"*.
False twice: `KNOWN_UNDECLARED` is the empty frozenset six lines above it, and its example
`predictor_norm` has been declared in every method file since report 076. **And it implied the gap
was covered when `encoder_frozen` — read in `__init__` alone — was the uncovered case.** Rewritten to
say what is not covered and to point at the new test. This was on the standing list VERIFY has been
carrying since #85; it is here because this is the first branch to touch that file.

### 4.2 Two sabotages that did not land, and both were the sabotage's fault

Adding a field to the dataclass left **104 passed**, and removing the nested `predictor` block left
**104 passed** — both read as the test being blind. Neither edit had applied: the first anchored on
`multistep_eta`, which is on #108 and not on this branch, and the second on a block-style mapping
where the file has a one-line flow mapping. With the anchors asserted, both land at **1 failed**.
**A sabotage that silently edits nothing reports the test as broken, which is the same false
negative the sabotage exists to rule out** — assert the edit, not just the result.

## 5. Also on this branch, from VERIFY report 122 and 124

- **DEV-029 contradicted itself inside one entry.** Its closing line read "tuned over no
  configurations at all", which is the claim limb (b) three lines above exists to overturn: it slid
  from *no search space* to *no configurations*, and only the first is true. Replaced with VERIFY's
  wording. **An entry that contradicts itself is the register's worst case, because either reading is
  citable in good faith**, and the slip came from compressing a two-part correction into one line.
- **The `success_rate_noop` correction had reached no register** — three reports and zero entries.
  Now a DEV-029 clause: PushT-2 has no floor a method can fail, the one that would is the uniform
  random plan, and `tab:twoagent`'s PushT-2 group may not describe the no-op as a baseline a method
  cleared.

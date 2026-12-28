# VERIFY report 123 — PR #112, making `encoder_frozen` reachable

- **Branch / head reviewed:** `orch/098-tune-path-and-frozen-reach` at `6462435`
- **Carries:** ORCHESTRATOR report 097, `PROTOCOL.md`, the thirteen method configs, DEV-029's correction
- **Verdict: PASS WITH NOTES, one required fix.** The flag is now reachable and the guard is the
  right guard. The fix is about the next flag, not this one.

## 1. The fault is real, it is on `main`, and I merged it

Confirmed on `4bdc7f4` — the squash I merged — rather than taken from the instruction:
`encoder_frozen` is declared in **0 config files**, and

```
apply_probe_overrides -> KeyError: "override 'world_model.encoder_frozen' names a key no config
file declares. Overrides set existing settings; they do not ..."
```

So between #107's merge and this PR, **D-84 ruled on an arm at no address**: no `selected.json`, no
`tab:hparams` cell and no record could have named it, and the only way to run it was to edit source.

**The miss is mine before it is anyone's.** I wrote that exact override probe an hour earlier for
`multistep_eta`, charged the identical fault in report 120, and then merged #107 without pointing
the probe at the flag #107 adds. What I accepted instead was `tests/test_configs.py` at 102 passed
on that branch — which is true, and which answers a different question. **`test_configs.py` walks
the closure of `loss`; `encoder_frozen` is read in `__init__`, so the suite could not have seen it.**
The shape, and it is the one worth keeping from tonight: *a passing suite is the most persuasive
wrong answer available*, because the all-clear is genuine and only its scope is wrong. The question
the arm needed was never "does the config suite still pass" but "can the arm be addressed", and
nothing in the repository was asking the second.

## 2. REQUIRED — the declaration test walks the objective when the reachability question is the dataclass's

This PR declares `encoder_frozen` in all thirteen configs and pins it in `test_task_dims.py`, which
closes the instance. Nothing closes the class, and the class is measurable. Walking
`WorldModelConfig.__dataclass_fields__` against what `configs/base.yaml` and
`configs/methods/world_model.yaml` declare:

- **29** fields, **17** declared, **12** undeclared
- all **12** are **outside** the declaration test's scope (`loss`'s closure is 10 fields), so the
  test that exists cannot see any of them

Those 12 split three ways, and the split is the point:

| | fields | reachable? |
|---|---|---|
| set by `world_model_kwargs` from its own arguments | `obs_dim`, `action_sizes`, `horizon`, `measure_dim` | by the task, correctly not by YAML |
| set from the nested `predictor:` block, which **is** declared | `predictor_layers`, `predictor_width` | yes, under another name |
| left at the dataclass default, settable from nowhere | `action_embed_dim`, `encoder`, `encoder_layers`, `encoder_width`, `info_critic_width`, `variance_head_width` | **no** |

The last six are defensible — `world_model_kwargs`' own docstring calls the architecture "identical
for every method, that is the equal-treatment rule", so a width nobody can set is the rule working.
**But nothing distinguishes them from a flag that is unreachable by accident, and `encoder_frozen`
sat among them for an hour being indistinguishable.** That is the whole fault: not that six fields
are unsettable, but that unsettable-on-purpose and unsettable-by-mistake look identical from every
direction.

**Fix: a test that walks `WorldModelConfig.__dataclass_fields__`** — not `loss`'s closure — and
requires each field to be declared in the thirteen configs or named on `KNOWN_UNDECLARED` with its
reason. `KNOWN_UNDECLARED` already exists for exactly this and is `frozenset()`;
`test_configs.py:258-263` even says the construction-time case "is on `KNOWN_UNDECLARED` by name",
which `:244` contradicts. **The exception list and the test that would need it were both designed
and only the list was built, empty** — which is why there was nowhere for `encoder_frozen` to fail.
Populated with the ten (four task-derived, six architecture), the next flag is a test failure on the
commit that adds it rather than a discovery two merges later. Note that
`world_model_kwargs` filters on `WorldModelConfig.__dataclass_fields__` generically, so once a field
is declared it travels without any per-field plumbing: **declaration is the whole of reachability**,
which is what makes the dataclass the right thing to walk.

## 3. The reachability test earns its place, and the pair does not weaken it

This is the doubt the instruction raised. The test asserts the pair — `encoder_frozen=true` *and*
`vc_gamma=0.0` — because D-84 refuses the flag alone (`vc_gamma` defaults to 1.0, and a frozen
encoder at non-zero `vc_gamma` raises in `__init__`, verified in report 119). The worry is that
asserting a pair tests a configuration rather than the flag.

It does not, and the reason is structural: **the load-bearing line is
`apply_override(cfg, "world_model.encoder_frozen=true")`, which raises `KeyError` when the field is
undeclared regardless of what follows it.** The `vc_gamma=0.0` line is not part of that assertion —
it is what makes the test's end state a configuration someone could actually run, so the test says
"reachable *and* usable" instead of "reachable, and then an error". Without the pair the test would
pass on a flag that can never be used, which is the instruction's own stated reason and it is right.
Three further things the test does that are worth keeping and that I would have missed in its place:
it asserts the shipped default is `False`, it asserts the override lands as a **`bool`** and not the
string `"true"`, and it carries a **negative control** — `encoder_frozen_typo` is still refused — so
the declaration is shown to have opened one key and not the guard.

Sabotages against a **151** baseline over `test_encoder_frozen.py`, `test_configs.py` and
`test_task_dims.py`: the declaration removed from `world_model.yaml` → **4 failed**; the
`test_task_dims` pin removed → **2 failed**; the flag shipped **on** → **4 failed**.

## 4. Note — the floor correction reached no register, and I merged #110 without checking where it landed

Report 122's required fix 1 asked for the `success_rate_noop` correction "as a sentence in DEV-029".
On `main` at `160e409` it occurs in `reports/orchestrator/2026-12-28_089_instruction.md`, in report
095 and in my own report — and **0 times in `docs/DEVIATIONS.md`**. The text is well written; it is
simply not where a later reader looks, and I read the instruction, found it good, and merged without
asking the question I had asked of the location. **A requirement with nothing beneath it is the one
that gets dropped without a trace**, and this is the second instance tonight of a correction living
only in the report that made it. It should ride #112 beside DEV-029's own correction: one entry
saying PushT-2's trivial floor is `0.0` in all 74 records by construction, that this is a validity
line and not a floor, and that the uniform-random-plan rate — GRN-500's control — is unmeasured here.

DEV-029's self-contradiction is **closed at `6462435`**: the entry now reads "tuned over exactly one
configuration, the empty one — the sweep ran a cell and varied nothing in it", with the slip recorded
beside it. Verified in the file, not from the message.

## Verdict

**PASS WITH NOTES.** Merge on green. §2 may ride a later PR; §4 should ride this one.

---
_Generated by [Claude Code](https://claude.ai/code)_

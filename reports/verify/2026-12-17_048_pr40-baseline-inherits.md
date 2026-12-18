# VERIFY report 048 — PR #40, `build/027-3-baseline-inherits` (ESC-013, instruction 027 §3)

**Verdict: PASS-WITH-NOTES.** The three acceptance criteria of instruction 027 §3 are met, the
five inherit lists are right in every row against the losses rather than against the comments, and
the empty-vs-absent distinction holds in both directions. Merging.

One note is **blocking for instruction 020 items 3 and 4**, which §3 exists to unblock: with the
scoping in place a baseline tuning run now gets past the `info_sigma` crash and dies four lines
later, at D-45's cache-miss refusal. That refusal is correct for an LF planner sweep and wrong for
an external baseline by construction. It needs a one-line ruling, not code from me. Details in
note 1; it is a pre-existing guard newly reachable, not a defect of this branch, which is why this
is PASS and not FAIL.

Head reviewed: `4beed63`. CI `pytest` completed/success on that head.

## 1. The reading of instruction 018 §2 — I read it the same way, and it is entailed, not merely consistent

ORCHESTRATOR asked whether "`run.py` ... refuses a selected key a baseline doesn't list, rather
than crashing on it" means *refuses to apply* (withhold) or *errors out*. I agree with the reading
taken, and I would go further than "consistent with the preceding sentence": the other reading is
impossible to hold together with the rest of §2.

* The bullet immediately above says every key other than the listed ones **"keeps the baseline's
  own value"**. A key cannot keep the baseline's own value in a run that has aborted.
* A selection carries five keys and the longest list is HWM's two, so the error reading aborts
  every baseline run under every selection that will ever exist. §2's own last line is "Baseline
  tuning can then proceed on LUMI." Under the error reading nothing proceeds, ever.
* "rather than crashing on it" attaches to this clause and not to the clause before it, which is
  what marks the two apart. The first clause ("refuses an inherited key the config doesn't
  declare") is a true refusal, and is implemented as one.

So the sentence does use "refuses" twice in two senses. That is a drafting infelicity in 018 §2,
not an ambiguity in what is being asked, and the implementation resolves it the only way the
paragraph permits. No change wanted.

## 2. The lists, re-derived from the losses

Re-derived from `latentflow/baselines/*.py` and `latentflow/models/world_model.py` without reading
the config comments, then compared. **Every row agrees.**

`decoder_weight_eta` — read by four of five:

| method | `total =` | reads `cfg.decoder_weight_eta` |
|---|---|---|
| HWM | `end_point + self.cfg.decoder_weight_eta * decoder` (hwm.py:203) | yes |
| SIGReg-WM | `pred + self.sigreg_weight * reg + self.cfg.decoder_weight_eta * decoder` (sigreg.py:124) | yes |
| PLDM | `sim + alpha*var + beta*cov + delta*time_sim + omega*idm + self.cfg.decoder_weight_eta * decoder` (pldm.py:253) | yes |
| LatDiff | `diffusion + self.cfg.decoder_weight_eta * decoder` (latdiff.py:244) | yes |
| DINO-WM | `pred + readout` (dino_wm.py:181) | **no coefficient at all** |

`ema` — read by one of five. The parent's `ema_update` takes `m = self.cfg.ema if rate is None
else rate` (world_model.py), and `latentflow/models/train.py:355` is the single call site,
`model.ema_update()`, with no rate. So `cfg.ema` is read exactly when a method does not override
`ema_update`:

* **HWM** does not override it → parent → reads `cfg.ema`. Its loss does use the target
  (`y = self.target_encode(batch["oT"])`, hwm.py:190), so the rate is load-bearing. Inherited.
* **SIGReg-WM**, **PLDM**, **DINO-WM** override it as an explicit `return` no-op → `cfg.ema` is
  never read. Not inherited.
* **LatDiff** overrides it as `super().ema_update(EMA_DECAY if rate is None else rate)`, and the
  one call site passes no rate, so the rate is always App. A's 0.995 and `cfg.ema` is never read.
  Its loss does use the target (latdiff.py:230) and the target does drift — just not at a rate the
  selection can reach. Not inherited, and the config's "overridden to the paper's 0.995 by the
  model" comment is accurate.

`vc_gamma` — read by none. No baseline total contains a term weighted by `cfg.vc_gamma`. PLDM's
variance and covariance terms carry its own `alpha`/`beta`, and SIGReg-WM's anti-collapse term
carries `self.sigreg_weight`. Checked that no baseline calls `super().loss()`, so no parent term
reaches any of them by that route: `grep -n "super().loss"` over `latentflow/baselines/` returns
nothing, and each `loss` builds its own total.

`info_lambda`, `info_sigma` — read by none, and `info_sigma` is not even declared in any
baseline's `world_model` block, which is where the old crash came from.

The five keys are exactly `configs/methods/world_model.yaml`'s `search_space`: `ema`,
`decoder_weight_eta`, `vc_gamma`, `info_lambda`, `info_sigma`. So the lists partition that set
correctly for all five methods.

## 3. DINO-WM: empty is not absent, checked in both directions

`cfg.get("world_model_inherits")` returns `[]` for the declared empty list and `None` for an
absent one, and the `is None` test keeps them apart. I did not take that from reading. Three
sabotages, each reverted (`git diff --stat` empty after each):

| sabotage | what it models | result |
|---|---|---|
| `if inherits is None:` → `if not inherits:` | empty read as absent | **1 failed**, `test_no_external_baseline_inherits_our_intervention_information_term[dino_wm]` — DINO-WM's deliberate empty list becomes fatal |
| `inherits = cfg.get(...)` → `... or []` | absent read as empty | **2 failed** — the LF method stops inheriting anything, and the fatal case stops being fatal |
| `external = bool(...)` → `external = False` | the external flag ignored | **1 failed**, `test_an_external_method_with_no_list_is_fatal` |

A fourth direction — empty read as "inherit everything" — is caught by the first test in the file,
since DINO-WM would then take all five keys.

Concretely, on the real config: strip `world_model_inherits` from `sigreg_wm.yaml` and the run is
refused by name; strip the list **and** `method.external` and all five keys apply, `info_lambda`
among them, with `scoped: False`. Which is note 3.

## 4. The three acceptance criteria of instruction 027 §3

1. **Declared in the four configs, with `info_lambda`/`info_sigma` in none.** Five configs, not
   four: DINO-WM was not in ESC-013 and is covered too, with `[]`. No list contains either key,
   and `tests/test_baseline_inherits.py` pins that per method.
2. **`run.py` refuses before applying anything, both directions.** Both refusals are raised inside
   `scope_selection_to_inherits`, which is a pure function — it reads `cfg` and returns what to
   apply, mutating nothing — and the call site computes `scoped_overrides` before the
   `for item in scoped_overrides: apply_override(...)` loop. I confirmed the function does not
   mutate (`cfg["world_model"] == before`) and that the old unscoped loop is gone from the file.
3. **The three tests.** Present and sharp: each of the five refuses `info_lambda`;
   `lf_gfn` is unaffected and still gets all five with `scoped: False`; and the ordering is pinned
   twice, once as a property of the helper and once as a textual check on the call site. 23 tests,
   all passing.

The ordering test is the one that would have caught the original bug, and the revert ORCHESTRATOR
describes (restoring the loop and watching only that test fail) reproduces here.

## 5. A real HWM tuning run through the real CLI

Not just the helper. A 60-gene smoke dataset, a `selected.json` carrying all five keys at
non-default values, `--method hwm --seed 100 tune.config_index=0`, cache enabled, no
`--allow-wm-train-on-planner-sweep`:

```
[run] hwm inherits ['decoder_weight_eta', 'ema']; withheld ['world_model.vc_gamma=10.0',
      'world_model.info_lambda=1.0', 'world_model.info_sigma=0.01'] (ESC-013 option (c))
```

Exactly the three keys that should be withheld, named in the log, and the `inheritance` block
reaches `tune_record`. Before this branch the same command died inside `apply_override` on
`world_model.info_sigma`, having already set `world_model.info_lambda=1.0` on the config.

## Notes

**1 — blocking for items 3 and 4: D-45's cache-miss refusal now stops every baseline tuning run.**
The run above exits 1 four lines further on:

```
a planner sweep found no cached world model for the configuration .../selected.json selected
(key c65da01c5625aba01ab51b91aa033967). ... pass --allow-wm-train-on-planner-sweep only if you
mean to pay phase 1 per configuration, and record it in DEVIATIONS.md.
```

This is `scripts/run.py:739`. The guard is D-45's and it is right for what it was written for: an
LF planner sweep is budgeted at "0 new world-model trainings and 20 cache hits", so a miss there
means something is wrong with the cache root, the commit or the device. For an external baseline a
miss is **certain and correct**: `model_class` returns the baseline's own name, its `world_model`
block is now its own on three of the five keys, and `world_model_spec` hashes the `baseline` block
too, so no `--phase1-only` sweep of ours has ever cached, or could cache, the thing it asks for. A
baseline trains its own phase 1 by design (`docs/BASELINES.md`, and `wm_cache.py`'s own docstring:
"it is its own class and must never be handed ours"), which is the opposite of the state the guard
infers from a miss.

So after this merge, baseline tuning is still blocked, by a different line. The fix is a ruling,
not code I should write: exempt `args.method in BASELINES` from the miss refusal. Two things worth
settling in the same ruling:

* The exemption should also make the spec seed `args.seed` for an external baseline. Phase 1
  trains under `seed_everything(args.seed)` (run.py:626) while the cache spec carries
  `wm_spec_seed = wm_selection.for_spec`, the selected model's seed. For an LF planner sweep that
  is D-45's whole point and nothing is trained. For a baseline that trains its own, the entry
  would be written under a seed the weights were not trained at. No collision follows today, since
  the `baseline` block is in the key and the 20 tuning configurations differ in it, but a stored
  spec that misdescribes its own weights is the kind of thing this cache was built not to have.
* Whether a baseline should load `selected.json` at all. It must, for the two keys it does
  inherit, so I think the answer is yes and the exemption is only to the miss refusal.

**2 — `--allow-wm-train-on-planner-sweep` is not the answer here.** It is the obvious workaround
and it would cost a DEVIATIONS entry saying baseline tuning paid phase 1 per configuration — which
is not a deviation at all, it is what a baseline is supposed to do. Recording it as one would put a
false admission in the paper's deviation list.

**3 — the fatal case keys on `method.external`, and only one config's flag is pinned by a test.**
All five baseline configs carry `external: true` today, but the only test asserting it is
`tests/test_dino_wm.py:70`, for DINO-WM. A sixth baseline added to `BASELINES` whose config omits
the flag falls through to the LF path and inherits all five keys in silence — the exact failure the
fatal case exists to stop, reached by forgetting a different line. Demonstrated above on
`sigreg_wm`. One test closes it:

```python
@pytest.mark.parametrize("name", EXTERNAL)
def test_every_external_baseline_config_says_it_is_external(name):
    assert _cfg(name)["method"]["external"] is True
```

`EXTERNAL` in the new test file is a hand-written tuple that happens to equal
`latentflow.baselines.BASELINES`; importing it instead would also make the parametrisation follow a
baseline added later rather than needing to be remembered.

**4 — the record says what was withheld but not why each key was withheld.** `inheritance` carries
`inherits`, `applied`, `withheld` and a `reason` naming ESC-013. The per-key reasoning — "PLDM
carries its own VICReg coefficients" — lives only in the YAML comments, which are not in the
record and not in the run's provenance. Not worth changing on its own; worth knowing when the
paper's baseline paragraph is written, because that paragraph's claim is per key per method and its
evidence is a comment.

## Suite

Full suite on the branch, `USER=verifyuser python -m pytest -q`: **1,575 passed, 3 skipped, 4 deselected** in 18m12s (torch 2.15.0+cu132, CPU). 23 of those are the new file.

# VERIFY 176 — PR 161, the VICReg-WM arm and the reach of its cache guard

Branch `orch/122-vicreg-baseline`, head `afd0ff1`, one commit: one config, three guards, no model
code. 114 pass in `tests/test_configs.py`.

## Verdict

**Merge.** One finding, non-blocking and precise: **the cache-key guard asserts its property of a
specification it builds itself, not of the one the pipeline builds**, and the two agree only because of
a constant it never reads. Today the code is right. The guard would not notice if it stopped being.

## 1. The guard's reach is narrower than its docstring's claim, shown both ways

The docstring states the requirement exactly: *"the two fields this arm is defined by must each move
the key on their own, or an arm differing in only one of them would load the other's weights."* The
assertion is `cache_key({"world_model": one_field_changed})`.

The real path is `world_model_spec`, which builds the block as
`{k: v for k, v in wm_kwargs.items() if k not in PLANNER_ONLY_WM_FIELDS}` (`wm_cache.py:110`). **A
hand-built `{"world_model": ...}` bypasses that filter.** So the guard holds over a specification the
pipeline never constructs, and the gap is invisible from inside the test.

Measured, with `info_lambda` added to `PLANNER_ONLY_WM_FIELDS` — a one-word change, and not an absurd
one, since a term weighting an information objective could plausibly be argued into "fields the planner
ranks with":

| | guard | the real `world_model_spec` key, differing in `info_lambda` alone |
|---|---|---|
| as shipped | 114 pass | **distinct** |
| `info_lambda` filtered | **114 pass** | **COLLIDES with the shared block** |

So under that change **every test in the file still passes while the arm silently loads the shared
block's trained weights** — which is the precise failure the guard was written to prevent, and the one
its docstring names. Restored byte-identical; as shipped, both single-field cases are distinct, so
there is nothing wrong with the code today.

Closure is one line: build the two specs through `world_model_spec`, or assert that `partition` and
`info_lambda` are absent from `PLANNER_ONLY_WM_FIELDS`. The second is cheaper and says what is meant.

**This is the same shape as PR 150's per-call container guard** — an instrument whose reach quietly
defines its scope, so it asserts a property of what it happens to match rather than the property it
names. Third appearance of that family in this project, after the textual `set -eu` count and the AST
guard that marked a function bound by its own call.

## 2. What the three guards do get right

- **Attributability is asserted rather than trusted.** `set(arm) == set(shared)` plus
  `differing == {"partition", "info_lambda"}` plus the *direction* of each, which is the limb a
  "differs" test usually omits and which the opposite arm would otherwise satisfy. Plus
  `arm["vc_gamma"] > 0.0`, without which the arm is not the one it is named for.
- **The `BASELINES` absence is pinned where a reader of either file meets it**, with a positive
  control (`"sigreg_wm" in BASELINES`) so it cannot pass against an empty or renamed tuple. That
  control is the difference between this and an assertion that a typo would satisfy.
- **The identical-spec positive control** in the cache test is the right instinct — it is what stops
  the inequality passing on a key that is merely random. My §1 is not that the controls are missing;
  it is that the whole set sits one layer away from the pipeline.

## 3. The two decisions in the PR body that I would not change

**Not adding the fourth cell of the 2x2.** Three corners exist because they were built for other
reasons at other times; a fourth arriving in the same commit would invite reading four arms as a
designed factorial. That is a restraint about what a table will imply, and it is the right one — the
same judgement as D-89's "a pass rule may not be written after the arm it governs is built".

**Running the arm rather than only resolving it.** `test_run_py_resolves_every_method_config` dry-runs,
and a dry run is what let the missing `subsample_history` import reach the requester's machine. A
200-step smoke with a written record is the limb that was missing there. I did not re-run their
0.9598658 against 0.9606716; nothing in §1 rests on it, and my cache probe independently shows both
fields reaching the real specification, which is the same claim from the other end.

**The honest limit is in the file**: this buys a collapse and variance row, not a planning row. Worth
repeating in whatever caption uses it, because a reader meeting a new arm name in a baselines section
will assume a planning number exists.

## 4. The baseline-count sentence is right and belongs in the caption

LeWM's contribution *is* SIGReg, so `sigreg_wm` carries both names. **A reader counting the five
baselines the requester named and finding four is owed that sentence**, in the caption rather than in a
docs file nobody opens beside the table.

## Recommendation

**Merge once CI is green.** §1 is one line and can ride this branch or the next touch of that test; it
changes nothing that runs today.

## Closed on this branch at `3fbac87`, and re-verified here

The constant-assertion form was taken: the guard now asserts that `partition` and `info_lambda` are
absent from `PLANNER_ONLY_WM_FIELDS`, with a positive control that `latent_reward` **is** in it, so it
cannot pass over a tuple that has been emptied or renamed. Checked rather than accepted — clean,
**114 pass**; with `info_lambda` added to that tuple,
**`test_the_vicreg_arm_does_not_share_a_world_model_cache_key_with_the_shared_block` fails and nothing
else does**, 113 pass; `wm_cache.py` restored byte-identical. So the guard now reddens on the one
change that would make its subject untrue, which is what §1 asked for.

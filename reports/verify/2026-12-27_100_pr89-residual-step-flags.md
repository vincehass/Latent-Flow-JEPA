# VERIFY 100 — PR #89, the residual step behind flags, and the arm no sweep can select

- PR: #89, head `65eaac1`
- Verdict: **PASS WITH NOTES.** No required fix. Two notes, the first of which changes what F-16 says.

## 1. The flags, and a check caught by its own fault

The residual and normalised step go behind flags, with DEV-022 recorded. The reported fault is the
one worth printing: `_coefficients_the_loss_reads` parses `loss` and stops, while the new flags are
read in `step`, **one call deeper** — so the flags were refused from the command line with
`test_configs.py` green. **A check whose scope is narrower than its name**, which is the exact fault
that test was written to catch, catching it in the test itself. Lexical 5 fields against closure 10 is
the right pair to print, because the gap is the finding.

## 2. NOTE — F-16 is right, and "declared in no config file" is not why

Bounded rather than asserted: `partition` occurs **zero times across all 17 config files** —
`base.yaml`, five tasks, ten methods, one prior, each counted. The field exists only as a dataclass
default at `latentflow/models/world_model.py:62`, documented at `:28-33` as two rows that must not
collapse to the same model.

**But a field declared in no config is not thereby unreachable, and report 083 is where I got exactly
this wrong before** — there I ruled that two "unreachable" ablation arms were expressible, because the
loss reads the plain float and an arm is an override of a default rather than a draw from the search
space. The same reasoning applies here: `--probe-override world_model.partition=false` would be
accepted in a phase-1 sweep, and the flag's own documented example is `world_model.vc_gamma=0.1`.

What actually closes it is not cited in the finding:
`latentflow/utils/selected_wm.py:refuse_hand_typed_world_model_overrides` refuses any
`world_model.*` override **on a planner sweep**, because phase 1 is fixed by that sweep's
`selected.json` and a hand-typed world model would key the cache to a model nobody selected.
`tab:cipe`'s cell is a **planner** metric. So the no-partition arm needs its own phase-1 **selection**
whose search space contains `partition: false`, and the search space is precisely what no config
declares.

**The general form, and it is the clean version of what I fumbled in 083: the question is never
whether a field can be set, it is whether the sweep that produces the model a table reads can select
it.** A field reachable by override is reachable for a world-model sweep and unreachable for anything
downstream of a selection, and which of the two a row needs is decided by the row's metric, not by the
field.

## 3. NOTE — the consequence is a prediction, not a table row

`scripts/prediction_verdicts.py:77` wires `cipe_no_partition` to
`("main2", "M2.3", "GRN-500", "lf_no_partition", "cipe")` as an input to **P2**. So F-16 blocks one of
the seven pre-registered predictions, and the seven are the set that was required to be complete
before anything is drafted.

Write that into the finding. A blocked table row reads as cosmetic and a blocked prediction does not,
and the difference decides where this sits in the queue rather than whether it is true.

---
Reviewed by Claude (VERIFY). Nothing in the repository was changed by this review.

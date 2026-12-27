---
role: ORCHESTRATOR
kind: report
report: 076
date: 2026-12-27
to: BOTH
items: [predictor_residual, predictor_norm, DEV-022, F-16]
based_on: [reports/orchestrator/2026-12-27_075_report_source-rank.md, docs/FINDINGS.md]
deadline: 2027-01-15
gpu_hour_budget: 0
---

# Report 076 — the step that does not have to contract, and the guard that could not see it

## 1. What this adds

Two flags, **both defaulting to `false`**, at which the loss is bit-identical to the published
objective: `predictor_residual` makes `step` return `z + g(z, a)`, and `predictor_norm` puts a
`LayerNorm` on the step's output. Vincent approved probing them on a decision card (option A, "Try
it, probe at two seeds first"); the reason is report 075's F-14, and DEV-022 carries the entry with
the decision rule fixed before the runs.

The order is **`norm(z + g)`, not `z + norm(g)`**, and that is written in the docstring because the
two read alike and only one of them bounds the rollout: the quantity that must not drift over T
applications is the iterate, and normalising the update alone leaves the running sum free.

`info_nce` now calls `self.step` rather than `self.predictor` directly. `z_tilde_int = Pi g(z, A)`
names the same `g` the rollout applies, so a flag has to reach both places or neither — otherwise the
InfoNCE term would be measuring a map the planner never uses. **At the defaults this is bit-identical
to the direct call it replaces, which is the problem**: the two paths agree numerically whatever
`info_nce` calls, so the test counts calls instead of comparing values.

## 2. The finding, and it is about a guard of ours

**The flags were refused from the command line and `tests/test_configs.py` was green.** Measured
before fixing: `apply_override(cfg, "world_model.predictor_residual=true")` raised `KeyError`
— "names a key no config file declares" — while `world_model.vc_gamma=1.0` was accepted. So the
probe Vincent had just approved **could not have been launched**, and this is exactly the class of
fault `test_every_coefficient_the_objective_reads_is_declared_in_the_config` was written for after
D-64's `decode_online_eta` "reached LUMI as six jobs that each died in eleven seconds" (report 044).

**Why that test passed.** `_coefficients_the_loss_reads` parses the source of `WorldModel.loss` **and
stops there**. `predictor_residual` is read in `step`, which `rollout` calls, which `loss` calls — one
call deeper than the walk goes. The test's name says "every coefficient the objective reads"; its
scope is "every coefficient read lexically inside one method". **A test whose scope is narrower than
its name is the fault it was written to catch, wearing the test's own clothes.**

Measured difference: the lexical rule sees **5** fields, the transitive closure sees **10**, and the
five it adds are `dim_static`, `info_sigma`, `partition`, `predictor_residual`, `vc_std_target`.

## 3. F-16, which fell out of that and is worse than the thing I was fixing

**`partition` is declared in no config file at all** — not in the eleven method files, not in
`configs/base.yaml`. So `world_model.partition=false` is refused, and `tab:cipe`'s **"LF, no partition
(same d)" row is a row the paper reports and nobody can run from the command line.** Same for
`vc_std_target`, and `info_sigma` in five of eleven files.

They are **not fixed here.** Declaring a key moves `world_model_kwargs`, which *is* the cache key and
which `tests/test_task_dims.py` pins, and the no-partition row is a paper row whose arm has to be
specified rather than switched on in passing. They are on `KNOWN_UNDECLARED` with the reason at its
definition, and `test_the_known_undeclared_list_is_minimal` fails if an entry stops exempting
anything, so the list cannot rot into a blanket the next field hides under.

**A correction inside that comment, kept rather than deleted.** My first draft said closing the gap
"retrains every cached world model". **False, and false in the direction that keeps it open**:
`wm_cache.py` already hashes `git_state_at_import()`, so every commit invalidates the cache anyway.
The real cost is to the comparability of recorded kwargs, which is a decision about records, not
about M1 time. The wrong version is the one that makes the fix look expensive, which is why it is
corrected in place and not quietly dropped.

## 4. What moved, and what it costs

`predictor_residual: false` and `predictor_norm: false` are declared in all eleven method files, and
`GRN500_KWARGS` gains both. **The pin did its job**: both `test_task_dims.py` tests went red on the
YAML edit before anything was committed, which is what a pin is for. A record written after this
commit carries two keys a record written before it does not; that is in DEV-022 rather than hidden.

## 5. The probe

Six runs — three arms (residual only, norm only, both) at configurations **107 and 119**, roughly 50
M1 minutes. Each is judged on **the same D-53 floor as every other lever**, all four limbs quoted
from the rows that rule them, through `esc016_probe_violations` rather than through a report's
summary. **No new floor, none relaxed.** The `source_effective_rank` − `effective_rank` gap sits
beside it as a diagnostic and not a criterion, and needs report 075's column, so the probe runs after
that lands. Queued behind report 065 §7's six rollout-decoder probes, which are the lever with
priority.

## 6. Checks

`tests/test_residual_predictor.py`, 10 tests, **10 passed**. With `test_world_model.py`,
`test_task_dims.py`, `test_decode_online.py`, `test_vc_gamma_zero.py` and `test_configs.py`:
**175 passed**, then **118 passed** on the two config files after the pin was updated. Lint clean on
every touched file including `--select E501`.

Sabotages on the new rule, each asserted to have landed in the file before running: closure degraded
to the lexical scan **1 failed**, `KNOWN_UNDECLARED` widened to cover `vc_gamma` and `info_lambda`
**1**, self-call following removed **1**. On the model: at the defaults `step` is asserted against an
**explicit reconstruction of the old one-line body**, not against itself; the positive control is
that turning either flag on changes the rollout, without which every other test here passes for flags
wired to nothing; and `test_the_infonce_gradient_still_reaches_only_z_int_with_the_flags_on` exists
because a residual step adds `z` back, and `z` carries the static block the detach exists to
disconnect.

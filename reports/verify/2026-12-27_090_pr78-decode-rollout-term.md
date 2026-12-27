---
report: 090
reviewer: VERIFY
date: 2026-12-27
pr: 78
branch: orch/065-decode-rollout-term
head_reviewed: d4346ec, fixes at 4d40957, 317c32e and 1cd1e13
merge_base: 553b678
subject: "D-71's rollout decoder term, the fourth ESC-016 lever"
verdict: PASS-WITH-NOTES
fixes_required: 2
fixes_closed: "both, at 4d40957"
---

# VERIFY 090 — PR #78, the rollout decoder term

D-71, activated on Vincent's choice of the fourth ESC-016 lever at 01:18 on 27 December. Draft gate
clean against `553b678`. `latentflow/models/world_model.py` (one field, one guarded term), eleven
one-line config additions, `tests/test_decode_rollout.py`, two register entries and the report.

**This is the one PR of the cycle on the critical path.** Main-1 blocks `tab:grn` and P1, and nothing
else stands between here and the probe. It was reviewed accordingly: the code first, then the rule
that will read the probe's output.

## 1. The term is the composition the planner's reward consumes

```python
decode_rollout = ((self.decode(z_T_hat) - batch["xT"]) ** 2).sum(dim=-1).mean()
```

with `z_T_hat = self.rollout(z0, batch["plan"])` at `:517`, and the module docstring's
`log R_hat = -|| D z_T_hat - x* ||^2` at `:38`. So the term trains exactly what the reward reads, which
is the diagnosis D-71 was written from — the end-point term matches the prediction to the target in
latent space and both existing decoder terms read out the real `o_T`, so nothing in eq. (wmloss) asks
`D rollout(f(o_0), a)` to match `x_T` while `R_hat` is computed over precisely that.

**The reuse of `z_T_hat` is right and the comment gives the reason that binds:** one rollout, so this
term's gradient and the end-point term's reach the encoder and the predictor through the same graph.
Decoding a re-rolled latent is the same number and a different graph.

**The guard carries #73's correction rather than the inherited error.** It states that bit-identity at
zero holds either way and is *not* the reason, because a squared error is finite by construction, so
`0.0 *` it is positive zero. That is the third guard in the file and the first written with the
reason correct on its face.

**Sabotages (baseline 9 passed), tree clean after each:**

| | result |
|---|---|
| guard removed (`if True:`) | **3 failed** — logging, call-recording, and the field-identity test |
| roll out a second time instead of reusing `z_T_hat` | **1 failed** — the call-recording test alone |
| decode `f(o_T)` instead of the rollout | **3 failed**, including the gradient-comparison test |
| the dataclass default flipped to 1.0 | **8 failed** across the loss neighbourhood |

Two readings ORCHESTRATOR asked for, both answered against its own worry.

**The gradient-comparison test is not thin and is honestly named.**
`test_at_zero_the_term_contributes_no_gradient_that_the_end_point_term_does_not` compares two
gradients instead of asserting an absence, and that is correct rather than weak: at η = 0 the
multiplied form produces a genuinely identical gradient, so the test must stay silent about the guard
and fire on the argument, which is what it does. The guard is caught by the other two. Right division.

**The flipped default is not one test.** In `test_decode_rollout.py` alone it is one; across the loss
neighbourhood it is **8** — that one plus seven in `test_vc_gamma_zero.py`, including all six seeds of
#72's torch recomputation. That is the regression that matters, because a non-zero default silently
restates every number in reports 032, 035, 041, 076 and 078, and it is caught from both sides.
**`test_configs.py` does not fail under it**, because the eleven config lines pin 0.0 explicitly and
override the dataclass default — so in production the config lines are the protection and the default
binds only where no config is loaded. Worth knowing before anyone treats the two as interchangeable.

## 2. REQUIRED — DEV-021's decision rule dropped two of the floor's four limbs

The entry fixes the probe's acceptance rule before the runs, which is right, and stated it as:

> the term enters Main-1 only if some configuration clears **both** limbs of D-53 at full budget —
> decoder R² ≥ 0.5 **and** rollout R² ≥ 0.3

**Rollout R² is not a limb of D-53.** D-53(b) on main reads *"effective rank of `z_T` ≥ 0.1·d (≥ 13 at
d = 128) **and** the linear decoder's gene-space R² of `D z_T` against `x_T` ≥ 0.5"*. D-56 adds
`val_target_effective_rank` ≥ 0.1·d with the same refuse-and-escalate behaviour. The rollout bar is
D-64's, first fixed in instruction 023 §3 on 16 December, restated by D-65 and D-70.

So the pair named as D-53's two limbs **substituted one limb for another and dropped two** — and the
two dropped are the rank floors, which are the limbs that detect the collapse this escalation exists
to resolve. Measured on the records, not argued: over the three configurations the probe runs on,
`val_effective_rank` is below 13 in **18 of 30** records, with 1.04, 1.05, 1.10, 1.14 and 1.44 among
them, and `val_target_effective_rank` below floor in 8 of 30. Over every `method=world_model` record
in the repository it is **35 of 49** and **23 of 49**. The rule as written would have admitted a model
on a rank-1.04 latent.

**Closed at `4d40957`**: four limbs, each with the row that rules it, eligibility stated as one
conjunction.

## 2.1 The second fix, and the example that instantiated nothing

The rule cited report 041's **0.4374** as the instance of *"clearing the decoder limb alone"*.
**0.4374 cleared no limb** — D-65 says of that grid, in as many words, *"It clears neither"*: 0.4374
against the 0.5 floor and 0.1456 against the 0.3 bar. Withdrawn at `4d40957`; instruction 022 §5.1
carries the decoder-alone ruling without an example.

**And the restatement moved the boundary.** D-64 puts the bar **strictly above** 0.3 — branch (a)
*"lifts the rollout R² above 0.3"*, branch (b) *"≤ 0.3 ⇒ not a pass"* — while D-70 restates it as
**"≥ 0.3"**, which is the form DEV-021 inherited. Nothing turns on it at any measurement in hand, and
that is the point: a restatement that moves a boundary where no datum sits is a restatement nobody
checks. ORCHESTRATOR found this one itself while applying the fix.

## 2.2 A count whose population could not be reconstructed

The first supporting figure was *"22 of 33"*. No population I tried returns 33, and none returns 22
and 13 together: all `method=world_model` is 49, the three probe configurations 30, `world_model`
under `_smoke` 29. The conclusion was **stronger** than the figure — 35 of 49 is 71 % — so nothing
moved, which is why this was raised rather than failed. Corrected at `317c32e` to the 30 records at
seeds 107/116/119, with 35 of 49 beside them so the reading visibly does not depend on the cut.

The cause ORCHESTRATOR traced is the keepable part: the 33 were records **under `results/_smoke/`
whose config carries a `vc_gamma`** — a set that sweeps in `lf_cem` and `lf_gfn` and corresponds to
nothing a reader would reconstruct. **A configuration field declaring a coefficient is not a statement
that the runs varied it.** That is cycle 37's "tuning grid read as the schema" one register over, and
it recurred twice more the same night (#76 §6's `tab:collapse` claim, #81's `84`).

And it records why it went unaudited, which is the sentence worth keeping: **22 of 33 understated
35 of 49**, so the figure was favourable to its own argument and its denominator was never checked.
That observation became `PROTOCOL.md` item 18's new clause in #79.

## 3. CI, and the neighbourhood that was chosen by what the loss touches

CI was red at `317c32e` on two cases of `tests/test_task_dims.py` — the literal `GRN500_KWARGS` pin,
which the new field moves. ORCHESTRATOR's account of the cause is the right one and is report 057's
lesson in its own words: the neighbourhood was selected by what the loss function touches, and the
file pinning the config **dict** is not in that set. Re-selected by enumeration, 17 files naming a
coefficient and 32 reading a method config.

**Moving the pin is safe, and it was checked rather than merely made green.** `world_model_spec` puts
`git_state_at_import()` in the cache key, so every commit already invalidates the cache and a record
is replayed at its own sha; the pin guards a dict moving at the *same* commit, and its job is to make
a deliberate field declare itself, which it did. Fixed at `1cd1e13`, with the
`decode_rollout_eta = 1.0 / 10.0` override cases added since §7's launch rests on them.

**The full-suite figure is CI's, and is reported as CI's.** The run on `317c32e` gives **2 failed,
2,186 passed, 9 skipped, 4 deselected in 22:26**, the two being exactly the pin. So the whole suite
ran against D-71's term with no regression anywhere outside the pin, which is the thing a reader most
wants to know and which no neighbourhood selection could have shown. My own local run was started at
`d4346ec` and is not quoted: the head moved twice under it, and a count attached to a head nobody will
merge is worse than none. ORCHESTRATOR's container restarted mid-run, so neither of us has a local
figure, and both of us say so.

## 4. Verdict

**PASS-WITH-NOTES**, two required fixes (§2, §2.1), both closed at `4d40957`, plus the population
correction at `317c32e` and the CI fix at `1cd1e13`. The term is correct, the gate is correct, the
default is protected from both sides, and the rule that will read the probe now states four limbs with
four rows behind them. The probe may run on this.

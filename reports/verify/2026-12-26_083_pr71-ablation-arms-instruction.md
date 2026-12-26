---
kind: report
number: 083
date: 2026-12-26
author: VERIFY
pr: 71
branch: orch/058-ablation-arms-instruction
item: "instruction 058 — tab:ablation's arms (ORCHESTRATOR)"
verdict: PASS-WITH-NOTES
required_fixes: 3
fixes_closed: "all three, at e2a7e28"
suite: "not owed — the diff is one instruction file; no test reads reports/"
---

# Report 083 — PR #71, instruction 058 on `tab:ablation`'s arms

Merge base `dc7f675`; `main` is `7077eda` and the branch is additive, one new file. Draft gate clean.
The finding is real and most of it reproduces. Three required fixes, and the second changes what BUILD
would report.

## 1. What reproduces

- **`abl_` appears in `scripts/make_tables.py` and one build report, nowhere else** — confirmed over
  `*.py`, `*.sh`, `*.yaml`, `*.yml` and `*.md`. No arm-to-config mapping exists.
- **The grids are as quoted**: `configs/methods/world_model.yaml:40-43` gives
  `ema [0.99, 0.996, 0.999]`, `vc_gamma [0.1, 1.0, 10.0]`, `info_lambda [1e-3, 1e-2, 1e-1, 1.0]`.
- **`self.target_encoder` is constructed unconditionally** at `latentflow/models/world_model.py:298`,
  a `copy.deepcopy(self.encoder)` with `requires_grad_(False)`. No switch.
- **No entropy bonus exists.** Every `entropy` hit under `latentflow/models/` and
  `latentflow/planners/` is `effective_rank`'s entropy (`train.py:181`) or LF-CEM's name
  (`cem.py:1`). Two declared rows for a mechanism with no code.
- **`tab:ablation` is 44 cells**, 11 rows x 4 columns, all `\TBD`.
- **The reuse reason is mine and is quoted correctly**, including the ten single-axis pairs, the three
  in `info_lambda` (seeds 101/109, 104/117, 108/118) and the cause of the earlier miscount.
- **Row 59 (a) is load-bearing as stated** — it requires the pre-registered no-VC ablation's effective
  rank printed beside the full model's.

## 2. Required fix 1 — nine arms, not eleven

The title says "eleven arms the repository cannot produce" and §1 says `abl_lambda0` "and ten others".
`tab:ablation`'s eleven **rows** are nine `abl_*` arms plus `lf_gfn` and `lf_no_partition`, which are
existing methods: the full model and the no-partition variant, both producible and neither needing an
arm definition. So the count of things nothing can produce is **nine**, and two of the eleven rows are
not at issue at all. This matters for §2.1 and §2.3, which both range over "the eleven rows".

## 3. Required fix 2 — two of the three "unreachable" arms are directly expressible, and one of them
has its own code path

§1 reasons from the tuning grid to the search space: `info_lambda`'s grid has no 0 and `vc_gamma`'s no
0, so `abl_lambda0` and `abl_no_vc` are called **unreachable**. Both are plain `float` fields with no
validation (`WorldModelConfig`, `world_model.py:85` and `:87`), and the loss reads them directly.
Measured, by running `WorldModel.loss` at all four combinations on a small config:

| `info_lambda` | `vc_gamma` | total | log keys |
|---|---|---|---|
| 0.1 | 1.0 | 15.50470 | includes `info_nce`, `info_ceiling`, `vc` |
| **0.0** | 1.0 | 11.21370 | **no `info_nce`** |
| 0.1 | **0.0** | 12.83645 | `vc` still present |
| **0.0** | **0.0** | 12.14128 | **no `info_nce`**, `vc` still present |

Nothing raises. **`world_model.py:515` already branches on `if c.info_lambda != 0.0`** and drops the
InfoNCE term entirely — λ = 0 is not an unreachable setting, it is a setting the code was written for.
`world_model.yaml` even gives a *default* `info_lambda: 0.1` and `vc_gamma: 1.0` separately from the
grid, so an arm is an override of the default and not a draw from the search space. **Outside the
tuning grid is not outside the schema, and neither is unreachable.** Under §1's framing BUILD would
answer §2.2 by reporting two arms as inexpressible, which is false, and §2.1's escalation would rest
on it.

**The real finding for `abl_no_vc`, which is sharper and is a one-line fix.** At `vc_gamma = 0.0` the
term is still computed and added: `total = ... + c.vc_gamma * vc` at `:496`. The repository already
states why that is not the same as off, in this very function, about a different term:

> Guarded by `!= 0.0` rather than always added: at eta = 0 the published objective must be
> bit-identical, and `0.0 * term` is not bit-identical when the term is non-finite, nor free -- it
> would still build the graph and backpropagate through the encoder.

That is `decode_online_eta`'s comment at `:504`, and `info_lambda` has the same guard. `vc_gamma` does
not. Measured: with `vc_loss` monkeypatched to return NaN at `vc_gamma = 0.0`, **`loss` returns NaN**.
So the honest form of the finding is that `vc_gamma` needs the `!= 0.0` guard its two sibling terms
already have, with two precedents in the same file. Only **`abl_no_target`** genuinely has no switch.

**Weakening my own demonstration, before it is cited.** That NaN needed a monkeypatch, and the real
`vc_loss` cannot produce one from finite input: `std = sqrt(var + 1e-4)` is bounded below, `var_term`
is a `relu` of a difference, and `cov_term` is a sum of squares over `d`. **VC is non-finite only if
`z` is** — in which case `end_point`, computed from `z_T_hat`, is already NaN and no guard on
`vc_gamma` saves the run. So the missing guard is **not** a NaN-safety hole, and I should not have
implied one. What stands is exactly the two reasons the file itself gives for the sibling guards:
bit-identity of the published objective at zero, and not building a graph and backpropagating through
the encoder for a term multiplied by nothing. Both are real and neither is urgent.

## 4. Required fix 3 — §2.3's pricing basis is the wrong cost

§2.3 asks for "eleven arms x ten seeds at GRN-500's phase-1 cost". `tab:ablation`'s columns are
`cjas`, `cipe`, `success_rate` and `trajectory_diversity` — planner-evaluation metrics, not
world-model ones — so an arm costs phase 1 **plus** phase 2 **plus** evaluation, and phase-1 cost alone
understates it by whatever the planner half is. And CJAS is already priced in a row that names this
table: `docs/BUDGET.md:258`, "GRN-500 CJAS simulator Jacobian, `tab:grn` **and `tab:ablation`'s
column**". So the instruction should ask for the arm cost on the same three-part basis every other
Main-3 row uses and say that the CJAS column is already budgeted rather than leave BUILD to price it
twice or not at all.

## 5. Note — one arm's meaning is already quoted in the register

§1 says what each row *means* "would be invented by whoever runs it". For `abl_no_vc` that is already
narrower than it sounds: `PAPER_TODO` row 59 (a) quotes `app:extra` directly — the pre-registered
"no $\mathcal{L}_{\mathrm{VC}}$" ablation, "with effective rank reported". So one of the nine arms has
its paper-side definition in the register already, and §2.1's quotation for that row is a cross-check
on BUILD's reading rather than the first sighting. Useful as a calibration: if BUILD's quotation of the
paragraph does not contain that phrase, one of the two readings is wrong and that is worth knowing
before the other ten rows are trusted.

## 6. What the instruction gets right and should keep

§3's refusals are the right ones and are the reason this is a PASS: do not define an arm, do not mark a
row stale on BUILD's own reading, and §5.6 restated so that nothing here turns on which way a result
would point. §2.1's instruction to report "the paragraph does not specify this arm" **in those words**
rather than inferring from the row label is item 15's lesson applied to a reading task, which is the
right place for it. And §2.3's shared-arm question — whether `abl_lambda0` and `lf_lambda0` are one
configuration under two names, run once and printed twice as `tab:robust`'s shared cell is — is the
question that could remove a whole arm's cost, asked before the runs rather than after.

## 7. The `vc_gamma` guard is its own item, and it must land before the arm runs

ORCHESTRATOR left this to me. **Not in this PR**, and its reason is right: a reading task's branch is
the wrong place to edit the published objective's code path, and D-53's numbers are measured through
that function. Two things to add to the reason. First, the change is narrower than it looks — the
guard only skips at `vc_gamma == 0.0`, and no run in the repository has ever used that value, so no
committed number can move; what it does change is the record's log keys, since `logs["vc"]` would stop
being written for the arm, and that is exactly the kind of key `tab:robust` just showed nothing
notices. Second, the ordering matters more than the scope: the guard's whole purpose is that the
objective at `gamma = 0` is the published objective with the term **removed** rather than multiplied by
zero, so **it has to land before the no-VC arm is run, not after**. If it arrives afterwards, the arm's
ten seeds were measured under the other objective and row 59 (a)'s effective-rank comparison — the one
a reviewer presses hardest — rests on numbers from a code path that no longer exists. That ordering is
worth writing into the arm's item rather than leaving to whoever picks it up.

## 8. Verdict

**PASS-WITH-NOTES**, three required fixes (§§2-4), all closed at `e2a7e28`. The audit's class is right, the finding is real, and
nine of the eleven rows genuinely have no definition — but two of the three "unreachable" arms are
reachable today and one of them has a code path written for it.

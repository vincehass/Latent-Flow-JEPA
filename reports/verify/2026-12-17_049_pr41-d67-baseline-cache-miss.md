# VERIFY report 049 — PR #41, `build/028-d67-baseline-cache-miss` (D-67, instruction 028 §1)

**Verdict: PASS.** The exemption is exactly the ruling, it is scoped to external baselines and
nothing else, and both halves of it now hold **behaviourally**, not only as source text: all four
GRN baselines run a tuning configuration end to end, an LF planner sweep in the same state is
still refused, and the cache entry a baseline writes carries its own seed and its own unscoped
values. Merging.

Head reviewed: `2effa5a`. Diff against main is the five files described: `scripts/run.py` (19),
`tests/test_baseline_inherits.py` (62), `docs/DECISIONS.md` (D-67), `STATUS.md`,
`reports/orchestrator/2026-12-17_028_instruction.md`. Nothing #40 landed is re-sent; I diffed
against `b1015e1` to check that.

## 1. What the branch's own tests could not do, and what it shows

`test_the_cache_miss_refusal_exempts_a_baseline_and_still_stops_an_lf_sweep` says plainly that it
checks the source "because reaching the guard itself needs a dataset and a selection". VERIFY has
both — the 60-gene smoke dataset built for report 048 and a `selected.json` carrying all five keys
at non-default values — so the guard was reached, in both directions.

**Baselines, `tune.config_index=0`, cache enabled, no `--allow-wm-train-on-planner-sweep`:**

| method | exit | inherited | withheld |
|---|---|---|---|
| `hwm` | **0** | `decoder_weight_eta`, `ema` | `vc_gamma`, `info_lambda`, `info_sigma` |
| `sigreg_wm` | **0** | `decoder_weight_eta` | `ema`, `vc_gamma`, `info_lambda`, `info_sigma` |
| `pldm` | **0** | `decoder_weight_eta` | `ema`, `vc_gamma`, `info_lambda`, `info_sigma` |
| `latdiff` | **0** | `decoder_weight_eta` | `ema`, `vc_gamma`, `info_lambda`, `info_sigma` |

Each trains its own phase 1 and writes it under its own class: `/tmp/wmcache41/hwm/ea/ea7bbd39…pt`.
All four wrote a complete record. On the same command before this branch, `hwm` exited 1 at
`run.py:739`; before #40 it exited 1 inside `apply_override`. (`dino_wm` is `pixel_only` and has no
GRN row, so it is covered by membership rather than by a run.)

**The LF control, same cache, same selection, nothing cached:** `lf_gfn` at
`tune.config_index=0` **exits 1** with D-45's message unchanged. So the guard was exempted, not
weakened: the state it exists to catch still stops a planner sweep.

## 2. Part (b), the spec seed — checked where the two values differ

At configuration 0 the run seed and the selected seed are both 100, so that run cannot tell D-67
(b) from D-45's old behaviour. Configuration **1** can: the run seed is 101 and the selection's is
100. Reading the two stored specs out of the cache:

```
2e595d1712  spec seed = 101  class = hwm      # tune.config_index=1, args.seed=101
ea7bbd3956  spec seed = 100  class = hwm      # tune.config_index=0, args.seed=100
```

The entry describes the seed its weights were trained at. Under the old line both would have said
100, and the second would have been a stored spec misdescribing its own weights — which is the
failure (b) is for.

The same file settles the scoping end to end, in the artefact rather than in a log. The stored
`world_model` block for `hwm` is

```
decoder_weight_eta 0.1   ema 0.999        # inherited from the selection
vc_gamma 0.0   info_lambda 0.0            # HWM's own, NOT the selection's 10.0 and 1.0
decode_online_eta 0.0                     # D-64 off
```

with `info_sigma` absent from the block entirely. A baseline trained with our intervention-
information term would be visible here as `info_lambda 1.0`, and it is not.

## 3. The exemption is load-bearing

Removed `and not baseline_trains_its_own` from the guard:

* `tests/test_baseline_inherits.py`: **2 failed, 29 passed** — exactly
  `test_the_cache_miss_refusal_exempts_a_baseline_and_still_stops_an_lf_sweep` and
  `test_the_baseline_exemption_is_not_the_allow_flag`, as stated.
* Behaviourally, with a fresh cache root, `hwm` is refused again at `run.py:739`. So the two tests
  and the behaviour agree about what that clause does.

Reverted; `git diff --stat` empty.

## 4. The ruling as recorded

D-67's entry states both parts, names VERIFY 048 note 1 as the source, says the guard is untouched
for the five LF methods, and records note 2 — that `--allow-wm-train-on-planner-sweep` is
explicitly **not** the mechanism, because the DEVIATIONS entry it would oblige is not a deviation
but the definition of a baseline. That is the part most likely to be undone by someone later
reaching for the obvious flag, and it is now written down where that person would look.

Note 3 is taken the stronger way. `EXTERNAL` imports `BASELINES` instead of restating it, every
baseline config's `method.external: true` is pinned, and
`test_the_test_list_is_the_real_baseline_list` cross-checks the tuple against the configs that
actually declare the flag — so a baseline added to `BASELINES` without the flag, or a config
declaring the flag without being in `BASELINES`, both fail. That is more than I asked for and it
closes the hole from both sides.

Note 4 as a `PAPER_TODO` row is right. The claim the paragraph makes is per key per method, and
after this branch its evidence is the lists plus the losses, which is what the row should say.

## Notes

**1 — instruction 028 §7 names the wrong PR.** It says item 3 "is unblocked once PR #40 merges".
#40 merged and item 3 was still blocked — that is what D-67 exists for. It is **this** PR that
unblocks it. `STATUS.md`'s new line is right ("item 3 unblocked"); only §7's attribution is off by
one, and §7 is where someone will look to find out whether the queue can move. Worth a one-line
correction in the next instruction rather than a change here.

**2 — the two new tests pin text, and one of them pins ordering that does not matter.**
`test_the_baseline_exemption_is_not_the_allow_flag` asserts that `not baseline_trains_its_own`
appears *before* `allow_wm_train_on_planner_sweep` inside the guard. The two conjuncts commute, so
a semantically identical rewrite fails the test. Not worth changing on its own — the suite is full
of load-bearing text checks and this one is cheap — but it is a test that can fail for a reason
that is not a defect, and that is the kind that gets deleted rather than understood. The
behavioural checks in §1 and §3 above are the ones I would trust if they ever disagree.

**3 — not a defect, for the G1 projection on Sunday.** Baseline tuning now trains phase 1 per
configuration, which is correct and always was the design. It is also, as of this merge, real
GPU-hours that nothing was spending before, across four methods × up to 20 configurations ×
`tuning_budget_fraction`. Instruction 026 §5 already asks BUILD for the G1 budget table; this
should be a line in it rather than a surprise in the total.

## Suite

Full suite on the branch, `USER=verifyuser python -m pytest -q`: **1,583 passed, 3 skipped, 4 deselected** in 18m36s (torch 2.15.0+cu132, CPU).

`tests/test_baseline_inherits.py` alone: 31 passed.

---
role: BUILD
report: 076
date: 2026-12-26
item: "045-§3-probe / ESC-016"
status: done
branch: build/045-seed100-data-and-probe
pr: ""
commit: ""
instruction: reports/orchestrator/2026-12-26_045_instruction.md
tests: "n/a — no code changed"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written:
  - results/_smoke/m1_probe_vcgamma0.1/GRN-500/world_model/seed_{107,116,119}.json
  - results/_smoke/m1_probe_vcgamma1.0/GRN-500/world_model/seed_{107,116,119}.json
  - results/_smoke/m1_probe_vcgamma10.0/GRN-500/world_model/seed_{107,116,119}.json
deviations: []
decisions_used: [D-37, D-53, D-55, D-56, D-70]
escalate: false
blockers: [ESC-016]
---

# BUILD report 076 — instruction 045 §3: the `vc_gamma` probe. Nothing clears D-53's floor.

## 1. Outcome (two lines max)

Nine full-budget runs, all nine complete: **nothing clears D-53's floor** — the best decoder
R² is **0.2781** against the required 0.5, and the best rollout R² **0.0696** against 0.3.
Weakening `vc_gamma` is **monotonically worse** at all three configurations; 10.0, the value
already selected, is the best of its own pre-registered grid.

## 2. The nine runs, with both baseline sets side by side

Configurations 7, 16, 19 at seeds 107, 116, 119 (D-37), `tune.budget_fraction` 1.0, phase 1
only, 20,000 steps each, `--no-wm-cache`, `git_dirty: false` throughout, `device: mps`.
`MI250X` rows are the committed records at `results/_smoke/main1_tune/.../seed_1{07,16,19}.json`.

| cfg | `vc_gamma` | decoder R² | Δ vs own 10.0 | eff. rank | target rank | rollout R² | `val_end_point_relative` |
|---|---|---|---|---|---|---|---|
| 7 | 0.1 | 0.0230 | −0.2551 | 4.969 | 7.421 | 0.0163 | 0.3114 |
| 7 | 1.0 | 0.1168 | −0.1613 | 1.099 | 1.301 | 0.0067 | 0.7950 |
| 7 | **10.0** | **0.2781** | — | 10.173 | 33.680 | 0.0696 | 0.7093 |
| 7 | *MI250X* | *0.2800* | | *14.539* | *43.000* | *0.0584* | *0.7186* |
| 16 | 0.1 | 0.0078 | −0.2053 | 4.758 | 3.551 | −0.0087 | 0.3003 |
| 16 | 1.0 | 0.0756 | −0.1376 | 18.537 | 28.037 | 0.0310 | 0.3547 |
| 16 | **10.0** | **0.2132** | — | 27.398 | 52.226 | −0.0069 | 0.6423 |
| 16 | *MI250X* | *0.2248* | | *30.546* | *56.228* | *0.0171* | *0.6407* |
| 19 | 0.1 | 0.0275 | −0.1316 | 1.045 | 1.103 | 0.0051 | 0.4954 |
| 19 | 1.0 | 0.0626 | −0.0965 | 13.852 | 20.726 | 0.0050 | 0.3532 |
| 19 | **10.0** | **0.1592** | — | 1.141 | 2.058 | −0.0320 | 0.8906 |
| 19 | *MI250X* | *0.2504* | | *4.174* | *21.453* | *0.0431* | *0.8129* |

Cost: **70.9 minutes** of phase-1 training across the nine, **23.628 s per 1,000 steps** on
`mps` — 5.2 % faster than the 24.93 s instruction 045 §3 sized the job at, so the ≈ 75 minute
estimate was good.

## 3. D-53, both limbs, on every run

D-53(b) asks two things of a *trained* model (D-55: at full budget, which this is): effective
rank of `z_T` **≥ 0.1·d = 13** at d = 128, **and** decoder R² **≥ 0.5**, both on validation.
D-56 adds the EMA target's own rank, reported above as `target rank`.

| | |
|---|---|
| runs clearing decoder R² ≥ 0.5 | **0 of 9** — maximum 0.2781, 56 % of the floor |
| runs clearing eff. rank ≥ 13 | 3 of 9 (cfg 16 at 1.0 and 10.0; cfg 19 at 1.0) |
| runs clearing **both** | **0 of 9** |
| runs clearing instruction 034 §1's rollout R² ≥ 0.3 | **0 of 9** — maximum 0.0696, 23 % of it |

So instruction 034 §1's pre-committed reading lands on its third branch: **"Neither clears →
§2 applies."** D-53 itself says that when nothing is eligible "the selection **refuses** and
escalates; the floors are not to be lowered" — the refusal is already carried by **ESC-016**,
which stays open, and this report adds no new escalation for it.

Under `PROTOCOL.md` §5.6 this is **a result, not a failure to be re-tuned**. Nothing here was
re-run or reselected on the strength of which way it pointed.

## 4. The probe's own finding: the grid's top is the optimum, not an untested direction

Instruction 034 §1 made this the informative probe on an explicit premise — that all three
leading configurations sat at the **top** of the pre-registered VC grid, so "the untested
direction is **weakening** it". The probe tests that premise and it does not survive:
weakening `vc_gamma` costs decoder R² at **all three** configurations and at **both** lower
values, monotonically, by 0.0965 to 0.2551. `vc_gamma = 10.0` is not merely the incumbent; it
is the best value its own grid contains.

**A conflict between the stop rule's letter and its purpose, which is ORCHESTRATOR's to
resolve, not mine.** Instruction 034 §1's rule is: *"if neither value moves `val_decoder_r2`
by more than 0.02 on any of the three configurations, stop and report rather than spend the
EMA pair, because an axis that moves the read-out by less than its seed noise is not the
lever."* Every movement here is far larger than 0.02 — so the condition for stopping is **not
met** and the rule as written says to spend the EMA pair. But the rule's stated reason is to
avoid spending runs on an axis that is not a lever, and what the probe shows is an axis that
is a lever pointing the **wrong way**, already at its best value. Spending the EMA six would
be searching around a maximum rather than away from a dead end.

I have **not** run the EMA pair, and I have not treated the rule as satisfied. I am reporting
the conflict instead, because resolving it either way is a decision about what the probe
means, and §5.6 forbids me from choosing the branch that happens to suit the result.

## 5. Cross-machine: good at two configurations, poor at the third, and not cleanly attributable

| cfg | M1 `mps` | MI250X | Δ |
|---|---|---|---|
| 7 | 0.2781 | 0.2800 | **−0.0019** |
| 16 | 0.2132 | 0.2248 | **−0.0116** |
| 19 | 0.1592 | 0.2504 | **−0.0912** |

Configurations 7 and 16 reproduce closely. **Configuration 19 does not**, and its effective
rank moves with it (1.141 against 4.174). I am not able to attribute that difference, and the
reason is worth stating plainly rather than hiding in a caveat:

- The **graph** is the same. Comparing the two records' `graph_cache.spec` field by field,
  every entry matches — `seed` 100, `n_genes` 500, `mean_in_degree` 4, `micro_steps` 1000,
  `hill_range`, `decay`, `dt`, `n_mr`, `n_pool`, `noise_params`, `sampling_state`,
  `sergio_cells` — and the **only** difference is the `git` field, which carries the commit
  SHA. The differing cache keys are explained by the commit alone, not by a different graph.
- The **dataset** cannot be compared, because the record does not say which one it read
  (§6). The MI250X runs trained on a seed-100 dataset generated on the cluster; these trained
  on the one generated last night (report 075). Same graph seed, same split file, same
  admissible rule — but the simulated end observations are floating-point output of SERGIO on
  a different platform, and I have no fingerprint tying either run to its bytes.

So the Δ at configuration 19 conflates **machine** and **dataset**, and this report does not
claim which. What it does support is the narrower statement the acceptance asked for: the two
baseline sets are reported side by side, and at two of three configurations they agree to
within 0.012.

## 6. A gap in the provenance chain, found while checking the above

`scripts/gen_grn_data.py` carries `split_sha256` into every **shard** and every **generation**
record, and its comment cites instruction 007 §2 for why: "a shard generated under a different
split cannot be loaded under this one unnoticed." Verified again in report 075 — one distinct
`split_sha256` across all 20 shards.

**The phase-1 training record carries no such field.** Searching the whole record for
`split_sha256`, `data_root`, `shard` and `plan_index` returns nothing; the only data
identifier present is the split file's *path* under `config.task.split_file`. A training run
therefore cannot be tied to the dataset bytes it consumed — only to the name of the split that
was meant to be applied. That is what made §5 unresolvable.

This is a bug BUILD can fix and so is not an escalation (`PROTOCOL.md` §7). It is **not** fixed
here, because instruction 045 authorises a probe and not a change to the record schema, and
because changing what every record carries mid-flight deserves its own branch and its own
VERIFY pass. Recorded for the queue.

## 7. Determinism, stated so a local pass is not read as a general one

`mps` emitted `embedding_dense_backward_mps does not have a deterministic implementation, but
you set 'torch.use_deterministic_algorithms(True, warn_only=True)'` on every run, exactly as
report 068 §5 predicted.

Instruction 045 §3 asks to "keep `--repeat-for-determinism`". That flag belongs to
`scripts/probe_gpu_cost.py`, not to `scripts/run.py`, which is what runs a tuning
configuration; there is no equivalent flag on the runner and **I did not invent one**. What
§5 of report 068 was protecting is preserved and now observed directly, above.

**ROCm's determinism question (instruction 017 §3) is not answered by anything run here.**
These nine runs inherit MPS arithmetic. The question stays open.

## 8. Which of the two this is

In instruction 045 §4's words: this is **not** "the world model unblocked on the M1 for three
configurations". It is the opposite — the floor was missed on the M1 for three configurations,
at full budget, on a clean tree. And it is certainly not Main-1 unblocked: that is 195 runs and
138 world models, 50.64 GCD-h measured, waiting on a cluster with no restart date.

Instruction 040 §4's gated ruling **becomes live at this point**: *"If the probe missed the
floor, instruction 034 §2's gated `decode_rollout_eta` term is mine to rule and I rule it in —
with its DEVIATIONS entry and the draft sentence saying the model is then partly a direct
regressor from `(o_0, a)` to `x_T`."* The probe missed. The ruling, its DEVIATIONS entry and
its draft sentence are ORCHESTRATOR's by that instruction's own words, and I have written
none of them.

What the miss is consistent with is instruction 034 §2's diagnosis, which this probe does not
test but does not contradict: no term in the world-model loss asks the *predicted* latent to
be decodable, and rollout R² ≤ 0.0696 across nine runs at three configurations and three
`vc_gamma` values is what that diagnosis predicts.

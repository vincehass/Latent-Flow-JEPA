---
role: BUILD
report: 078
date: 2026-12-26
item: "047-§1 / 047-§4"
status: done
branch: build/047-ema-pair
instruction: reports/orchestrator/2026-12-26_047_instruction.md
tests: "n/a — no code changed"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written:
  - results/_smoke/m1_probe_ema0.99/GRN-500/world_model/seed_{107,116}.json
  - results/_smoke/m1_probe_ema0.996/GRN-500/world_model/seed_119.json
  - results/_smoke/m1_probe_ema0.999/GRN-500/world_model/seed_{107,116,119}.json
deviations: []
decisions_used: [D-37, D-53, D-55, D-56, D-70]
escalate: false
blockers: [ESC-016]
---

# BUILD report 078 — instruction 047 §1: the EMA pair. A lever, and still nothing clears.

## 1. Outcome (two lines max)

The EMA axis **is** a lever — up to **+0.1189** decoder R² — so instruction 047 §1's ruling was
right that an unmeasured axis cannot have been shown not to be one. **Nothing clears D-53**: the
best of all fifteen GRN-500 runs is **0.2894** against the 0.5 floor, and the best rollout R² is
0.0696 against 0.3. The answer remains ESC-016 and the GRN-500 negative result.

## 2. The six runs, against both baseline sets

Per configuration, the two EMA values of {0.99, 0.996, 0.999} it does not already hold, at the
sampled `vc_gamma = 10.0` (no override needed — it is already the sampled value), full budget
(20,000 steps), phase 1 only, `--no-wm-cache`, `git_dirty: false` on all six, `device: mps`.
49 min 23 s wall, against §1's estimate of about 47 minutes.

| cfg | ema | decoder R² | Δ vs M1 | eff. rank | target rank | rollout R² | clears both? |
|---|---|---|---|---|---|---|---|
| 7 | 0.996 *(M1 baseline)* | 0.2781 | — | 10.173 | 33.680 | 0.0696 | no |
| 7 | 0.99 | 0.2560 | −0.0221 | 5.232 | 27.697 | 0.0432 | no |
| 7 | **0.999** | **0.2894** | **+0.0113** | 5.106 | 22.798 | 0.0628 | no |
| 7 | *MI250X* | *0.2800* | | *14.539* | *43.000* | *0.0584* | |
| 16 | 0.996 *(M1 baseline)* | 0.2132 | — | 27.398 | 52.226 | −0.0069 | no |
| 16 | 0.99 | 0.2374 | **+0.0242** | 23.781 | 48.898 | 0.0336 | no |
| 16 | 0.999 | 0.2327 | +0.0196 | 21.079 | 50.418 | −0.0251 | no |
| 16 | *MI250X* | *0.2248* | | *30.546* | *56.228* | *0.0171* | |
| 19 | 0.99 *(M1 baseline)* | 0.1592 | — | 1.141 | 2.058 | −0.0320 | no |
| 19 | 0.996 | 0.2432 | **+0.0840** | 18.401 | 46.261 | 0.0368 | no |
| 19 | **0.999** | **0.2781** | **+0.1189** | 8.664 | 30.131 | 0.0581 | no |
| 19 | *MI250X* | *0.2504* | | *4.174* | *21.453* | *0.0431* | |

## 3. D-53, both limbs, and D-56's target rank

| | |
|---|---|
| clearing decoder R² ≥ 0.5 | **0 of 6** — best 0.2894, **58 % of the floor** |
| clearing effective rank ≥ 0.1·d = 13 | 3 of 6 (cfg 16 at both values; cfg 19 at 0.996) |
| clearing **both** | **0 of 6** |
| clearing rollout R² ≥ 0.3 | **0 of 6** — best 0.0628 |
| across all fifteen GRN-500 runs (9 `vc_gamma` + 6 EMA) | **0 clear both; best decoder R² 0.2894** |

D-56's target rank is reported above for every run and is never the binding constraint: it ranges
22.8–52.2 on the six, comfortably above 13 in every case. **The decoder R² is what fails, everywhere,
by a factor of about 1.7.**

## 4. What the EMA pair settled, and the pattern it repeats

**It is a lever, and the ruling was right to spend it.** Instruction 047 §1 argued that
`world_model.ema` had never been varied on these three configurations, so the stop rule's purpose
could not apply to it. That is borne out: EMA moves decoder R² by **more than the 0.02 threshold at
two of three configurations** (+0.0242 at 16, +0.1189 at 19) and in the *helpful* direction at five
of six runs. Had the EMA six been skipped on my reading of the stop rule, a real effect would have
gone unmeasured — the conflict I reported was correctly resolved against me.

**The pattern from `vc_gamma` repeats, and I am not acting on it.** The best EMA value is **0.999,
the top of the grid** {0.99, 0.996, 0.999}, exactly as `vc_gamma`'s optimum sat at the top of its own
grid. Instruction 047 §1 forecloses the obvious next move: *"do not extend the EMA grid after seeing
them — DEV-016 records what that costs."* **No extension is proposed and none was run.** The
observation is recorded because the two axes agreeing on grid-edge optima is a fact about the search
space, not a request.

**And it does not reopen anything.** §1 fixed this in advance: *"if the best EMA value clears
nothing, the answer is still ESC-016 and the GRN-500 negative result."* It clears nothing. ESC-016
stays open, no floor is lowered, nothing is reselected, and `PROTOCOL.md` §5.6 applies — these are
results, reported as measured.

## 5. A side effect on report 076 §5's unattributed gap

Report 076 §5 recorded a 0.0912 decoder gap at configuration 19 between the M1 (0.1592) and the
MI250X record (0.2504), and could not attribute it between machine and dataset. The EMA pair bears
on it without settling it: configuration 19's M1 result at its *sampled* EMA of 0.99 is the one
outlier of the fifteen, and moving only the EMA — same machine, same dataset, same everything else —
takes it to 0.2432 at 0.996 and **0.2781 at 0.999, above the MI250X figure**. So the M1 is not
systematically worse at this configuration; configuration 19 is simply **EMA-sensitive**, with a
1.141 effective rank at 0.99 against 18.401 at 0.996.

That is a narrowing, not an attribution. It does not identify what differs between the two machines,
and I am not claiming it does.

## 6. The provenance fix landed between these runs and this report

ORCHESTRATOR's §2 work is on main as `dc5e81e` (PR #61), adding `_bytes_fingerprint` in
`latentflow/data/grn.py`: a sha256 per shard plus one digest over the set. **These six records
predate it by minutes** (written 15:20–16:09 Z; they carry no such field) and were not re-run to
acquire it, because re-running 49 minutes to add a field that can be computed after the fact would
be waste.

Computed after the fact, with ORCHESTRATOR's own function rather than a second implementation:

```
shards fingerprinted : 20
set digest           : 75fd761ce1dc87a019099fa669f00e1a44ca91df25093c00c904fb3b04e7cfa5
```

All fifteen GRN-500 probe runs — the nine of report 076 and these six — read that shard set, the one
report 075 generated. So the EMA six are attributable to their bytes even though their records do
not say so, and any future run on this dataset can be compared to them by that digest.

## 7. Instruction 047 §4 — my reach, and it is not the blocker

Tried directly from this machine, generic client string, no account credentials anywhere:

| source | result |
|---|---|
| `sobal2025pldm` — arXiv:2502.14819 | **200**, 3,846,356 bytes, **30 pages** |
| `zhang2026hwm` — arXiv:2604.03208 | **200**, 17,845,048 bytes |
| `maes2026lewm` — arXiv:2603.19312 | **200** |
| `ding2024diffusion` — arXiv:2402.03570 | **200** |
| `roohani2024gears` — Nature Biotechnology | **503 — refused** |

**Rows 14 and 19 are not network-blocked.** §4's third category ("blocked on network rather than on
effort") does not apply to either:

- **Row 19** names `sobal2025pldm`'s App. J.2 Tables 13–18. The PDF downloads, and parsing it
  confirms **App. J.2 "PLDM" exists** with subsections J.2.1 Two-Rooms, J.2.2 Diverse PointMaze,
  J.2.3 Ant-U-Maze, and that **Tables 1–18 are all present**. The cited structure is genuine; the row
  is an afternoon's reading.
- **Row 14** depends on the two values `docs/BASELINES.md` marks *table (unverified)*: line 72's
  SIGReg weight λ (App. G Fig. 16 of `maes2026lewm`) and line 136's α (`sobal2025pldm`'s Tables
  13–18). **Both are in arXiv papers that resolve.**
- The single refusal, `roohani2024gears` on nature.com, is **not** where either unverified value
  sits, so it blocks neither row. It would matter only if GEARS's own hyperparameters were quoted.

One correction to my own method, since it nearly became a reported finding: `file(1)` describes the
PLDM PDF as "17 pages" and I was about to report that a 17-page paper cannot contain an Appendix J.
`file` reads only the first page-tree object. A real parser reports 30. The tool was wrong, not the
citation. `pypdf` was installed into the scratchpad, **not** the project venv, so `pyproject.toml`
and the container environment are untouched.

## 8. What this report does not do

- §2's provenance fix is **ORCHESTRATOR's and was not started by me**, as §2 directs. It is already
  on main; §6 only consumes it.
- §5's `PROTOCOL.md` item on verifying a shell idiom in the shell that will run it is
  **ORCHESTRATOR's to write** and is not written here. It is already on main as `d48a30d`.
- `mps` has no deterministic `embedding_dense_backward_mps` and warned on all six runs.
  **ROCm's determinism question (instruction 017 §3) is untouched by anything here.**

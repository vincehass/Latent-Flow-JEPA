# STATUS (maintained by ORCHESTRATOR)

Last updated: 2026-12-27 17:15 (Helsinki) · Deadline 2027-01-15 · Results freeze 2027-01-11 · Paper freeze 2027-01-13

**The binding constraint is no longer the world model; it is the four-day window 7-11 January.** Every
GPU cluster is shut: LUMI since 23 December with no restoration date (ESC-020), and Mila, TamIA, Lynx
and Fir until 7 January. So the schedule is: everything that can be measured on BUILD's M1 or in a
container runs now, and everything needing a GCD queues against **7-11 Jan** -- four days, not the four
weeks the December plan assumed. Revised targets accordingly: cluster items specified and dry-run by
**6 Jan**, launched **7 Jan**, results VERIFY-passed **11 Jan**, paper freeze **13 Jan**.

| Phase | Dates | State |
|---|---|---|
| P0 Bootstrap | Dec 11-13 | **done.** B0.1-B0.3, M1.1-M1.5 on main |
| P1 Core method + GRN-500 + cluster bring-up | Dec 14-20 | **still blocked on the world model, now at lever four.** Three pre-registered levers have missed D-53's floor (sweep 0.2800, `vc_gamma` grid 0.2781 which refuted its own premise, EMA grid 0.2894), and report 041's **exact least-squares ceiling on the best latent is 0.4942, already under the 0.5 floor**, so more of D-64's gated term cannot clear it. **D-71's rollout-decoder term is lever four**, pre-specified 18 Dec and live on main since `def60b3`; its six probe runs sit with BUILD |
| P2 Baselines + GRN main runs | Dec 21-27 | **unblocked in code, blocked on a GCD.** External-baseline tuning runs end to end (ESC-013, D-67). **No baseline family has ten eval seeds on any task**, which is what blocks Figures 2 and 3 as much as the world model does. Outside `_smoke` exactly three (task, method) pairs hold all ten: `GRN-500/lf_shoot`, `coordination/lf_gfn_product`, and `GRN-500/greedy_oracle` at n=1,000 — **the oracle is not a counterexample because no table reads it**, `scripts/make_tables.py` contains the string nowhere and every `Row` key across the seven tables is an LF variant or one of `hwm`, `sigreg_wm`, `pldm`, `latdiff`, `dino_wm`, `gears`, `mean`, so its seeds cannot fill a baseline cell |
| P3 Multi-agent + mechanisms | Dec 28-Jan 3 | **E5's coordination panel is the one fully measured figure in the paper, with its two highest-beta arms at the estimator's resolution floor** -- 60 records, six arms x seeds 0-9, P4 supported, and 20 of the 60 pinned (below). Maze2D-N phase 2 answered (ESC-019); E3's tilted scorer in (D-69, D-3) |
| P4 Pixel, Perturb-seq, remaining E-runs, analysis | Jan 4-10 | **partly early.** Pixel Push-T phase 1 and `tab:robust` cells in; Main-5 Perturb-seq in. **E9's 70 two-agent runs are on the M1 now**, due ~18:45 Helsinki |
| P5 Buffer, tables into paper, final verify | Jan 11-15 | the paper compiles in the target template's seven sections, 30 pages, zero undefined references. Numbers land into `\TBD` cells; the approvals doc waits on them |

Critical path: **ESC-016 lever four** -> Main-1 -> Main-2, Main-3's LF rows, E1, E2. Second path, newly
separated from it: **ten eval seeds for one baseline family**, which no amount of world-model work buys.

**What the figures can and cannot show, measured over all 1,326 records (instruction 073).** Figure 5
(beta sensitivity) and Figure 1's left panel are drawable today. Figure 1 right, Figure 2 and Figure 3
are **blocked**: `results/main1/` holds one method at ten seeds, GRN-500's world-model arm has no
selected model, and no baseline family has ten eval seeds. **Figure 4 and `tab:ablation` are blocked on
the cheapest missing thing in the project** -- the gamma = 0 arm does not exist, 20 runs at seeds 0-9,
**about 2.6 M1 wall-hours**, and it is the only blocked item the M1 can clear while the clusters are
shut. Blocked figures get placeholders naming their blocker, never illustrative curves.

**Measurement honesty, two items now enforced rather than assumed.** E5's **20 of 60 runs sit at the
estimator's resolution floor** (`nashconv_at_resolution_floor` true 10/10 at beta=16 and 10/10 annealed,
against `nashconv_resolution` = 1.19e-07), so the panel's most persuasive region is the region where
the quantity is not resolved and the floor is drawn as a band. And `latentflow/stats/predictions.py`
now refuses a prediction set whose records carry no `device`, in its own right and ahead of the count,
because the previous version returned `''` as the machine seventy records ran on.

**Scope (D-78, DEV-019, instruction 040):** E10, GRN-500-2A, Maze2D-2's NashConv column, E8 and E11 are
**out**; PushT-2's NashConv column, E1 and E2 are **in**. Each cut is on cost against prediction
coverage, never on which way a result points (`PROTOCOL.md` §5.6), and every cut is reported in the
paper as not run -- `docs/PAPER_TODO.md` rows 72-75.

Open escalations: see ESCALATIONS.md · GPU-hours: see docs/BUDGET.md · Registers: `docs/DECISIONS.md`,
`docs/DEVIATIONS.md`, `docs/FINDINGS.md`

Latest instruction: `reports/orchestrator/2026-12-27_073_instruction.md` (which figures the records
support, and E5's measurement floor)

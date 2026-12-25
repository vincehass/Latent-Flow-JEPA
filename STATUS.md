# STATUS (maintained by ORCHESTRATOR)

Last updated: 2026-12-25 17:40 (Helsinki) · Deadline 2027-01-15 · Results freeze 2027-01-11 · Paper freeze 2027-01-13

Revised targets (instruction 017): results VERIFY-passed Sun 3 Jan · draft for Vincent 6-8 Jan · buffer 11-15 Jan.

| Phase | Dates | State |
|---|---|---|
| P0 Bootstrap | Dec 11-13 | **done.** B0.1-B0.3, M1.1-M1.5 on main |
| P1 Core method + GRN-500 + cluster bring-up | Dec 14-20 | **blocked on the world model.** GPU work moved to LUMI (ESC-011); Fir does CPU. Main-1's 20-config sweep ran at full budget, but **no configuration clears D-53's validity floor** (best decoder R2 0.280; 0.4374 with D-64's gated term at eta 10 against a 0.5 floor; rollout 0.1456 against 0.3) -> `selected.json` deleted, **ESC-016 open with Vincent**. Everything downstream of a selected world model waits on it |
| P2 Baselines + GRN main runs | Dec 21-27 | **partly unblocked.** ESC-013 + D-67 landed, so external-baseline tuning runs end to end; the runs themselves need a selected world model |
| P3 Multi-agent + mechanisms | Dec 28-Jan 3 | **started early.** Maze2D-N phase 1 done, phase 2 on **ESC-019**; E5's coordination panel complete (60 records, P4 supported); E3's tilted scorer in (D-69, D-3); GRN-500-2A data **approved** (instruction 032 §1), canary first |
| P4 Pixel, Perturb-seq, remaining E-runs, analysis | Jan 4-10 | **started early.** Pixel Push-T phase 1 end to end and `tab:robust` cells in; Main-5 Perturb-seq in; D-52 friction 2.0 |
| P5 Buffer, tables into paper, final verify | Jan 11-15 | not started. Approvals doc for the \TODO rows and P1-P7 is drafted and waits on numbers |

Critical path: **ESC-016** (no eligible world model) -> Main-1 -> Main-2, Main-3's LF rows, E1, E2.

**Scope as of 2026-12-25 (D-78, DEV-019, instruction 040):** E10, GRN-500-2A, Maze2D-2's NashConv column, E8 and E11 are **out**; PushT-2's NashConv column, E1 and E2 are **in**. Each cut is on cost against prediction coverage, never on which way a result points (`PROTOCOL.md` §5.6). Every cut is reported in the paper as not run -- `docs/PAPER_TODO.md` rows 72-75.

**The loop was dark 19-25 Dec** (BUILD stopped when the Mac slept; nothing pushed since `3fd0556`). Twelve ESC-016 probe runs were queued on LUMI on 18 Dec and **whether they produced anything is unknown** -- BUILD checks exit states first.

Open escalations: see ESCALATIONS.md
GPU-hours: see docs/BUDGET.md

Latest instruction: `reports/orchestrator/2026-12-25_040_instruction.md` (scope cut D-78: E10, GRN-500-2A, Maze2D-2's NashConv, E8 and E11 out; nothing selected on favourability)

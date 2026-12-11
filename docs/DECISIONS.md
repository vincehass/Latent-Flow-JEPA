# Decisions only Vincent can make

BUILD uses the **default** below until Vincent answers, and records which default it used in its report. A default that would change a pre-registered element is not used; the item waits (E-5/E-7).

| ID | Decision | Needed by | Default if no answer | Answer |
|---|---|---|---|---|
| D-1 | GPU for the timing protocol. Appendix says "one NVIDIA V100 32GB"; Fir's GPUs are H100 (confirm with `sinfo`). | Dec 18 (pilot) | Time everything on one Fir H100 type and change the paper's hardware text to the GPU actually used (logged deviation). Grey preliminary times stay V100 and are replaced. | |
| D-2 | Fir account (`def-…`/`rrg-…`), allocation size, SSH key + MFA set up for non-interactive jobs from the M1 | Dec 13 | none — blocks all Fir items | |
| D-3 | E3 external prior: LLM model, version, prompt, output parsing — or drop E3 | Dec 28 | Main results use β0=0 (as the paper states). If no answer by Dec 28, E3 is reported as not run (needs Vincent's OK, E-5). | |
| D-4 | Pixel Push-T resolution (paper: 64×64, "TODO confirm") | Dec 28 | 64×64 RGB | |
| D-5 | External-baseline search ranges (HWM depth/macro length, SIGReg weight/#projections, PLDM planner; LatDiff steps {10,30} given) | Dec 21 | BUILD proposes ranges from each paper in `configs/methods/*.yaml` with citations; ORCHESTRATOR approves | |
| D-6 | GPU-h budgets for Main-4 and Main-5 (paper: TODO) | Dec 21 | BUILD proposes from pilot measurements | |
| D-7 | Is the preliminary (3-seed) codebase available to reuse? | Dec 13 | Implement from scratch from the paper | |
| D-8 | Data sources: Norman 2019 (GEO GSE133344, public), SERGIO (GitHub), MuJoCo (pip) — any licence constraint? | Dec 14 | Use the public sources; record versions/URLs in `docs/DATA.md` | |
| D-9 | Final paper text (abstract sentence, "Preliminary reading", P1–P7 verdicts) | Jan 12 | BUILD drafts from generated numbers only; Vincent approves | |

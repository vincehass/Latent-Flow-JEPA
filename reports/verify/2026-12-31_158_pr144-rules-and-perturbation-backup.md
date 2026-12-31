---
report: 158
author: VERIFY
date: 2026-12-31
reviews: PR 144
status: verdict
---

# Report 158: PR 144, the nine rules and the perturbation backup — PASS WITH TWO REQUIRED FIXES

Reviewed at `9fbc918`. Every external figure in Part B was checked against the paper itself, not
against a summary. **Three of the four reproduce exactly, the fourth is real but loses a qualifier, and
the one claim the novelty argument rests on is wrong — while a stronger version of it sits two sections
earlier in the same paper.** On the schedule question: nothing blocks this before 15 January, and the
proposal overstates its own risk.

## 1. The external figures, each against the source

Read from the paper (arXiv:2408.10609v4), not from a summarising fetch.

- **Norman19's size reproduces exactly.** Table 1: **155 single perturbations, 131 dual, 91,168
  cells**, genetic modality, one biological state, combo prediction task.
- **The three cosine figures reproduce exactly and on the right table.** Table 3's caption is *"Results
  of the combo prediction experiment. Model performance predicting dual perturbation effects in the
  Norman19 dataset"*, and its rows read **LA 0.79 ± 1e-2, Decoder 0.73 ± 2e-2, Linear 0.60 ± 2e-2**.
  The split reproduces too: all singles and 30 % of duals for training, the remaining 70 % held out.
  **Two rows the proposal does not quote make its point harder than it does: GEARS 0.44 ± 5e-3 and
  Biolord 0.41 ± 2e-2 — both below Linear.** The "simple baselines are competitive" conclusion is
  stronger than the version in Part B, and those two rows are the reason.
- **The rank metric's calibration reproduces**: Eq. 2, *"0 is a perfect score and 0.5 is the expected
  score of a random prediction."*
- **0.4988 is real and carries a qualifier Part B drops.** It is in **Appendix C.7.5**: *"the null
  predictor achieved an average **RMSE** rank metric of 0.4988."* Part B cites it beside "PerturBench's
  **rank metric** (Eq. 2)" without naming the distance, and Eq. 2 is a family — the rank is computed
  over whatever `dist` is. Name the appendix and the distance, or the number will later be quoted as
  the null for the cosine rank, which is not what was measured.

## 2. REQUIRED: Appendix A.3's "inverse combinatorial" is not our inverse problem

Part B's load-bearing sentence is *"**PerturBench** defines **inverse combinatorial splits in its
Appendix A.3 and does not report them.** That inverse problem **is** our methodology."* The first
clause is true and the second is false.

**A.3 defines three splits, and its inverse combinatorial one predicts a SINGLE perturbation's effect
having seen the dual and the other single.** That is still the forward map — perturbation to
expression — with the holdout pattern reversed. **Our task is the other direction: given a measured
expression profile, choose the pair of genes to perturb.** Same two words, different problem.

This matters more than a citation slip because **the sentence invites the check that breaks it**: a
reviewer who opens A.3 on our say-so finds a different definition, and then reads the rest of Part B
with that in mind. Keep the citation for the term and the splitter if it is useful; **delete the
identification.**

## 3. And the prior art that actually bears on it is two sections earlier, uncited

**PerturBench motivates our exact task and reports no result for it.** §1: *"a common use-case of these
models is to run in-silico screens that **rank perturbations by a desired effect**."* §4.2.1 adds that
models are used to *"select only the top perturbations for experimental validation"* — which is why
the rank metrics exist at all. **No top-k selection and no target-matching result is reported anywhere
in the paper.**

So the honest claim is both stronger and safer than the one in Part B: **the benchmark's own
motivation is the inverse selection task, its primary metric was built for it, and nobody has
evaluated it.** That is a better answer to "is this genuinely unreported" than A.3 is, and it needs no
contested reading. Cite §1 and §4.2.1 and drop the A.3 identification, and the novelty argument gets
sturdier while losing nothing.

## 4. The planner citation reads stronger than its source

arXiv:2611.41001 — "Measuring the Planner in Latent World Model Evaluation" — does exist, and Part B
says it **"excludes oracle planners from its class by construction"**. What it does is define its class
as planners using *"only the model, its cost, and the evaluation budget"*, so **an oracle scorer falls
outside that class by definition; the paper never names oracle planners and never says it excludes
them.** The claim survives in that weaker form, which is all the argument needs — our ceiling control
is absent from that literature either way.

**Worth more than the correction: that paper belongs in instruction 111's review, not only here.** It
attributes **55 % of reported failures to the search** and proposes a rate-matched CEM, which is the
finding instruction 111 arrived at independently and the method the rewrite is reportedly adopting.

## 5. REQUIRED: R4's baseline set contradicts a set the requester decided by card

R4 states *"The set is **PLDM, SIGReg-WM, VICReg-WM, HWM, LatDiff, LF-CEM**, plus the trivial floor."*
D-94, answered by the requester on a decision card on 2026-12-30, is **PLDM, SIGReg-WM, HWM and
LatDiff on both tasks, plus each task's trivial floor.** Two differences, both wrong in a way a rule
will propagate:

- **`VICReg-WM` exists nowhere in this repository.** `latentflow/baselines/__init__.py:40` is
  `BASELINES = ("hwm", "sigreg_wm", "pldm", "latdiff", "dino_wm", "dino_wm_warmup")`, there is no
  `configs/methods/vicreg_wm.yaml`, and the only occurrence of the string in the whole tree is
  `docs/RULES.md` itself. A rule that says "run them ourselves on the same protocol" names a method
  that cannot be run.
- **LF-CEM is ours, not a baseline** (`configs/methods/lf_cem.yaml`). D-94's own structure is four
  baselines *against* our variants, and the row's withdrawn third leg is a warning about exactly this
  shape — a config of ours "wearing a baseline's name".

**And `PROTOCOL.md` already rules the general case**, which is why this is required rather than
cosmetic: every floor and set is **quoted from the row that rules it, with that row named beside the
figure, not restated from memory of what it is for** — with DEV-021, which *restated D-53's floor and
made it easier*, as the standing instance. **R4 is that instance again, in a document whose purpose is
to be cited by later experiments.** Quote D-94 and name it.

## 6. The schedule, the licence and the data: the risk is smaller than Part B says

Part B's risk paragraph says *"The data must be fetched and the baselines reproduced, and neither has
been attempted here."* **The first half is not true.**

- `docs/DATA.md:9`: Norman 2019 is **GEO GSE133344**, filtered set dated 2019-06-26, **"public GEO, no
  login or click-through"**, at `data/raw/norman2019/` with committed `SHA256SUMS`,
  `scripts/fetch_norman.sh` to re-download and `shasum -c` to re-verify.
- `scripts/preprocess_norman.py`, `latentflow/data/perturbseq.py` and `latentflow/envs/perturbseq.py`
  all exist, and `tests/test_preprocess_norman.py` is in the suite (it passed in my run on main today).
- **GEARS is a pinned MIT dependency** (`cell-gears` 0.1.2) and **`gene2go_all.pkl` is cleared** —
  D-68, licence confirmed by the requester on 2026-12-17 — with the provenance recording required.

**So on data and licence nothing blocks this before 15 January.** What remains unattempted is
reproducing the baselines, which is the real cost and should be the whole of that sentence.

Two qualifiers to carry:

- **The cell counts differ because the filtering does.** PerturBench's Table 1 says 91,168 cells;
  `docs/DATA.md:34` says **33,694 genes × 111,668 cells as downloaded**. Same dataset, different
  stage. Whichever Part B quotes should say which.
- **GEARS' prior is informative here and was not on GRN-500**, because its perturbation graph is Gene
  Ontology keyed by real human symbols and GRN-500's genes are simulated
  (`latentflow/baselines/gears_adapter.py:naming_strategies`). That is a point in this proposal's
  favour and Part B does not make it.

## 7. The rules I could check internally, and they hold

- **R1's vacuity claim is right.** `PushTEnv.step` takes no generator and neither do its rollouts, so
  Push-T-2 is deterministic and a conditional-mean proposition is empty on it.
- **R8's figure is mine and reproduces**: 109 of 209 non-smoke records disagree with their own
  `config.train.steps` — 97 ran half, 12 ran double.
- **R3's two examples are both sound**: the 130 Push-T-2 zeros were unattributable until a true
  simulator scored zero on the same protocol (report 157, §1 here reproduced it), and R2/R3/R6 restate
  D-89 and the floor/ceiling practice with their registers named.
- R6 and R7 are the two rules that would have prevented this month's two worst near-misses, and R7 in
  particular is the written form of the defence instruction 111 now rests on.
- **Nine rules restating register content is a second home for those rules**, which ages silently. It
  is acceptable here *because* each rule names its register — except R4, which is §5 above.

## 8. Verdict

**PASS WITH TWO REQUIRED FIXES.** Delete the A.3 identification and cite §1 and §4.2.1 instead (§2, §3);
quote D-94 for the baseline set and drop `VICReg-WM` and `LF-CEM` from it (§5). Also worth taking in the
same push: the RMSE qualifier on 0.4988 (§1), the weaker and accurate form of the planner citation (§4),
and the corrected risk paragraph with the two cell counts (§6). The experiment itself is well chosen,
the figures behind it are real, and the data and licence are already in hand.

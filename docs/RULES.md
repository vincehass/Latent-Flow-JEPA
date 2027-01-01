# RULES — what every experiment in this project must declare before it runs

Asked for by the requester, 31 December 2026: *"all of our experiments must have
baselines/benchmarks ... please find a good structure way to do this ... I need good experimental
analysis backed by our theory."* These are standing rules. `PROTOCOL.md` still wins where the two
disagree.

## Part A — the ten rules

**R1 — Name the claim and the condition it bears on.** Every experiment states which of the two
planning conditions it tests: **(I)** the cost reflects the true distance, **(II)** the model ranks
like the world. It also states **on which task the theory is non-vacuous**. Our conditional-mean
proposition needs stochastic dynamics, so it is **empty on PushT-2**, which is deterministic. An
experiment on a task where the theory says nothing may not be reported as evidence for the theory.

**R2 — Declare a floor: the same protocol with a scorer that carries no information.** A result that
does not clear its floor is not a result. The floor is run under the arm's own protocol, budget and
proposals, with only the scorer replaced.

**R3 — Declare a ceiling: the same protocol scored by the true model or the measured outcome.**
Without it, a zero cannot be attributed. This is the rule that was missing all month: **PushT-2's 130
zeros were unattributable until a true simulator scored zero on the same protocol**, and GRN-500's
`1.232` was unattributable until a true-model ladder showed blind search never beats its start.
A ceiling is cheap next to the training it interprets and it is never optional.

**R4 — Name the baselines and run them ourselves on the same protocol, budget and seeds.**
**The set is not restated here. It is whatever `docs/DECISIONS.md` D-94 says**, decided by the
requester on a card: *"PLDM, SIGReg-WM, HWM and LatDiff on both tasks, plus each task's trivial
floor"* — and D-94 also rules DINO-WM out on state observations. Quote that row, never a second copy
of it; a restated list ages silently, and the first draft of this rule already proved it by inventing a
**VICReg-WM** that does not exist here (VICReg appears only as a term *inside* PLDM and HWM, with no
config of its own) and by listing **LF-CEM**, which is one of ours, as a baseline. **Never write that
a published method fails on our tasks** — our SIGReg penalty was numerically inert below its bandwidth
(ESC-022/F-20), so our numbers bound *our implementation* and nothing else.

**R5 — Fix the planner on the true model before any learned model is scored, then freeze it.** Every
method gets identical planner settings. Tuning a planner after seeing a learned model's score makes
the comparison unreadable.

**R6 — Write the pass rule before any model is scored (D-89).** Paired per seed and per episode,
intervals reported, no magnitude threshold, and the outcome of each possible result stated in advance.

**R7 — Report the superseded protocol beside the new one.** When a protocol is replaced, the old
column stays in the table. Dropping an evaluation after seeing its result is the first thing a
reviewer looks for, and the old column is usually the evidence that the new one was needed.

**R8 — State the budget in a unit comparable across methods** — imagined sub-steps or rollouts, not
wall-clock — and report the budget **executed**, read from the trace, never the budget configured
(F-17: 109 of 209 records disagree with their own `config.train.steps`).

**R9 — Every number carries its qualifier**: revision, population, episode set, and the scale it was
measured at. Two readings of one field are not two instruments.

**R10 — Declare the strongest DEGENERATE policy: one that ignores the state, the dynamics, or both.**
R2 asks whether the scorer does anything and R3 asks whether a perfect model could succeed. **Neither
asks whether the task needs a model at all**, and that is the gap both of this project's two worst
surprises fell through.

A degenerate policy is any that reaches the metric without modelling the dynamics: a constant action
or action list, the best single action applied every step, a policy conditioned only on the goal, or
the training data's own behaviour replayed. **Run the strongest one you can construct, with the true
simulator if that is what it takes to construct it** — it is a control, not a competitor, exactly as
the random-plan control is.

**The measurement that forced this rule (F-31).** On GRN-500 a **constant five-gene plan consulting no
state**, picked by one 501-action scan at a single episode, scores **0.6536** on the validation
construction against that graph seed's **own greedy oracle at 0.6548** — a match to **0.0012 at a
five-hundredth of the cost**. **So on that construction every score between 0.6536 and 0.6548 is beaten
outright by a lookup table**, and an arm landing there clears R2 and sits respectably below R3's ceiling
while having shown nothing. **R2 and R3 were both satisfied and both blind to it.**

**No floor figure appears in that sentence, and its absence is the rule working.** An earlier draft wrote
"the task's floor is 1.2362 and its ceiling 0.6548", which **pairs a floor measured at `eval_seed` 12345
with no split against a ceiling measured on the validation construction** — exactly what the next
paragraph forbids, two paragraphs before it forbids it. **There is no committed random-plan figure on the
validation construction**, every such record carrying `eval_seed` 12345 and no `split_file`, so the honest
move is to make the argument without a floor rather than to borrow the nearest one. The argument does not
need it: the oracle and the lookup table are both on the validation construction and bracket the claim by
themselves.

**Two conditions on how the comparator is quoted, each earned the same day.** It is **recomputed on the
arm's own construction, target and split**, never carried across: the same control reads 0.5977 at one
target and 0.6536 at another, a gap of 0.056 wide enough that a hard number from the wrong construction
can fail an arm that beat every comparator on its own. And the claim it licenses is bounded by what the
policy is *given*: ours needs no state and no dynamics but does need the target, since the winning
genes differ per target with no overlap — so it shows the task is solvable without modelling dynamics,
not that it is solvable knowing nothing.

**What a failure against it means, and this is why the rule is worth its cost.** An arm below the
degenerate policy is doing something a lookup table cannot. An arm above it has not yet shown that
anything it learned about dynamics was used. Neither verdict is available from R2 and R3 alone, and
**this control is minutes of compute against the hours or GPU-days it qualifies.**

## Part B — the proposed backup experiment: inverse combinatorial perturbation planning

**Why this one.** Our methodology is *planning a set of interventions to reach a target state*: the
map runs from a desired expression profile **to** a choice of perturbations. The single-cell literature
benchmarks the **forward** map — given a perturbation, predict the expression.

**A correction worth keeping, because the first draft of this section rested on it.** I wrote that
**PerturBench** ([arXiv:2408.10609](https://arxiv.org/abs/2408.10609)) defines "inverse combinatorial
splits" in Appendix A.3 that are our problem. **They are not.** A.3 predicts the effect of a *single*
perturbation having seen the dual and the other single — **still the forward map, with the holdout
reversed.** Same words, different problem. Verified against the paper.

**The real gap is simpler and survives checking.** PerturBench motivates itself with in-silico screens
that *rank perturbations by a desired effect* and with *selecting top perturbations for experimental
validation*, and then **reports no target-matching result at all**: every metric it defines —
cosine LogFC, RMSE, the rank metrics, MMD, DEG recall — scores a **predicted expression profile against
an observed one**. None scores a **chosen perturbation against a target**. So the inverse map is the
benchmark's stated motivation and its unmeasured quantity.

**Task.** On **Norman19** (Norman et al., combinatorial Perturb-seq: 155 single and **131 dual**
perturbations in K562, 91,168 cells; PerturBench Table 1), hold out dual perturbations as
PerturBench's combo split does — train on all singles and 30 % of duals, hold out the remaining 70 %.
Then **invert the task**: given a held-out dual's measured expression profile as the target, choose
which pair of genes to perturb, from the ~11,900 pairs that 155 singles admit.

**Why it gives an edge rather than another table.** It supplies the three things our synthetic tasks
had to be rebuilt to provide, and supplies them from measured data:

- **A real ceiling.** The 131 duals were *measured*, so ranking candidates by their measured outcome
  is the true-model scorer — RULES R3 satisfied from data rather than from a simulator.
  **arXiv:2611.41001's planner class is model-only, so an oracle is outside it by definition and the
  paper never discusses one**; state it that way rather than as a deliberate exclusion.
- **A real floor.** Random choice among candidate pairs, which PerturBench's **rank metric** already
  calibrates: 0.5 is random and 0 is perfect. Their calibration check is **Appendix C.7.5**, where a
  *randomly initialised Latent Additive* null scored **0.4988** on the **RMSE** rank metric over ten
  experiments — one member of the Eq. 2 family, not the family.
- **A published competitive-baseline result to test against, and it is sharper than I first wrote.**
  On Norman19 combo prediction, **Latent Additive reaches cosine 0.79 and Decoder 0.73 against
  Linear's 0.60** — and **GEARS scores 0.44 and Biolord 0.41, both *below* the linear baseline**.
  PerturBench concludes most dual effects are close to linear and that simple baselines are
  competitive at a fraction of the cost. **That is the forward-problem twin of our random-plan
  control**, and whether it survives inversion is open.

**Baselines, all on the same protocol (R4).** **GEARS** (Norman19 is its own benchmark), **CPA**,
**Biolord**, **SAMS-VAE**, **Latent Additive**, **Decoder-only**, **Linear** — PerturBench implements
every one — plus our world-model arms and the R2 floor.

**Metrics (R9).** PerturBench's **rank metric** (Eq. 2) as the primary quantity, because it is already
calibrated against random; **cosine LogFC** and **DEG recall** of the top 20 differentially expressed
genes as supporting; **energy-distance MMD** for distributional agreement. Report paired per held-out
dual, with bootstrap intervals.

**Cost.** Norman19 is **91,168 cells**, the smallest dataset in the benchmark. The linear and additive
baselines are minutes on CPU; CPA and Biolord are hours on one GPU; GEARS is the heaviest and has
published code on this exact dataset. **The inverse evaluation itself is nearly free** — scoring
~11,900 candidate pairs per target is a matrix operation, not a simulation, which is the opposite of
our GRN-500 situation where the ceiling costs 3.6 minutes an episode.

**Risks, corrected downward after checking what we already hold.** The first draft said the data must
be fetched; it is already here. `docs/DATA.md` records **GSE133344** with per-file checksums, the
filtered barcode matrix GEARS takes, and D-68 settled the `gene2go` licence question. **Only the
baselines remain to reproduce.** One count to carry: **91,168 cells in PerturBench's Table 1 against
111,668 as downloaded** — different filtering, and any comparison must say which.

What does remain: **there is no published target-matching number to check ours against**, precisely
because the quantity is unmeasured; and if dual effects really are close to additive, a linear inverse
may be hard to beat — **which is a result worth reporting under R7, not a reason to avoid the
experiment**, and the GEARS and Biolord rows above suggest the deep models have no head start.

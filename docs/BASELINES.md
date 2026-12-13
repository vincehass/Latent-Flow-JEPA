# External baselines: what each one is, and where its search range comes from

Item **M2.1**. This is BUILD's **D-5 proposal**: `app:impl` says the external baselines'
"method-specific settings (HWM hierarchy depth and macro-action length, SIGReg weight and number
of projections, PLDM planner, LatDiff denoising steps ∈ {10,30}) are tuned in ranges taken from
the respective papers \TODO{list ranges}". This file lists them, with the section or table each
one comes from, so the appendix's `\TODO` can be filled from a citation rather than from memory.

**Status: D-5 approved by ORCHESTRATOR 2026-12-12 (instruction 009), subject to VERIFY on #9.**
The ranges below are approved for Main-1 tuning on the condition that VERIFY confirms each cited
source while reviewing #9. Every range marked a BUILD proposal also has its own line in
`docs/DEVIATIONS.md` DEV-003 and in `docs/PAPER_TODO.md`.

Nothing here is a number anyone measured in this repo. Every value is either **quoted from the
source paper** or marked **BUILD proposal**, which means the paper does not state a range and one
had to be chosen; those are the rows ORCHESTRATOR is being asked to rule on.

## Provenance, honestly

The four papers were read from arXiv. Where a value appears in the paper's own running text it is
marked **verbatim**. Where it appears only in an appendix or a table that was read through a
model-extracted summary rather than as source text, it is marked **table (unverified)**: the
value is reproduced as the summary gave it, and it must be checked against the PDF before it is
quoted in the paper. The distinction is kept because the rule against inventing numbers applies
to numbers read carelessly as much as to numbers made up.

That caution earned its keep. VERIFY report 012 checked these markers against the papers and
found PLDM's citations wrong -- wrong tables, and one coefficient in no table at all. Rows VERIFY
confirmed now say **verified by VERIFY report 012**; PLDM's coefficient rows say
**through a summary, unverified** and are BUILD proposals in full, because neither agent has
opened Tables 13-18. A third marker would be dishonest here: "two readers agree" is not the same
as "the PDF says so" when both read the same extraction.

| system | source | arXiv |
|---|---|---|
| HWM | Zhang et al., *Hierarchical Planning with Latent World Models*, CoRL 2026 | 2604.03208 |
| SIGReg-WM | Maes et al., *LeWorldModel: Stable End-to-End JEPA from Pixels* | 2603.19312 |
| PLDM | Sobal et al., *Learning from Reward-Free Offline Data* | 2502.14819 |
| LatDiff | Ding et al., *Diffusion World Model* | 2402.03570 |

## What is shared, and why that is the whole point

Every baseline is a subclass of `latentflow/models/world_model.py:WorldModel`, so the encoder, its
width and depth, the action embedding, the linear read-out `D`, the dataset, the optimiser, the
batch size, the learning-rate schedule, the tuning budget (20 configurations) and the evaluation
episodes are **identical** to every other method's. `app:impl` asks for exactly this
("re-implemented with our encoder size and the same search budget"), and `prompts/BUILD.md` §4
makes it a protocol rule. `tests/test_baselines.py::test_every_baseline_shares_our_encoder_and_read_out`
compares the state-dict shapes so that the claim cannot quietly stop being true.

What each baseline changes is its **objective** and its **planner**, which is what its paper is
about.

---

## SIGReg-WM (`maes2026lewm`)

**Objective** (Sec. 3.1 eqs. 2–3, 6; App. A — verbatim): `L = L_pred + λ·SIGReg(Z)` with
`L_pred = ‖ẑ_{t+1} − z_{t+1}‖²` under teacher forcing, and
`SIGReg(Z) = (1/M) Σ_m T^(m)`, `h^(m) = Z u^(m)` with `u^(m)` uniform on the sphere, `T^(m)` the
Epps–Pulley statistic `∫ w(t)|φ_N(t;h^(m)) − φ_0(t)|² dt`, `w(t) = exp(−t²/2λ_w²)`, trapezoid
quadrature on nodes uniform in `[0.2, 4]`.

**No EMA and no stop-gradient** (Sec. 3.1, verbatim): "We do not employ stop-gradient,
exponential moving averages, or additional stabilization heuristics."

**Planner** (App. B, verbatim): "a CEM solver with 300 sampled action sequences per iteration and
perform 30 optimization steps. At each step, the top 30 candidates are selected as elites."

| setting | published | proposed range | source |
|---|---|---|---|
| SIGReg weight λ | 0.1 (verbatim, Sec. 3.1) | {0.01, 0.09, 0.1, 0.2} | App. G Fig. 16: "above 80% across λ∈[0.01,0.2], peaking near λ=0.09" (table, unverified). The paper tuned by bisection, not on a grid, so the **grid is a BUILD proposal** spanning the published interval. |
| projections M | 1024 (verbatim, Sec. 3.1) | {256, 1024} | Sec. 4.3 / App. G Fig. 15, which ablates M ∈ {64, 256, 512, 1024} (verified, VERIFY report 012). Both our values are published ones, so this is **not** a BUILD proposal — an earlier version of this row called the lower end one, on the belief that the ablated values were not printed. |
| quadrature nodes | grid `[0.2, 4]` (App. A); App. G Fig. 15 ablates knots ∈ {4, 8, 12, 17, 32} (verified, VERIFY report 012) | fixed at 32 | not tuned: it is a quadrature resolution, not a model choice. 32 is the top of the published ablation, so the fixed value is a published one. |
| bandwidth λ_w | 0.1 (verbatim, Sec. 3.1) | fixed | the paper gives one value and does not ablate it. |

---

## PLDM (`sobal2025pldm`)

**Objective.** VERIFY report 012 found this section's objective wrong in two ways, and the
corrected form is below. v2 App. C.1.1, **verbatim**:

> L_JEPA = L_sim + α L_var + β L_cov + δ L_time-sim + ω L_IDM

**Five terms.** An earlier version of this file and of `latentflow/baselines/pldm.py` had a sixth,
`λ L_time-var`, which no version of the paper has. It is gone.

`L_sim`'s norm **changed between versions**, which is why the first implementation had it
unsquared:

| version | verbatim LaTeX | norm |
|---|---|---|
| v4, eq. (3) | `\sum_k\sum_t\frac{1}{N}\sum_b\|\hat{Z}^{k}_{t,b}-Z_{t,b}\|^{2}_{2}` | **squared** |
| v2, eq. (3.3) | `\mathcal{L}_{sim}=\sum_k\sum_t\frac{1}{N}\sum_b\|\hat{Z}_{t,b}-Z_{t,b}\|_{2}` | not squared |

We follow **v4**, the latest, and
`tests/test_baselines.py::test_pldms_similarity_loss_is_a_squared_l2_norm_following_v4` pins it.
`docs/PAPER_TODO.md` records the version difference, because a reader comparing our PLDM row
against v2 would otherwise see a norm that does not match the equation in front of them.

Two further details of the published objective are **ambiguous in the source**, and we follow the
formula rather than the prose in both cases. Neither is a free choice we made; both are
disagreements inside the paper, flagged in `docs/PAPER_TODO.md` so the write-up does not state
either half as settled:

* `L_var`'s axis. The verbatim formula is
  `(1/(HD)) Σ_t Σ_j max(0, γ − sqrt(Var(Z_{t,:,j}) + ε))`. Inside `Var`, `t` and `j` are both
  bound by the sums, so the free index is the **batch** — the variance is over `b`. The v2 prose
  says "apply variance objective across the time dimension", which its own formula contradicts.
  We take the batch axis, as the formula gives it.
* `L_cov`'s square. The rendered formula `(1/H) Σ_t (1/D) Σ_{i≠j} [C(Z_t)]_{i,j}` shows no
  square — but the transpose inside `C` does not render either, so superscripts have been lost in
  extraction. A signed sum of covariances is unbounded below and is not a loss, so the squared
  form, VICReg's, is the only reading that defines one. We square it.

`γ` and `ε` inside the variance hinge have no stated value in either version; we use VICReg's own
1 and 1e-4, shared with every other method through `WorldModel.vc_loss`.

`L_IDM` is a norm on a **continuous** action in the paper. GRN-500's action is a choice of one
gene, so it becomes a cross-entropy over the categorical action — DEV-003.

**Planner** (v2 Sec. 3.3, verbatim): "In all our experiments with PLDM, we use MPPI for planning."

**Coefficients: nobody here has read the tables.** VERIFY report 012 was also right that this
section cited the wrong tables. The per-dataset coefficients are in **App. J.2 Tables 13–18**, not
the Tables 9–12 cited before. More importantly, *neither BUILD nor VERIFY has read Tables 13–18
as source text* — both read them through a model-extracted summary, which is how the wrong table
numbers and an `ω` of 1.0 that is not in them got here in the first place. So the whole
coefficient block below is marked **BUILD proposal**, and no value in it may be quoted in the
paper as published until someone opens the PDF. That is `docs/PAPER_TODO.md` row 19, and it is the
one row in this file that blocks a citation rather than a range.

| setting | values the summary reports | proposed range | source |
|---|---|---|---|
| α (`L_var`) | Two-Rooms 2.2–5.0, PointMaze 35.0–54.5, Ant 26.2 | {2.2, 4.0, 26.2, 54.5} | Tables 13–18, **through a summary, unverified**. The paper reports per-dataset values and no search range, so the grid is a **BUILD proposal**: the span's end points plus one value per environment. **2.2 is the low end of a span, not a setting any table gives** (instruction 010 §2). |
| β (`L_cov`) | Two-Rooms 6.5–13.0, PointMaze 12.0–15.5, Ant 0.5 | {0.5, 6.9, 12.0, 15.5} | as above, BUILD proposal. |
| δ (`L_time-sim`) | Two-Rooms 0.19–0.90, PointMaze 0.1, Ant 8.1 | {0.1, 0.24, 0.75, 8.1} | as above, BUILD proposal. **0.24 appears in no table at all** — it is an interior point BUILD chose between 0.1 and 0.75 (instruction 010 §2). |
| ω (`L_IDM`) | Two-Rooms 0, PointMaze 5.2–5.4, Ant 0.58 | {0.0, 0.58, 5.4} | as above, BUILD proposal. The default is **0**, Two-Rooms' value, which switches the IDM term off; the 1.0 cited here before is in no table. |
| MPPI temperature | 0.005 (Two-Rooms), 0.0025 (PointMaze, Ant) | {0.0025, 0.005} | as above. Both reported values. |
| MPPI samples | 500 | fixed at 500 | as above. |
| MPPI horizon | 16 | fixed at GRN-500's horizon | as above. |
| replanning interval k | 4 | reused as MPPI's refinement count | **verbatim**, v2 App. C.1.4: "We set the planning-frequency (·) in MPPI to k=4 for this environment" (PointMaze). GRN-500's episode is planned once, so it becomes the refinement count. |
| MPPI noise σ | 5 | **not applicable** | σ is a continuous-action noise scale. See the deviation below. |
| proposal mixing | — | {0.0, 0.1, 0.3} | **BUILD proposal**: the discrete stand-in for σ. No paper value exists. |

**Stability.** PLDM trains stably on GRN-40 at the Two-Rooms coefficients and at both PointMaze
α values: relative end-point error 0.8276 at α = 4.0, 1.6237 at α = 35.0, 1.5794 at α = 54.5
(`reports/build/2026-12-12_015_M2.1.md` §4). An earlier version of this paragraph said PLDM was
"not reliably stable" at α = 4; that was a mis-attributed result — the diverging baseline was
LatDiff, and the measured PLDM numbers above never showed it. The three
`results/_smoke/pldm-probe-alpha*/` records those numbers come from were written under the
six-term objective and are **superseded** by §10 of the report; they are kept because a smoke
record is evidence of what ran, not a result.

---

## HWM (`zhang2026hwm`)

**Objective** (Sec. 2.1 eqs. 1–3, verbatim): `L = γ_tf L_tf + γ_roll L_roll` with
`L_tf = (1/(T−1)) Σ_k ‖ẑ_{k+1} − z_{k+1}‖₁` and
`L_roll = Σ_{j≥2} ‖F(a_{1:j}; z_1) − z_{j+1}‖₁` — **L1** norms, over a two-level model that shares
one latent space, with macro-actions from an encoder `A_ψ` (App. A.4: "an MLP to encode primitive
chunks into an 8-D macro-action").

**Planner** (App. B): hierarchical CEM (Franka, Push-T) or hierarchical MPPI (Maze); macro-action
proposals initialised from a FIFO buffer of the most recent 4096 macro-actions and clipped to its
2 %/98 % per-dimension quantiles at every iteration.

| setting | published values | proposed range | source |
|---|---|---|---|
| hierarchy depth | 2, everywhere | {flat, 2-level} | Sec. 2. The paper reports **no depth sweep**, so `app:impl`'s "hierarchy depth" is searched over the only two configurations the paper instantiates; `macro_length = 1` is the flat model. |
| macro-action length | Franka 0.33–4 s with N=3 waypoints; Push-T 25–70 steps, N=5; Maze 60 steps, stride 10, 7 waypoints (App. A.2–A.4) | {1, 2, 3} | **BUILD proposal, forced by the task**: GRN-500's horizon is 5 (`app:tasks`), so no published segment length has a literal analogue. The paper's waypoint counts N ∈ {3,5,7} and its Maze stride ablation (Table 14: strides 6, 8, 10, 12, 14 → 4–10 waypoints) are a *ratio* of segment to stride; {1,2,3} is the whole feasible range at horizon 5. |
| macro dimension | 4 (Franka, Sec. 3.1), 8 (Maze, App. A.4) | {4, 8} | both published values. |
| γ_tf, γ_roll | (1,1) Franka low level; (1,0) Push-T; (0,1) Maze (Tables 6–8, verified by VERIFY report 012) | γ_roll ∈ {0, 1} | the published combinations. **On GRN-500 the two coefficients act identically** — see the deviation below. |
| CEM population / iterations / elites | High 900/20/10, Low 300/30/10 (Table 10, Push-T d=25, verified by VERIFY report 012) | fixed | the published hierarchical-CEM column. |
| variance EMA | 0, 0.8, 0.9 across the Push-T distances (Table 10, verified by VERIFY report 012) | {0.0, 0.8, 0.9} | all published values. |

---

## LatDiff (`ding2024diffusion`)

**Objective** (Sec. 3, verbatim): DDPM with ε-prediction,
`E‖ε_θ(x^(k), k, (1−b)y + b·∅) − ε‖²`, classifier-free guidance, cosine noise schedule (App. A).
One query predicts the whole future (Sec. 4.2, verbatim: "DWM makes long-horizon predictions in a
single query"), which is the claim the baseline tests, and which
`tests/test_baselines.py::test_latdiff_predicts_the_end_latent_in_one_query_whatever_the_horizon`
holds it to.

| setting | published values | proposed range | source |
|---|---|---|---|
| denoising steps K | **K = 5 train, N = 3 inference** (Sec. 5, verbatim); ablated K ∈ {5,10,20,30,50,100} (App. E.3, verified by VERIFY report 012) | **{10, 30}** | fixed by `app:impl`, not by BUILD. Both are inside the paper's sweep but neither is its default — flagged in `docs/PAPER_TODO.md`. |
| inference steps N | N = ⌊r·K⌋, r ∈ {0.2,0.3,0.5,1.0} (App. E.3, verified by VERIFY report 012) | {6, 9, 15, 30} at K = 30 | the published ratios. |
| null-conditioning p | 0.25 (App. A, verified by VERIFY report 012) | fixed | one published value. |
| sampling temperature | 0.5 (App. A, verified by VERIFY report 012) | fixed | one published value. |
| guidance weight ω | listed as a hyperparameter in Algorithm 2; **value not stated** | {1.0, 1.5, 3.0} | **BUILD proposal**: 1.0 is plain conditioning, and the range covers the usual classifier-free settings. |
| EMA decay | 0.995 every 10 iterations (App. A, verified by VERIFY report 012) | fixed | one published value. |

---

## Deviations, with the reason each one is forced

Each of these is also an entry in `docs/DEVIATIONS.md`, which is where the rule says they must be
before any result that depends on them is used.

1. **Every baseline keeps our linear read-out `D`, at the shared weight η.** None of the four
   papers has a use for it; `prop:endpoint`(c)'s reward `R̂ = exp(−‖Dẑ_T − x*‖²)` does, and
   without it no baseline could be scored on any `tab:grn` column. Given to all four on the same
   terms, trained on the detached end embedding exactly as ours is.

2. **`L_sim`/`L_tf` is supervised at the end point only.** GRN-500's dataset is start–end pairs
   (`app:tasks`), so there is no intermediate observation for anyone. This bites hardest on HWM,
   whose hierarchy is therefore trained through the end point alone and whose γ_tf and γ_roll
   become the same knob on this task (held by
   `test_on_start_end_data_hwms_two_loss_coefficients_act_identically`). On GRN-500 HWM's
   hierarchy is a **planning-time** structure. Maze2D and PushT (M3.1) carry full trajectories,
   where the distinction is the paper's and the hierarchy is trained as published.

3. **MPPI's σ has no categorical analogue.** GRN-500's action is a choice of one gene out of
   `n_genes + 1`. MPPI's proposal distribution and its exponentially weighted update carry over
   unchanged; its Gaussian noise scale does not. Rather than invent a transform of σ = 5, the
   exploration width becomes its own searched hyperparameter (`explore_mix`), flagged as a BUILD
   proposal. The alternative — dropping PLDM on every discrete task — would change `tab:grn`,
   which is an E-5 escalation, not a choice BUILD can make.

4. **LatDiff is given a planner, because its paper has none.** DWM trains a critic for an
   offline-RL actor — the paper's diffusion model replaces the critic's value estimate and
   leaves the actor's own objective alone (`ding2024diffusion` Sec. 4.2; an earlier version of
   this file quoted a sentence to that effect as verbatim, and VERIFY report 012 could not find it
   in v2, so it is given here as a paraphrase) — from
   reward-labelled data. GRN-500 is reward-free and goal-conditioned, so no such actor exists.
   LatDiff therefore gets LF-CEM's planner at LF-CEM's published settings, which leaves the
   diffusion world model as the only thing that differs between the two rows — the cleanest
   reading of "external systems are compared as systems".

5. **LatDiff predicts the end latent, not a state–reward sequence.** The paper's `x^(0)` is
   `(r_t, s_{t+1}, r_{t+1}, …)` over T = 8 observation-space steps conditioned on a return-to-go.
   Our data has no reward and no intermediate observation, so the one-query target is `z_T`, in
   the latent space every other method predicts in, conditioned on `z_0` and the whole plan. The
   claim under test — one query versus step-by-step composition — is preserved exactly.

6. **SIGReg-WM and PLDM have no EMA target encoder, so their end-point metric is measured
   against their own target.** `WorldModel.prediction_target` is the hook; without it
   `end_point_metrics` would score them against an EMA copy they never read, and D-18's tuning
   criterion would then select on a meaningless number.

## Still open

* **GEARS** (`roohani2024gears`) is installed -- `cell-gears` 0.1.2, **MIT**, so an ordinary
  dependency rather than a git-ignored clone; pin and licence are in `docs/DATA.md`. Its data
  adapter is `latentflow/baselines/gears_adapter.py`. What is open is **D-34**: GEARS builds its
  perturbation graph from Gene Ontology, keyed by real human gene symbols, and GRN-500's genes
  are simulated, so it cannot run on them as published. The run itself is M2.3's.
* The **values marked unverified** above should be checked against the PDFs before any of them
  reaches `paper/`. Two are now narrower than that general caution and are named in
  `docs/PAPER_TODO.md`: PLDM's App. J.2 Tables 13-18 (row 19), which no one here has read as
  source text, and SIGReg-WM's App. G Fig. 16 interval, whose end points set a tuning grid.
* **PLDM's two internal contradictions** -- `L_var`'s axis (formula says batch, prose says time)
  and `L_cov`'s missing square -- are resolved in favour of the formula and recorded in
  `docs/PAPER_TODO.md`. If a reviewer reads v2's prose they will see a different variance term
  than our code computes, so the write-up has to say which it follows.

# Instruction 113: the Norman inverse task has range, and the bar is not the floor

Written 1 January 2027, on the requester's words at 21:22 UTC: *"where is Norman perturbation tasks
must be done with all tasks, need to be launched ... no time to waste. PS: LUMI works now"*. That is
the route for **launching** the experiment. The pass rule in section 4 is **not** put to them and
needs no route: a prior restriction on what our own results may be allowed to mean governs our
conduct, not theirs — D-89 and D-90 settled that twice.

**This is the third task in this project to be put through a minutes-long control before a GPU is
spent on it, and the first one to survive.** Push-T-2 turned out to be open-loop (instruction 111);
GRN-500 turned out to need no state, no dynamics and no planning (F-31). Both were found by a
control that cost less than an hour. The same controls on Norman say the opposite, and section 3
says what the catch is.

## 1. The task, and the construction that makes a ceiling possible

`docs/RULES.md` Part B states it: a held-out dual perturbation's measured expression profile is the
target, and a method chooses which pair of genes to perturb. The data is GSE133344's filtered
barcode matrix, already checksummed in `docs/DATA.md`, preprocessed by the committed
`scripts/preprocess_norman.py` to **111,445 cells × 5,000 HVGs, 105 singles, 131 duals, 105
perturbed genes** — digests in the record, and they match `docs/DATA.md` byte for byte.

**The preprocessing replicated exactly on a second machine.** Re-run here from the GEO bytes, on
Linux under scanpy **1.13.1** against the committed record's macOS run under **1.11.5**, every
measured field came back identical — 111,668 cells raw, 223 unlabelled dropped, 111,445 after the
count filter, 11,855 controls, 236 conditions, 105/131 singles/duals, and the same guide-identity
census. Only `created`, `host`, `git_sha`, `wall_time_s` and the scanpy version moved, so the
committed record is left as it was written. Two scanpy minor versions apart is the sort of thing
that silently moves an HVG set, and the 25 counts agreeing is strong evidence it did not — but it
is not proof, because **`n_genes` is fixed at 5,000 by `--n-hvg` and would agree with a rebuild
that picked five thousand different genes.** So the selection is now hashed by name:

> `hvg_sha256` = `0510c4a9220e559b4af4d2faca6ae3867f462e2433c0f4d5fb3bdefe9de14b55`

on Linux / scanpy 1.13.1. The committed macOS record predates the field, so `check_norman_identity.py`
reports it as uncomparable rather than failing; **the first LUMI rebuild is compared against the
digest above**, and from then on by the gate itself. This matters because the HVG selection runs
through scanpy's dispersion binning on floats and is the only step in the preprocessing that is
not an integer reduction or a hash of raw bytes.

**Every condition's cells are split in half, once, by a seeded draw.** Half A defines the target
when that condition is the episode; half B is that condition's entry in the candidate library.

**But the library is not the only object, and conflating two of them biased the numbers twice in a
row — once each way.** Two jobs want opposite things:

- **Ranking and scoring** want every candidate to carry the *same* noise. If an episode's own entry
  were half-cell while its competitors were whole-cell, the noise would sit on exactly the right
  answer and the ceiling would be depressed by the construction rather than by the data. So
  `library` is half-cell for **every** condition.
- **The additive baseline** wants as little noise as possible. It is built from singles, a single
  is never an episode, and its whole-cell mean therefore contains nobody's target and leaks
  nothing. Halving it only made the bar noisier, and a noisier bar is a lower one. So `additive`
  reads `whole`, which `whole_for` refuses to return for an episode.

The first version halved everything and so handicapped additive; the second split only episodes and
so handicapped the oracle. Both are fixed, and both fixes were made before any arm was trained or
scored, which is when a bar may still be moved (D-89). Pinned by
`test_every_candidate_carries_the_same_noise_in_the_library` and
`test_the_whole_cell_profile_of_an_episode_is_refused`.
Without this the oracle reads its own answer key, scores an exact zero, and R3's ceiling measures
nothing. With it, the episode's own pair is *not* free — `true_pair` below is the irreducible
split-half noise, and it is the real best case.

**Two candidate sets, and they answer different questions.** The distance columns run over the
**236 measured conditions**, because an unmeasured pair has no outcome for any scorer, the oracle
included; those rows bound the measured sub-problem and must be quoted that way. The additive
baseline also runs over the whole **5,460-pair** space, which is the task as Part B states it.

One count correction for Part B, which took PerturBench's Table 1 at its word: that table says
**155 singles**, this matrix gives **105**, so the action space is **5,566 sets and 5,460 pairs**,
not the ~11,900 Part B wrote. Part B's other count gap stands as written — **91,168 cells in Table 1
against 111,445 here after preprocessing** — and any comparison with a published figure must say
which filtering it is on.

## 2. The controls, from committed code

`scripts/run_norman_inverse_controls.py --seed 0`, about a minute of CPU in the orchestrator's own
container. Record: `results/norman-inverse-controls/Perturb-seq-inverse/controls/seed_0.json`.
131 episodes, 236 candidates, distance is L2 on the HVG log1p CP10K pseudobulk, 95 % percentile
bootstrap over the episodes, **lower is better on distance and higher on top-1**.

| policy | achieved L2 to target | top-1 | top-5 | norm. rank |
|---|---|---|---|---|
| `true_pair` — split-half noise, the best anything could do | 1.6224 [1.5045, 1.7493] | 1.000 | 1.000 | 0.0000 |
| **`oracle` — ranked by measured outcome (R3 ceiling)** | **1.5865 [1.4785, 1.7022]** | **0.832** | 0.977 | 0.0025 |
| `additive` — control + the two singles' effects | 1.8409 [1.7173, 1.9692] | 0.656 | 0.832 | 0.0250 |
| `constant` — one pair for every episode, target never read | 4.2336 [3.9438, 4.5408] | 0.008 | 0.023 | 0.4367 |
| **`random` — uniform draw (R2 floor)** | **5.2559 [5.0675, 5.4621]** | 0.008 | 0.023 | 0.4392 |

**The floor-to-ceiling band is 3.67, about sixteen times the ceiling's own interval half-width.**
Against GRN-500, where the constant policy matched the oracle to 0.0012 against an interval of
±0.005, this task leaves room a method can visibly win or lose in.

**The target-blind constant captures a quarter of the oracle's gain, not all of it.** That is the
control F-31 was built from, run here in the same shape, and it comes back with the opposite answer:
on the gene task a fixed list of five genes *was* the answer, and here a fixed pair is barely better
than a coin. `constant_loo` — the constant chosen on the other 130 episodes — is **identical** to the
in-sample one on this dataset, so unlike GRN-500 there is no selection effect to subtract.

**`true_pair` is beaten by the oracle**, 1.6224 against 1.5865, and that is not a bug: with half a
condition's cells the nearest library entry is sometimes a *different* condition, which is the same
fact as the oracle's top-1 being 0.832 rather than 1.000. It is the honest statement of how
identifiable a perturbation is from an expression profile, and it is the number the ceiling is.

## 3. The catch, and it is the finding: the bar is the additive baseline

**Adding the two singles' measured effects — no world model, no dynamics, no dual measurement ever
read — takes 94 % of the oracle's gain over the floor, and picks the true pair 51.9 % of the time out
of all 5,460 pairs** (top-5 0.687, top-20 0.786, normalised rank 0.0143 against 0.5 for chance; its
first choice is a pair somebody actually ran in 78 of 131 episodes).

This is the inverse twin of PerturBench's own conclusion on this dataset — most dual effects are
close to linear, Latent Additive reaches cosine 0.79 while **GEARS scores 0.44 and Biolord 0.41, both
below a linear baseline** — and Part B predicted it in writing before it was measured: *"if dual
effects really are close to additive, a linear inverse may be hard to beat, which is a result worth
reporting under R7, not a reason to avoid the experiment."* It now has a number.

**So no arm may be reported against the floor.** The floor is cleared by arithmetic over single
perturbations. The only room on this task is

> **ceiling minus additive, top-1, paired over the 131 episodes: +0.1756, 95 % CI [+0.0763, +0.2748];
> on the primary combo split, +0.1957, 95 % CI [+0.0761, +0.3152].**

The interval excludes zero on both and its lower bound is 0.076, so the band is real and is not an
artefact of where the noise was put — which is exactly what the two corrections above were for. It
is still narrow in absolute terms: **an arm has to land close to the ceiling to be distinguishable
from arithmetic over single perturbations, and outcome 2 below remains a likely result.** That is
worth running, because a task where the honest answer is *a learned world model adds nothing
measurable over additivity* is a result this project can publish and has not yet been able to state
about anything. It is not worth running as a search for a win.

## 4. The pass rule, written before any arm is trained (R6, D-89)

Fixed now, 1 January, while no learned model has been scored on this task and none exists. Paired
per episode, no magnitude threshold, every outcome named in advance.

**Primary quantity:** top-1 retrieval of the held-out dual, over the **236 measured conditions**,
on the split-half construction at **seed 0** under **PerturBench's combo split** -- all singles and
30 % of the duals available for training, the remaining **92 duals** the episodes -- paired per
episode, 95 % percentile bootstrap of the paired difference.

**Why that construction and not all 131.** Fixed here, before any arm exists, on a question
§2's run did not settle: with every dual an episode an arm may train on singles alone, which no
baseline in Part B's set is built for and which is not the protocol the literature reports. Part B
already adopts the combo split; this makes the controls agree with it. **Both columns are kept
(R7)** and the 131-episode record stays on main beside the 92-episode one as a second method
rather than a second write to one path:

| construction | episodes | oracle top-1 | additive top-1 | band, paired |
|---|---|---|---|---|
| every dual an episode | 131 | 0.832 | 0.656 | **+0.1756 [+0.0763, +0.2748]** |
| PerturBench combo split (primary) | 92 | 0.826 | 0.630 | **+0.1957 [+0.0761, +0.3152]** |

**An arm never sees an episode's cells, in either half.** The candidate library still carries all
236 measured conditions, including the episodes' library halves, because the oracle is the ceiling
and is *defined* as the scorer that reads the measured outcome. An arm that reached the ceiling by
having trained on an episode's cells would be outcome 4 below, a fault and not a result.

**How an arm is scored**, so that nobody has to infer it: the arm predicts a pseudobulk profile for
each of the 236 candidates, exactly as `lf_predictor`'s `predict(condition)` already does for the
forward split; those profiles go through `distances` into a (92, 236) matrix and through
`score_ranking`. No second model path, no separate checkpoint, nothing that can diverge from the
forward arm's model. A policy is scored on the **measured** outcome of the plan it picked, never on
the outcome its own model predicted.

1. **Pass** — the arm's paired mean top-1 minus `additive`'s is **positive with a 95 % interval
   excluding zero**. Reported as clearing the strongest non-dynamical baseline on the inverse task.
2. **No effect** — the interval contains zero. Reported as *not distinguishable from adding the two
   singles*, in those words, beside the additive row. This is the likely outcome and it is a
   publishable one under R7; it is not a reason to retune.
3. **Below additive** — interval excludes zero on the other side. Reported as such. It does not
   license a change of planner, of metric or of candidate set.
4. **Above the oracle** — treated as a **measurement fault**, not a result: no policy can beat a
   scorer that reads the measured outcome, so it means the arm has seen the target half.

**Supporting columns, reported always, never substituted for the primary:** achieved L2 distance,
top-5, normalised rank, and the same four over the 5,460-pair space for any arm that can score an
unmeasured pair. **The candidate set, the seed and the construction are part of every number** (R9);
a figure from the 236-condition reading may never be quoted beside one from the 5,460-pair reading.

**Budget (R8):** the evaluation is free — the whole control suite above is about a minute of CPU,
and scoring an arm is one matrix product per episode. Only training costs, and Norman at 111,445 ×
5,000 is far smaller than GRN-500.

## 5. What runs, and where

Baselines are **whatever D-94 says** — PLDM, SIGReg-WM, HWM, LatDiff, plus each task's trivial floor
— and R4 forbids restating the list. On top of those this task has the literature's own set from
Part B (GEARS, CPA, Biolord, SAMS-VAE, Latent Additive, Decoder-only, Linear), of which **Latent
Additive's inverse form is already measured above** and is the bar.

Submission goes through the setup thread's single LUMI block rather than a second one written here.
LUMI is confirmed available: `project_462001937` at 16,986 of 100,000 GPU-hours used and
`project_462001616` at 52,629 of 75,000, read off the login node on 1 January at 22:43 local.

---
role: BUILD
report: 091
date: 2026-12-28
item: "instruction 098 — two papers confirmed against source, and PushT-2 regenerated with o_steps"
status: done
branch: build/098-papers-and-pusht2-steps
pr: ""
commit: f56db4c
instruction: reports/orchestrator/2026-12-28_098_instruction.md
tests: "2442 passed, 7 skipped, 4 deselected"
fir_job_ids: []
gpu_hours_requested: 0.77
gpu_hours_used: 0.011
budget_item: "PushT-2 regeneration with per-step observations (instruction 098 §2)"
results_written: []
deviations: []
decisions_used: [D-85, DEV-022, DEV-025, DEV-028, ESC-016, ESC-022, F-18, F-21]
escalate: false
blockers: []
---

# BUILD report 091 — instruction 098: what the two papers actually say, and PushT-2 with `o_steps`

Both items are done. Every answer below is quoted from the paper's own rendered text or the
authors' own source, with the section named; where I could only reach a summary I say so instead of
reporting the claim. **No constant in `latentflow/baselines/sigreg.py` was changed, nothing was
trained on the new corpus, and SRD was not started.**

One finding is mine to own rather than report: **§1b's answers invalidate an inference in my own
report 090 §3**, and §4 below withdraws it.

## 1. arXiv:2612.36436 — State–Readout Decoupling

"State–Readout Decoupling for Latent World Models", Xianxin Lai, Ziyi Ding, Weiyu Chen, Xiao-Ping
Zhang, Jiayu Chen (University of Hong Kong; Tsinghua Shenzhen International Graduate School;
INFIFORCE Intelligent Technology), v1, submitted 22 December 2026. SRD = "State–Readout Decoupling".

**How it was read, stated first because it bounds every answer.** The PDF fetch returned raw binary
that could not be extracted, and `arxiv.org/src/2612.36436` returns a gzip archive, also unreadable.
The paper was read through `arxiv.org/html/2612.36436v1`, the LaTeXML rendering, **verbatim across
its full 60,715 characters in two passes** — Sections 1–6, Tables 1–2, Figures 1–2, Acknowledgments
and References. There is no appendix in that rendering. So: the rendered paper was read in full and
quoted; the TeX source's figure files and any commented-out material were not checked.

### 1.1 Q1 — what the read-outs are supervised against: **reading (a), confirmed**

Section 4.3, "Horizon-Aligned Readout Supervision", introduces Eq. (18) with the sentence

> "We supervise the complete readout trajectory using latent-space mean squared error:"

and Eq. (18) is `L_SRD = (1/H) Σ_{k=1..H} MSE(ẑ_{t+k}, z^tgt_{t+k})`.

The targets are fixed by Eq. (3), Section 3:

> "For the future observations associated with the candidate action sequence, the original backbone
> constructs a target latent trajectory"

built "using either stop-gradient representations or a target encoder".

**So the coordinator's reading is confirmed: option (a).** Each read-out at `t+k` is supervised
against the backbone's target latent for the *future observation* at that step, for all k = 1..H —
not against a goal latent at a horizon offset. **SRD therefore shares D-85's `o_steps` dependency**,
which is what makes §2 of this instruction worth doing for two arms rather than one.

One qualification the paper itself supplies, and it is not a quibble: Section 4.3 says the objective

> "differs from attaching an auxiliary multi-step loss to a one-step autoregressive predictor"

which is precisely what D-85's `multistep_eta` is. SRD's supervision comes with a replaced rollout
architecture; ours does not. That is the gap §3 of the instruction already rules out of scope, and
it is also the reason §1.2's number does not transfer cleanly.

### 1.2 Q2 — Table 2's numbers: **confirmed exactly**, and the sentence has a clause that matters

Table 2, caption "Alternative rollout formulations on TwoRoom":

| row | success | Δ | parameters | eval time | Δ time |
|---|---|---|---|---|---|
| AR | **88.67 ± 4.16** | — | 18.034 | 25.25 s | — |
| AR-MS | **88.00 ± 2.00** | −0.67 | 18.034 | 31.98 s | +26.6 % |

Both figures are exactly as ORCHESTRATOR stated them. The caption says "TwoRoom", not
"LeWM-TwoRoom"; the AR row matches Table 1's LeWM-TwoRoom AR row, so the backbone is LeWM.

The sentence, Section 5.4 "Ablation Analysis", paragraph 2, **verbatim and in full**:

> "Horizon-level supervision therefore does not account for the SRD gain when planner-facing latent
> predictions continue to carry the rollout dynamics."

with the two sentences before it:

> "Adding multi-step supervision alone has little effect."
> "AR-MS retains the autoregressive latent rollout and achieves 88.00% success, compared with 88.67%
> for AR, while increasing evaluation time."

**The clause ORCHESTRATOR's version stops short of is load-bearing.** The quoted fragment
"Horizon-level supervision therefore does not account for the SRD gain" is the sentence's opening
verbatim, but the paper conditions it: *when planner-facing latent predictions continue to carry the
rollout dynamics*. The authors are not reporting that horizon-aligned supervision is inert; they are
reporting that it is inert **while the rollout stays autoregressive**, which is the configuration
their own method changes.

For F-21 this cuts both ways and should be recorded both ways. It is still prior published evidence
that adding multi-step supervision to an autoregressive predictor bought −0.67 points and +26.6 %
evaluation time on one environment, and **D-85's change is exactly that combination**, so the
register's warning stands and is if anything better founded than the shorter quote made it. What the
sentence does not support is the stronger reading that horizon-aligned supervision is worthless in
general — the paper attributes the gain to the decoupling, not to the absence of an effect.

### 1.3 Q3 — no rank, variance or spectrum diagnostic anywhere: **F-18 and the rank floors are untouched**

Across the full rendered paper: the only reported quantities are success rate, parameter count,
evaluation time, and terminal open-loop latent MSE (Eq. 24, Figure 2(b)). Figure 1 is a schematic;
Figure 2 is (a) success rate, (b) open-loop latent MSE, (c) evaluation time. Tables 1 and 2 report
success, parameters and time. Sections 5.4 and 6 report no such measure.

The only occurrence of "collapse" is Eq. (19)'s reference to "backbone-specific anti-collapse"
objectives, which is **a training loss term, not a diagnostic**.

So nothing in this paper bears on F-18's requirement that rank cells carry their spread, and nothing
in it bears on D-53(b)'s floors.

## 2. arXiv:2603.19312 — LeWorldModel, and ESC-022

"LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels", Lucas Maes,
Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero. Read verbatim through
`arxiv.org/html/2603.19312v3`, covering Sections 1–4.3 and Appendices A, B and C.2; Appendices H and
I were reached only in summary and nothing below rests on them. SIGReg is introduced in Section 3.1
as "the Sketched-Isotropic-Gaussian Regularizer (SIGReg)", citing LeJEPA (arXiv:2511.08544).

### 2.1 Q4 — the paper overloads λ, and gives no bandwidth: **the coordinator is right, the fix is ours**

Appendix A, Eq. (EP), the statistic:

> `T(m) = ∫ w(t)|φ_N(t;h^(m)) − φ_0(t)|² dt`

and the **only** place the paper gives `w` a functional form:

> "w is a weighting function, e.g., w(t)=e^{-t²/(2λ²)}."

Section 3.1, "Training Objective", Eq. (3):

> "ℒ_LeWM ≜ ℒ_pred + λ SIGReg(Z)"

Section 3.1, the only numeric value:

> "Unless otherwise specified, we use M=1024 projections and λ=0.1."

**So the same symbol λ carries the weight-function bandwidth in Eq. (EP) and the loss coefficient in
Eq. (3), and the one number the paper states is the loss coefficient.** No separate bandwidth value
appears anywhere in the text read. Note the "e.g." — the paper does not even commit to the Gaussian
window as *the* weight function.

**Therefore the correction is ours to choose and reason about, not to read off the paper.** That is
exactly what the instruction asked to establish, and it is established.

### 2.2 The authors' own code settles both questions where the text cannot

**The official repository is reachable from this Mac**: `https://github.com/lucas-maes/le-wm`, linked
from the abstract as "Code available here". `module.py`, `class SIGReg`, verbatim and complete:

```python
class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (single-GPU!)"""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        """
        proj: (T, B, D)
        """
        # sample random projections
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        # compute the epps-pulley statistic
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean() # average over projections and time
```

Four things it settles:

1. **The bandwidth is 1, hard-coded.** `window = torch.exp(-t.square() / 2.0)` — a literal `2.0`,
   with **no λ anywhere in the class**. The constructor takes only `knots` and `num_proj`; there is
   no bandwidth parameter to pass. The authors resolved their own symbol clash by exposing only the
   loss coefficient.
2. **The statistic is multiplied by the batch size**, `* proj.size(-2)` with `proj: (T, B, D)` — not
   by a history length `N`, and **not by `world_size`**. The "N × world_size" factor attributed to
   `stable-pretraining` is a different implementation and is **not verified here**; what the authors'
   own LeWM code does is multiply by B.
3. **The quadrature grid differs from the paper's own appendix.** Code: 17 knots on `[0, 3]`, with
   trapezoid weights `dt = 3/(knots−1) = 0.1875`, interior `2·dt`, endpoints `dt`. Appendix A:
   "trapezoid with T nodes uniformly distributed in [0.2,4]". These are not the same grid.
4. **The trained loss coefficient is 0.09, not 0.1.** `config/train/lewm.yaml` sets
   `loss.sigreg.weight: 0.09` with `knots: 17, num_proj: 1024`, and `train.py` reads
   `lambd = cfg.loss.sigreg.weight`. The paper's text and its Figure 9 pseudo-code both say 0.1;
   the paper's Figure 16 caption says success rate peaks near 0.09, which is what the config uses.

Also worth recording: `N` is overloaded in the paper too. Appendix A uses it for the ECF's sample
count, `φ_N(t,h) = (1/N) Σ_{n=1..N} e^{i t h_n}`, while Section 3.1 writes "Let Z ∈ ℝ^{N×B×d} denote
the tensor of latent embeddings collected over the history length N, the batch size B".

### 2.3 Where our implementation stands against that

`latentflow/baselines/sigreg.py` follows the paper's **text** faithfully and therefore inherits the
overload. `NODE_LO 0.2 / NODE_HI 4.0 / N_NODES 32` matches Appendix A's stated grid, not the code's.
There is no `× N` factor. And the docstring line

> "* Sec. 3.1: defaults `M = 1024` projections and bandwidth `0.1`."

is where the overload entered: the paper's `λ = 0.1` is the loss coefficient, and the docstring reads
it as the bandwidth. `BANDWIDTH = 0.1` and `SIGREG_WEIGHT = 0.1` then both carry it.

**Nothing here was edited.** The diagnosis is confirmed; the remedy is ORCHESTRATOR's to price and
the requester's to approve.

### 2.4 ORCHESTRATOR's figures reproduce — at N = 256, which is half the N the baseline runs at

Measured by calling `sigreg()` with its `bandwidth` argument, changing no constant. `N` is the
number of rows the statistic sees; `d = 128`; medians over 5 seeds.

| quantity | ESC-022 / instruction 098 | measured | |
|---|---|---|---|
| `sigreg(z)` at `std(z) = 1e-6` | 5.04e-6 | **5.03994e-06** | ✓ |
| `sigreg(z)` at `std(z) = 1.0` | 1.82e-6 | 1.617e-6 at N=256 (range 1.556–2.082e-6) | ✓ consistent |
| gradient norm at the collapsed scale | 4.0e-13 | **3.537e-13** at N=256 | ✓ |
| ratio, as committed | 2.8× | **2.94×** at N=256 | ✓ |
| ratio, bandwidth 1 alone | 88× | **92.0×** at N=256 | ✓ |
| weight on the first node | 96.1 % | **96.1 %** exactly (10.8 % at bandwidth 1) | ✓ |

**The register is right and is not corrected.** My first pass disagreed on three rows only because I
used N = 512; every figure reproduces at N = 256.

Two things that measurement added:

**The collapsed value is exact, not empirical.** For a point mass at 0 the ECF is deterministic
(`cos → 1`, `sin → 0`), so the statistic is exactly `Σ w(t)(1 − e^{−t²/2})²` under the trapezoid
rule. That closed form evaluates to **5.03994e-06**, matching the measurement to 11 decimal places,
and it is invariant to N, d and seed. So 5.04e-6 is a property of the constants alone.

**The ratio is not a constant — it scales with batch size, and that is the deeper defect.**
`N × sigreg(z)` is flat at ≈ 4.3e-4 across N = 256, 512, 1024, 2048, so the statistic is **O(1/N)
under the null** while the collapsed value is fixed. Hence:

| N | ratio at bandwidth 0.1 | ratio at bandwidth 1 |
|---|---|---|
| 256 | 2.94× | 92.0× |
| 512 | 5.89× | 181.7× |
| 1024 | 12.0× | 376.5× |
| 2048 | 24.2× | 744.3× |

**This is what the authors' `* proj.size(-2)` is for.** Epps–Pulley is O(1/N) under the null, so
multiplying by the sample count is the standard normalisation that makes the statistic O(1) and
comparable across batch sizes. Our implementation omits it, so our penalty's scale — and the whole
"2.8×" characterisation — is a statement about one batch size rather than about the code.

**And the operative N is 512, not 256.** `SIGRegWorldModel.loss` calls
`sigreg(torch.cat([z0, z_T], dim=0))`, both ends of the pair, so with `configs/base.yaml:44`'s
`batch_size: 256` the statistic sees **512 rows** — verified by instrumenting a real `loss()` call,
which reported N = 2× the batch rows. The figures describing the baseline as actually trained are
therefore the N = 512 row: ratio **5.89×**, gradient norm **1.745e-13**.

So ESC-022's lever list is incomplete in a way worth naming before anything is chosen: **bandwidth
and the missing sample-count factor are two independent defects**, the authors' code has the second
one too, and fixing bandwidth alone leaves a penalty whose strength still drifts with batch size.

## 3. Item 2 — PushT-2 regenerated with per-step observations

    scripts/gen_pusht2_data.py --record-steps --data-root data/pusht2_steps

Its own root; `data/pusht2` was not touched. `--best-of` was **not** passed, and that is the
instruction's "if and only if" discharged rather than assumed: the flag defaults to 1, which the help
calls "the scripted demonstrator… bit-identical to the shards generated before DEV-025", and
`data/pusht2_k192` is the best-of-192 corpus from report 085. Every other flag was left at its
default.

**The shared-array check, which §2 says outranks the rest of the instruction if it fails:**

| array | shape | dtype | bit-identical to `data/pusht2` |
|---|---|---|---|
| `episode_index` | (6000,) | int64 | **yes** |
| `goals` | (6000, 2) | float32 | **yes** |
| `is_train` | (6000,) | bool | **yes** |
| `o_0` | (6000, 11) | float32 | **yes** |
| `o_T` | (6000, 11) | float32 | **yes** |
| `plans` | (6000, 16, 2) | int16 | **yes** |
| `o_steps` | — | — | *new, absent from the old corpus* |

All six match exactly. That discharges two claims at once: the existing corpus **was** generated at
the generator's defaults, so the two corpora differ in exactly one way; and `--record-steps` keeps
the episodes bit-identical as its help promises, because the extra observations draw their noise from
a separate generator.

**The provenance block**, read back through `load_pusht2_dataset` — it is built by the loader
(`latentflow/data/pusht2.py:193`), not stored in the shard, so it is reported from a load rather than
from a file:

| | `data/pusht2` | `data/pusht2_steps` |
|---|---|---|
| `carries_o_steps` | **False** | **True** |
| `o_steps` shape, train | None | **(5000, 15, 11)** |
| `o_steps` shape, val | None | **(1000, 15, 11)** |
| `n_examples` train / val | 5000 / 1000 | 5000 / 1000 |
| `shard_sha256` | `30ab066a…e104b` | `ac5cc887…858ae` |

15 = T − 1 at horizon 16, and 11 = `obs_dim`, so `o_steps` is the observations at t = 1..T−1 exactly
as DEV-028 specifies. The shard hash differs, as it must with a seventh array.

**The generator's own record confirms the flag directly**, better than the inference above:
`results/_smoke/pusht2-data/PushT-2-2/uniform+reference/seed_0.json` carries
`expert_best_of: 1.0`, `expert_search_epsilon: 0.35`, `epsilon: 0.0`,
`goal_directed_fraction: 0.5`, `n_episodes: 6000`, `data_seed: 0`, at `git_sha` `8a574ff` with
`git_dirty: false`. `success_rate_of_the_data` is 0.07283, `fraction_block_moved` 0.76567,
`median_block_displacement` 0.006083, `n_goal_directed` 3011. So the corpus is best-of-1 on the
record's own say-so.

**That record is deliberately NOT committed, and §3.1 says why.**

### 3.1 A privacy near-miss: `platform.node()` returned an institutional VPN hostname

The record above carries

    "host": "dyn<NN>-<NN>.vpn.net.<institution>.<tld>"      # redacted; see below

**The real value is redacted above and appears nowhere in this branch**, which is itself the point:
the pre-push secret scan flagged this report's own first draft, because the draft quoted the
hostname verbatim while explaining why the record holding it must not be committed. The shape is
what matters and the shape is reportable: a VPN-assigned fully-qualified domain name whose last two
labels name an institution.

`save_result` fills `host` from `platform.node()`, which on this run resolved to that name rather
than the usual `MacBookPro`. That string names the institution whose
network the machine was on, which belongs in the same family as the usernames and project ids
instruction 017 §0 bars from this public repository.

**Nothing has leaked.** Across every committed record on `main`, the distinct `host` values are
`MacBookPro` (295), `MacBook-Pro.local`, and cluster node names of the form `fc305xx` / `nid00xxxx`.
**No committed record carries an institutional FQDN.** This is a near-miss, caught before a commit,
not a live exposure.

**But no guard would have stopped it**, and that is the part worth ORCHESTRATOR's attention.
`tests/test_record_secret_guard.py:151` documents the exemption in terms:

> "`host` is a machine name recorded on purpose, and the account limb is a substring test."

Verified by calling it: `residual_secrets(record)` returns `[]`, and
`residual_secrets({"host": <that same string>, "device": "cpu"})` also returns `[]`. The
shape rules still run over `host`, so a `/project/1234567/...` in it is caught; a dotted institutional
domain is not. The pre-push scan pattern does not cover it either — it has no hostname limb.

So the record is left uncommitted and its figures are quoted above from a run whose `git_sha` and
`git_dirty` the report names; re-running the generator reproduces it in 40.5 s. **Narrowing the
`host` exemption is a change to a privacy control and is not something to slip into an item about
papers and a corpus**, so it is reported rather than done.

**Cost: 40.5 s, not ~46 CPU-minutes.** The generator reports "6000 episodes in 40.5s (6.5 ms CPU
each)". The instruction's estimate is high by a factor of about 68 — worth recording because the
same estimate may be carrying GRN-500's regeneration, which is queued behind the 7 January copy.

Data SR is 0.073, block moved in 0.766, median displacement 0.0061. **Nothing was trained on this
corpus**, per the instruction's closing bar.

## 4. A correction to my own report 090 §3

Report 090 §3 reported SIGReg-WM collapsing on PushT-2 — effective rank 1.37–1.47 against the
selected LF model's 21.291, with a negative decoder R² — and drew this inference:

> "So the finding generalises to the method carrying an explicit anti-collapse penalty."

**That inference is withdrawn.** The measurement stands and is unaffected; the conclusion does not
follow, for a reason §2 of this report establishes and report 090 could not have known:

- `configs/methods/sigreg_wm.yaml`'s `search_space` sweeps `baseline.sigreg_weight` over
  `[0.01, 0.09, 0.1, 0.2]` and `baseline.n_projections` over `[256, 1024]` — **4 × 2 = 8, which is
  exactly the eight configurations report 090 ran.** `baseline.bandwidth` is **not in the search
  space at all.**
- So all eight ran at `bandwidth = 0.1`, where 96.1 % of the quadrature weight sits on the first node.

Measured at the latent scale **those eight runs actually reached** — `val_per_dim_std_median` is
1.149e-4 to 1.284e-4 across them, median **1.217e-4** — rather than at an artificial point mass, and
at the baseline's real N = 512:

| latent | `sigreg(z)` | gradient norm |
|---|---|---|
| collapsed, std 1.217e-4, **bandwidth 0.1 as committed** | 5.03994e-06 | **2.177e-11** |
| the same latent, bandwidth 1 | 0.204356 | **8.126e-07** — 3.73e4× larger |
| healthy, std 1.0, bandwidth 0.1 | 8.54972e-07 | **1.537e-07** |

Two things follow, and the second is worse than the first.

**The statistic has saturated.** At std 1.217e-4 it reads 5.03994e-06 — the *same* value as at std
1e-6, the closed-form plateau for a point mass. It is flat across four orders of magnitude of
collapse, so it carries no gradient information about how collapsed the latent is.

**And the restoring force runs backwards.** The gradient is 1.537e-07 on a healthy latent and
2.177e-11 on the collapsed one — about **7,000× weaker exactly where it is needed**. The penalty
pushes hardest on an embedding that is already standard-normal and effectively not at all on one
that has collapsed.

So SIGReg-WM did not fail to prevent collapse: **at the only bandwidth the sweep could reach, it
exerted no force against collapse to begin with.** Reporting that as evidence that anti-collapse
penalties generalise to failure would be reading a null result off an inert treatment — the
`below_bound` shape from #86, and the same fault instruction 089's `mean` withdrawal corrects.

What report 090 §3 may still say: SIGReg-WM as currently implemented collapses on PushT-2 at all
eight swept configurations, and `plan_seconds_median` 0.188 is a real measurement. What it may not
say is that this bears on whether an anti-collapse penalty prevents collapse. **The question §1
item 3 of instruction 089 asked remains open**, and it cannot be answered until ESC-022 is resolved,
because the constant that decides it is not one the sweep varies.

Report 090 is pushed and unmerged on `build/089-pusht2-baselines`; the correction is being committed
to that branch as well, so a reader of either lands on it.

## 5. Checks

| check | result |
|---|---|
| SRD Q1 | Eq. (18) + Eq. (3) quoted, §4.3 and §3 — reading (a) **confirmed** |
| SRD Q2 numbers | AR 88.67 ± 4.16, AR-MS 88.00 ± 2.00 — **confirmed exactly** |
| SRD Q2 sentence | §5.4 ¶2, quoted in full; ORCHESTRATOR's version is its verbatim opening, missing a conditioning clause |
| SRD Q3 | no rank/variance/spectrum/eigenvalue/collapse **diagnostic** anywhere in the rendered paper |
| SRD source | PDF and TeX unreadable; `arxiv.org/html/…v1` read verbatim, all 60,715 characters |
| LeWM Q4 | λ overloaded between Eq. (3) and Eq. (EP); **no bandwidth value in the paper** |
| LeWM Q5 | paper states no N-scaling; authors' code multiplies by **batch size**, not N·world_size |
| LeWM repo | **reachable**; `class SIGReg` quoted complete; bandwidth hard-coded to 1 |
| extra: trained λ | `config/train/lewm.yaml` `weight: 0.09`, against the text's 0.1 |
| extra: grid | code `[0, 3]`, 17 knots vs paper's `[0.2, 4]` — **differ** |
| ESC-022's six figures | **all reproduce at N = 256**; register not corrected |
| the operative N | **512** (`cat([z0, z_T])` at `batch_size: 256`), verified by instrumenting `loss()` |
| `sigreg.py` edited | **no** |
| shared arrays vs `data/pusht2` | **6 of 6 bit-identical** |
| `carries_o_steps` | False → **True** |
| `o_steps` shape | **(5000, 15, 11)** / **(1000, 15, 11)** |
| anything trained on the new corpus | **no** |
| SRD started | **no** |
| `expert_best_of` on the record | **1.0** — the corpus is best-of-1 on its own say-so |
| committed records carrying an institutional FQDN | **none**; the new one is uncommitted (§3.1) |
| would the record guard catch that hostname | **no** — `residual_secrets` returns `[]`; `host` is exempt from the substring limb |
| cost | **40.5 s** against an estimated ~46 CPU-minutes |
| full suite | **2442 passed, 7 skipped, 4 deselected in 799.02 s**, pytest exit 0, read from the file and not through a pipe |

# VERIFY report 132 — PR #115, DEV-030 and `PAPER_TODO` row 88, the HWM/LatDiff drop

**Head reviewed:** `18a9f01` plus the DEV-030 commit. **Verdict: FAIL on the figures, PASS on the
conclusion.** Three required fixes. The decision to drop both baselines stands and rule 7 holds —
every HWM and LatDiff record really is a smoke record — but the row's counts, its task description
and its chosen pairing are each wrong, and a better pairing exists in the corpus.

Measured over every committed record carrying `plan_seconds_median`, by walking `results/` rather
than reading either report.

## 1. What holds, and it is the claim the drop rests on

**No non-smoke HWM or LatDiff record exists anywhere.** 4 of 4 HWM records and 3 of 3 LatDiff records
sit under `results/_smoke/`. So the drop cannot be accused of discarding a measured comparison, and
rule 7's requirement is satisfied.

Instruction 089 §1's **146×** (1.90 against 0.013) is in no record — confirmed, those two values
appear nowhere in the corpus. Withdrawing it is right.

Barring the **119×** pairing is also right, and for the stated reason: 0.2508 is an `mps` measurement
on the 60-gene graph and LF-Shoot's 0.0021 full-budget figure is a GRN-500 record at n = 11, so the
ratio crosses task, device and sample size at once. Naming it rather than leaving it to judgment is
the right call for the reason given — it uses the better-sampled denominator and therefore reads as
the more careful number.

## 2. REQUIRED 1 — the counts are wrong

**HWM has four records carrying the metric, not two. LatDiff has three, not two.**

| method | records | values |
|---|---|---|
| `hwm` | **4** | 0.0255 (GRN-40), 0.0572 (grn500), 0.1031 (grn500), 0.2508 (GRN-60) |
| `latdiff` | **3** | 0.0214 (GRN-40), 0.0227 (grn500), 0.0355 (GRN-40) |

## 3. REQUIRED 2 — they are not all on the reduced task

The row says both HWM records are on the 60-gene toy graph. **One of four is.** The other three are
one on GRN-40 and **two on the full `grn500`**, under `_smoke/g1-gpu-cost-probe/` and
`_smoke/lumi-gpu-cost-probe/`. LatDiff likewise has one of its three on `grn500`.

"Smoke" and "reduced task" are different claims and the row conflates them. These are smoke records
on the **full** task: single measurements, no episode count, but not a smaller problem.

## 4. REQUIRED 3 — a matched full-task pairing exists, and it is better than the one chosen

`results/_smoke/lumi-gpu-cost-probe/grn500/` is a **nine-method** cost probe on the full GRN-500
task, every record on **one device** (`cuda:AMD Instinct MI250X`), and eight of the nine at the **same
commit** `5a8bc9e`:

| method | `plan_seconds_median` | against LF-Shoot |
|---|---|---|
| `hwm` | **0.1031** | **49.1×** |
| `sigreg_wm` | 0.0627 | 29.9× |
| `latdiff` | **0.0227** | **10.8×** |
| `lf_cem` | 0.0106 | 5.0× |
| `pldm` | 0.0083 | 4.0× |
| `lf_joint` | 0.0041 | 2.0× |
| `lf_gfn` | 0.0039 | 1.9× |
| `lf_gfn_product` | 0.0029 | 1.4× |
| `lf_shoot` | 0.0021 | — |

**Both halves of the 49.1× are at `5a8bc9e` on the same machine on the full task.** The 92.9× the row
quotes (0.2508 against 0.0027) is also a matched pairing — `_smoke/wm-share/GRN-60/`, both on `mps`
at `fdc81a2` — but on the toy graph. So the row's statement that 93× "is the only pairing whose two
halves were measured under the same conditions" is false: there are at least two, and the one it did
not use is on the task the paper is about.

**This makes the drop easier to defend, not harder.** The honest sentence is not "a smoke-size
measurement on a reduced task, two records against one" but *a single-measurement cost probe on the
full task, nine methods on one device at one commit, in which HWM's planning call is 49× LF-Shoot's
and LatDiff's 11×* — with the remaining caveat stated plainly, that each cell is one measurement with
no episode count and therefore carries no spread.

It also prices the two baselines being **kept**: SIGReg-WM at 29.9× and PLDM at 4.0× on the same
probe. A drop rule that would remove HWM at 49× should say why 29.9× survives it, and the answer is
not speed — SIGReg-WM is kept because instruction 089 §1 set it up as the falsifier — but the row
should say so, since the ratio alone does not separate them.

## 5. What the row may still say

Rule 7 holds, and with the figures above the drop may be stated as resting on a single-measurement
cost probe, with the ratio given **for that probe** and attributed to it, rather than as a property of
the methods. That last restriction is right and should stay: a planning-time ratio from one call on
one device is not a method comparison, however well matched its two halves are.

---

# Addendum — correcting my own caveat, before it reaches a caption

Two things about the probe records that I got wrong in §4, found while checking whether the ratio's
halves are measurements at all. Both matter because the caption is being written from my sentence.

**1. The values are measured, and `is_projection: True` must not be read as applying to them.**
`plan_seconds_median` lives only at `extra.projection.measured.plan_seconds_median` in these records
— `metrics` carries none — and `projection_basis` says what that block is: *"per-step cost measured
over 500 phase-1 and 100 phase-2 steps and 5 episodes, scaled to the configured 20000/0 steps and 100
episodes."* So the `measured` block is the **input** to the projection and the projected GPU-hour
fields are its output. `is_projection: True` is true of the record's cost estimates, not of 0.1031.

A caption saying "in a record whose own `is_projection` is true" will be read as *this number is a
projection*, which would discount a measured 49.1× to nothing. The accurate form is that the ratio's
two halves are measured per-call medians taken from the measured basis of a record whose GPU-hour
figures are projected.

**2. My "no episode count" was wrong: `measured.episodes` is 5.** The top-level `n_episodes` is
absent, which is what I read, but the measured block records `episodes: 5`, `wm_steps: 500`,
`eval_seconds: 48.106336` and `phase2_seconds: 0.000362`. So the caveat is not *one call with no
episode count* — it is **a median over five episodes** at 500 phase-1 and 100 phase-2 steps, with no
seed replication and therefore still no spread across runs.

That is thin but it is not a single call, and the difference is exactly the kind a referee checks.
The caveat as it should be stated: a per-call median over five episodes on one device at one commit,
one seed, no interval.

**The selector lesson is the other session's and it cut both ways.** Reading `metrics` alone hid all
three probe records from their query; walking the record found them for me but handed me a value from
a block named `projection`, which I then described with a caveat drawn from the wrong level of the
same record. **Walking the record is necessary and not sufficient — the level a value came from is
part of the value**, and this is the tenth instance in this project of a field read at a level
somebody assumed.

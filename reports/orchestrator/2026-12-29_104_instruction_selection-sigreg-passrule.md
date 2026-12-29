---
report: 104
author: ORCHESTRATOR
date: 2026-12-29
item: M5.2
status: instruction
---

# Instruction 104: make the PushT-2 selection executable, fix SIGReg's two constants, write D-85's pass rule, and close the host-field gap

Five sections, in the order they should be worked. §1 and §2 are the only ones that gate a run.
§3, §4 and §5 are independent of each other and of the first two, so a failure in one does not hold
the rest.

**Standing limits that apply to all five.** Do not add a field, flag or arm that is not asked for
here (instruction 058 §3). Do not aggregate anything under a `_smoke/` path (`prompts/BUILD.md`
rule 7, verified at `prompts/VERIFY.md:64`, ruled in D-88). New prose says "the requester" (D-87).

---

## §1 — Make D-86 operative in the selector, and nowhere else

D-86 ruled that PushT-2's selection tie-break is `mean_log_reward`, maximised. **Nothing on main
can use it.** `scripts/select_config.py:169` raises before the tie-break is ever reached, whenever
the selection metric takes one distinct value across the sweep — deliberately, at the array level,
so that a tie cannot hand back configuration 0 with a protocol's name on it. That guard is right
and must survive this change.

**What to build.** The guard refuses two different situations with one message. Separate them:

1. **The metric cannot see the search space** — ESC-008's case, a planner block selected on a
   phase-1 metric. Still refused, unconditionally. Nothing here weakens it.
2. **The metric is genuinely saturated and a tie-break exists that discriminates** — PushT-2's
   case, where `success_rate` is 0.0 at every configuration because no configuration succeeds, and
   `mean_log_reward` takes 20 distinct values across PLDM's 20 and 8 across SIGReg-WM's 8.

The second selects, on the tie-break, **only when all three hold**: the selection metric is
degenerate; the tie-break is present on **every** record in the sweep; and the tie-break has a
**unique argmax**. If any fails, refuse exactly as today.

**Why unique argmax and not "more than one value", and not completeness either.** More than one
value is too weak: a tie-break with three values across twenty configurations selects a group and
then falls back to sort order inside it, which is the fault the guard exists to prevent wearing the
tie-break's name. **Completeness — as many distinct values as records — is too strong, and that was
my first draft's error**: it refuses a sweep whose winner is unambiguous because two configurations
below it happen to tie, which is not the fault being guarded against. The guard's purpose is that
selection never fall back to sort order, and **a unique argmax is exactly that purpose stated as a
condition.** Both sweeps have one (20 of 20 and 8 of 8 distinct values, so the point is not
load-bearing today; the bar is).

**What the selection must print, because the number alone is misleading** (D-86's three caveats,
and they are part of the ruling rather than commentary):
- the chosen value **beside `mean_log_reward_noop`**, which is −0.023048 at all 20 PLDM records;
- that the estimand is the mean **squared** end-state distance, not the mean distance;
- that the whole sweep spans **6.7e-4** on one seed per configuration, so the ordering is not
  known to exceed run-to-run noise.

**Pass rule, fixed before the change.** Three tests: a sweep of the ESC-008 shape still raises; a
PushT-2-shaped sweep selects and names the tie-break in its output; and a sweep whose tie-break is
present on only some records raises rather than selecting on the subset. Each sabotage must be
shown to land, with the anchor asserted to have matched.

**Do not launch the ten-seed finals in this item.** §2 decides whether they can be read.

---

## §2 — RULED: record the per-episode log-reward, and the finals then answer their own estimand

The requester's report raises a sharper form of D-86's first caveat than I wrote it in: D-44's
distance/log-reward equivalence is **mean of −d² against mean of d**, and those two order
differently whenever per-episode variance differs across configurations. On GRN-500 it never
mattered. Here it could decide the whole selection, because the sweep spans 6.73e-4.

**This section asked a factual question and the answer came from source rather than from a BUILD
cycle, so the ruling is made here.** `latentflow/eval/pusht2.py:328` appends `log_reward` for every
episode, `:341` returns every quantity as an array, and `:346`/`:351` reduce with `np.mean`. **The
per-episode values exist and are discarded at the metrics step.**

**RULING. Record the per-episode `log_reward` array, and nothing else.** Three reasons it is the
right field rather than a distance field:
- `latentflow/envs/pusht.py:389-391` is `-||Δ||²` exactly, so **d per episode is `sqrt(-log_reward)`**
  and recording this one array makes **both** estimands derivable — mean of −d² and mean of d —
  without adding a distance quantity anywhere;
- it changes **what is written and not what is computed**, so no measured quantity moves and no
  existing record's meaning changes;
- it is one array of floats per record, on records that already carry `extra.episodes`.

**This is a deviation and gets an entry** naming D-86, D-44 and the estimand question, written by me
and not by BUILD. Instruction 058 §3 bars adding a field on BUILD's own judgement; this is the
ruling that authorises exactly one, scoped to this array.

**Pass rule.** A PushT-2 record written after the change carries `extra.per_episode.log_reward` with
one value per episode; `mean_log_reward` recomputed from that array equals the recorded scalar to
floating-point tolerance; and the existing 48 records are untouched, since the fix cannot reach
records already written — **the squared-versus-unsquared question stays unanswerable for the tuning
sweep and becomes answerable for the finals.** Say that in the report rather than implying the whole
question is closed.

## §3 — SIGReg-WM's two independent defects (ESC-022)

The requester's instruction-098 work established both at source, and they are independent:

1. **Bandwidth.** `latentflow/baselines/sigreg.py:51` sets `BANDWIDTH = 0.1` as "the lambda of
   `w(t) = exp(-t²/(2λ²))`". The reference implementation hard-codes `exp(-t²/2.0)` with **no λ in
   the class at all**, i.e. λ = 1, and the paper's trained value is **0.09**, not the 0.1 our
   constant was read from. Below the bandwidth the statistic is a **data-independent constant** —
   5.039938969e-06 to nine significant figures at three batch shapes — so the baseline applied no
   penalty whatever in the regime the paper is about.
2. **The missing sample-count factor.** The reference scales the statistic by the batch size; ours
   does not. The statistic is **O(1/N) under the null**, so the discrepancy between the two
   implementations is a property of **(code, batch size)** and not of the code — which is why the
   two sessions' figures did not reproduce each other until the batch shape was stated. **No sigreg
   figure means anything without its batch shape.**

**What to change, and nothing else.** Bring both into line with the reference: the weight function's
λ, and the factor of N. Keep `bandwidth` a constructor argument. **Add `bandwidth` to the sweep's
search space**, because report 090 §3's withdrawn inference turned on all eight configurations
sitting on the flat plateau, and a grid that cannot move the one constant that matters cannot
answer instruction 089 §1 item 3.

**Pass rule, and the first version of it passed vacuously.** "Distinct values at std 1e-9, 1e-3
and 0.05" is met at λ = 1 by floats differing in the **seventh significant figure** — the rule is
satisfied and the defect is untouched. So the bar is quantitative: at a **stated batch shape**, the
statistic at std 1e-9 must differ from its value at unit scale **by at least an order of magnitude**,
and the gradient on a collapsed latent must no longer be ~7,000× weaker than on a healthy one.

**Why ten and not some other factor, measured rather than chosen** (VERIFY, report 136's addendum,
at one fixed shape 512 × 128, std 1e-9 against unit scale): **the shipped bandwidth of 0.1 gives
6.37× and the target of 1.0 gives 188×.** A ten-fold bar therefore sits between the two states it
exists to separate, with an order of magnitude of margin on each side — it is neither unsatisfiable
nor met by the defect. **A replacement for a rule that could not fail has to be shown capable of
failing, and this one was**: 6.37× fails it.

Two things that follow and should not be mis-stated. **Multiplying by N leaves both ratios
unchanged**, N being common to both terms, **so the section's two defects really are independently
testable** — which §3 asserts and nothing had measured until now. And the shipped statistic is **not
flat at all scales**: 6.37× over that range is not 1×, and the interval where it is constant to nine
digits is **std 1e-9 to 1e-3**. "Below the bandwidth" is the correct scope; do not write "constant
everywhere". The
gradient limb is the one with teeth; the value limb only counts with a magnitude attached.
**A pass rule that any two distinct floats satisfy is not a pass rule** — and §1 of this same
instruction sets the strictest condition of its kind while §3 set the weakest, which is worth
noticing about my own drafting rather than only fixing. **No claim about SIGReg the method may be written until this lands**; until then the
only sentence the paper may carry is "our SIGReg-WM collapses on PushT-2 at every configuration
tried". The earlier framing — that the collapse generalises to the method built to prevent it — is
withdrawn and must not reappear.

---

## §4 — The `host` field that nothing scans

`latentflow/utils/results.py:323` writes `host: platform.node()`, and `_MACHINE_NAME_FIELDS`
exempts it from the account-name substring limb for a stated and correct reason: a short account
name that is a substring of a machine name fails on *every* record that machine writes, which is
this project's own CI. The shape rules still run over `host`. **The gap is that no limb looks for
an institutional name, and the pre-push scan has no hostname limb at all.** No committed record
carries one today; nothing would stop the next one.

**Add one limb, and keep it generic.** Flag a `host` value containing a **dot** — a fully-qualified
domain name — because what this project wants from the field is a bare node name (`nid005003`,
`rc4284`), and the domain is the part that names an institution. Do not add any literal that names
a site, a user or a machine: this file is committed to a public repository, and **what is searched
for must not be what is being hidden** — the same reason `scripts/draft_gate.sh` greps for
`documentclass` rather than for a surname.

**The premise that no record carries a dot is FALSE, and the limb must carry an exemption.** Ten of
the 1,462 records with a `host` already contain one, all of the form `MacBook-Pro.local`. `.local`
is mDNS and names no institution, so the heuristic's only false-positive class is the only class
present in the corpus — a limb without the exemption flags the existing corpus and its pass rule
contradicts itself. **Exempt the `.local` suffix, state why in the comment, and keep the rule
otherwise generic.**

**Pass rule.** A record whose `host` is `rc4284` passes; one ending `.local` passes; one whose `host`
is `node17.example-cluster.example.org` is flagged, naming the field; and **the existing corpus
passes in full**, which is the limb that would have caught this premise. Extend the pre-push scan to run
the same limb, and show it failing on a crafted record and passing on the existing corpus.

---

## §5 — The estimate was 68× too high because it read the wrong cell of its own table

The PushT-2 steps regeneration was estimated at **~46 CPU-minutes** and took **40.5 s** — 55 s per
120 episodes extrapolated to 6,000 gives 2,750 s, **67.9×** the measured cost.

**My first draft guessed a configuration boundary and asked BUILD to confirm it from
`config.best_of`. That instruction is withdrawn: no steps-regeneration record exists and no PushT
record carries `best_of = 1`, so the check could not have been run.** The answer was already in
report 082 §3's own table, three cells to the left: **K = 1 costs 0.9 CPU-s per 120 episodes and
K = 192 costs 55.** The estimate took the K = 192 row; the steps regeneration **replays the shipped
plans** and does no search, so the right figure is K = 1 — **0.9 × 50 = 45 s against 40.5 measured,
a factor of 1.11.**

So this was not a failed extrapolation. **The extrapolation was sound and was performed from the
wrong row of a table that contained the right one.** That is worth more than the 40 seconds it cost:
a projection can be wrong because its basis is wrong, and a basis can be wrong while sitting beside
the correct one in the same artifact.

**What is still owed, and it is the part that matters: audit the siblings.** This project has been
bitten once in the neighbouring shape — `docs/BUDGET.md:85` records a phase-1 projection from a
60-step basis that was **15.3× too high**, and the response was a convention: `is_projection: true`,
`projected_*` field names, and a `projection_basis` string saying what the basis was. **Report every
cost figure in `docs/BUDGET.md` that is an extrapolation and does not carry that convention, with the
basis each rests on, and say for each whether the basis is the configuration the work will actually
run in.** Do not correct them here; list them.

## What not to do in any section

Do not launch the ten-seed finals (§2 gates them). Do not select a configuration by hand. Do not
touch `orch/105-roihu-graph-gate` or ask for a pull in the cluster run folder — the queued jobs read
their code from it. Do not write any claim about SIGReg the method (§3). Do not add per-episode
recording before the ruling (§2).

# Instruction 112: give GRN-500 the search the oracle uses, over the whole action space

Written after instruction 111 landed. **This instruction is not the gene-task copy of 111.** The two
tasks fail for different reasons, and assuming otherwise would have spent cluster time on the wrong
change. What follows says what was measured, what it rules out, and what to run.

**STATUS: APPROVED by the requester, 2026-12-31 02:40 UTC, on a decision card.** DEV-033 carries the
route and the option's exact wording. It was put to them **separately from DEV-032**: their 01:06 and
01:27 UTC messages approved instruction 111's Push-T planner change, and section 1 shows this is a
different change on a different cause, so those words did not carry.

## 1. Push-T's fix does not transfer, and this was measured rather than assumed

Instruction 111 changed Push-T-2 from one blind sixteen-step plan to receding-horizon replanning,
because with the true simulator the blind protocol scores zero at any budget and the closed-loop one
reaches 0.650. The natural next step was the same change here. **It is the wrong change here.**

Paired control, eight episodes, one graph, one target, the same start states, **96 one-step
integrations an arm** so the budget is identical and only the search structure differs:

| arm, 96 integrations each | ratio-of-means | mean-of-ratios | below 1.0 |
|---|---|---|---|
| blind whole-plan, best of 1 | 1.1933 | 1.1942 | 0/8 |
| blind whole-plan, best of 32 | 1.0898 | 1.0906 | 0/8 |
| step-by-step, 32 candidates a step, state re-observed | 1.0450 | 1.0469 | 2/8 |
| oracle, all 501 a step, 2,505 integrations (**26×**) | 0.6276 | — | (committed, n=1000) |

**Replanning at matched budget buys 0.045 and gets two of eight episodes below doing nothing.** The
oracle's 0.6276 does not come from re-observing; it comes from searching **all 501 actions at every
step**. Sampling thirty-two of five hundred and one, you rarely see the right gene. On Push-T the
obstacle was the horizon; here it is the width of the action space.

**Provenance, and it is a real limit on these four rows.** The first three are this session's own
probe in its own container (`/tmp/grn_stepwise.py`, checkpoint `/tmp/grn_stepwise_ckpt.json`;
the blind rows from `/tmp/grn_ladder.py`), **at horizon 3**, with a target built from a held-out
profile rather than the committed harness's. The fourth is a committed median over a thousand records
**at horizon 5**. So **the three probe rows are paired with each other and their levels do not
transfer to the committed ones.** What the probe establishes is the *ordering and the attribution*
under a fixed budget, which is what this instruction turns on. It does not establish a level, and no
section may quote 1.0469 beside 0.6276 as though one instrument produced both.

## 2. The ladder, from committed records only

Every committed gene-task figure is at horizon 5, selector `metrics.distance_ratio_to_start`,
non-smoke roots, deduplicated by real path, grouped by `method`:

| arm | n | median |
|---|---|---|
| **floor — one uniform plan, no model** (`random_plan`) | 10 | **1.2362** |
| LF-Shoot (ours, open-loop whole-plan search) | 10 | 1.2322 |
| LF-CEM / LF-GFN / LF-GFN-product / LF-Joint (ours) | 4 each | 1.2868 / 1.2508 / 1.2484 / 1.2492 |
| **ceiling — greedy oracle, all 501 a step** | 1000 | **0.6276** |

**The range is 0.61.** The blind whole-plan ladder spans 0.10 at thirty-two times the budget and never
once gets below doing nothing. So this ladder has about six times the dynamic range, and both of its
ends are already on main rather than being measured for the occasion.

**`random_plan` alone is the floor, n=10, median 1.2362. Do not pool LF-Shoot into it.** Pooling the
two gives 1.2337 over 21 records, which is close enough to look harmless and is our own method sitting
inside the median our method is compared against.

**The LF-Shoot row is `main1`'s ten final runs.** An eleventh `lf_shoot` record exists in
`main1_tune` at 1.2438, and pooling it in moves the median to 1.2337 — it is a tuning record that ran
half the budget it configured (F-17), so it is excluded here rather than counted. Those same ten runs
also appear a second time in the corpus, as the `lf_shoot_distance_ratio_to_start` column of the
`grn500-random-plan-control` records, identical to twelve decimals: **the control root carries both
arms of its own pairing, so a pooled count over that root double-counts nothing and still mixes our
method with the floor.**

## 2a. AMENDMENT, and it changes the bar this instruction sets

Written after sections 1 to 2 and before any arm has run. **A constant, state-independent plan reaches
the greedy oracle's own level on this task**, so the ladder in section 2 sets the bar far too low and
the experiment as first written could not have distinguished a world model from a memorised gene list.

Measured through the committed harness — the real task config, `graph_spec`/`load_or_build` at data
seed 2, `make_grn_target(graph, pool, 12345, horizon=5, split=None)`,
`make_grn_episodes(pool, 12345, 20)`, scored by `evaluate_grn`, which executes in the true environment:

| arm, same 20 episodes | integrations an episode | `distance_ratio_to_start` |
|---|---|---|
| one uniform plan | 5 | 1.2854 |
| committed `random_plan` median (n=10) | 5 | 1.2362 |
| **constant 5-gene plan, no state consulted** | **5** | **0.5977**, below 1.0 in **20/20** |
| committed greedy oracle (n=1000) | 2,505 | 0.6276, range 0.5285–0.7133 |

The constant plan is `[35, 438, 181, 281, 495]`, the five best non-no-op actions from a 501-action scan
at **episode 0 alone**, applied blindly to every episode thereafter. Nineteen of the twenty are
out-of-sample and all twenty beat doing nothing.

**Out-of-sample, and an interval.** Dropping episode 0 — the one the genes were chosen on — leaves
**0.5975 over the remaining 19, below 1.0 in 19 of 19**, against 0.5977 over all twenty. So the
selection contributes nothing: the constant list transfers. The mean-of-ratios over those 19 is 0.5977
with a **95 % bootstrap CI of [0.5853, 0.6109]**, which excludes both 1.2362 and the oracle's 0.6276.

**That interval still does not license "beats the oracle", and the reason is the one this project keeps
relearning.** The comparison is unpaired: 0.6276 is a *median* over 1,000 records on a *different*
episode set, and ours is a mean-of-ratios over 19. An interval that excludes another population's point
estimate says nothing about a difference between them. Running the oracle on these same episodes would
settle it and costs about sixteen hours here, which is not worth spending to upgrade a claim we do not
need. **The claim that matters is unchanged and is already enough: a state-free constant policy scores
in the oracle's territory at a five-hundredth of its cost.**

**State it as a match, not a win.** 0.5977 sits inside the oracle's range and rests on twenty episodes
against a thousand. And the genes were chosen with the true simulator, so this is an oracle-informed
**control** in exactly the sense the random-plan control is. Its point is not that a constant policy is
good; it is that **the oracle's advantage is reproducible with no state and no planning, and therefore
is not evidence that either matters on this task.**

**Confirmed on the validation construction, which is the one the arms will use.** Rebuilt as the
oracle builds it — `validation_seed` 54321, the configured compositional split, graph seed 2, 100
episodes — the constant five-gene policy scores **0.6536, CI [0.6484, 0.6587], below 1.0 in 100 of 100**,
and 0.6535 with the selection episode dropped. **That graph seed's own oracle records score 0.6548, CI
[0.6507, 0.6590], over 200 episodes on the same construction** — a match to **0.0012**. Unpaired still,
but now within one construction rather than across three, and it needed no sixteen-hour run because the
oracle's records for that seed already exist on the validation construction.

**Two corrections this forces on the figures above.** The oracle's 0.5285–0.7133 is a range over
**two-episode means**, since each record holds two episodes; pooled per episode it is **0.6221 over
2,000 episodes, below 1.0 in 2,000 of 2,000**, and per graph seed it runs 0.5742 to 0.6588 — a spread of
0.085 across ten environments where each seed's own interval is about ±0.004, which is the ten-seeds-are-
ten-environments point again. And the five winning genes are **target-specific**: the validation
construction's list is `[156, 259, 33, 329, 172]`, with **no overlap** at all with the `eval_seed` 12345
list quoted in the table.

**That last fact narrows the claim, and it should.** The constant policy needs **no state and no
dynamics**, but it does need the target: a method still has to infer which five genes from `x*`. So the
honest statement is that this task can be solved without modelling the dynamics at all, not that it can
be solved knowing nothing.

**Why the task is like this.** Doing nothing ranks **9 of 501** here — 492 of 501 knockouts leave the
cells *further* from the target than inaction — and 4 of 501 at both episodes of a second construction,
where 497 of 501 are worse. Two episodes' full 501-action score vectors agree at **Spearman 0.9792**,
the same gene is best at both, and taking one episode's best action at the other captures **100 %** of
the available one-step gain. The ranking a planner must learn is very nearly a constant.

**What this does not say.** It does not say the task is worthless: ranking 501 actions when 492 of them
hurt is a real problem, and a model that cannot do it is genuinely failing. It says the task cannot be
used on its own to argue that a world model plans, because a lookup table scores the same. It also does
not transfer to Push-T-2, whose dynamics are deterministic and whose action space is 25 wide.

## 3. What to build, and the settings are frozen here

One planner, beside the existing one, not replacing it.

At each of the five steps: take the re-observed cell population, score **all 501 candidate next
actions** with the learned model from that state, take the argmax, apply it, integrate, re-observe.
Knockouts persist, as `rollout_plan` documents, so the plan is a set applied in order and a step's
candidate set is every action including the no-op.

Common random numbers within a step, one stream for every candidate, and a separate draw for the
committed transition, exactly as `greedy_oracle_plan` does at `latentflow/eval/greedy_oracle.py:82`
and `:94`. Without that the argmax is partly a draw.

Horizon 5, as the committed task defines it. Not 3, which is what the probe above used.

The existing open-loop entry point is untouched, so every number already in the tables stays
reproducible from the same commit.

## 4. Why this is the experiment rather than a convenience

**A learned model can afford exhaustiveness where the simulator cannot.** Five hundred and one forward
passes at a step is nothing for a network. Five hundred and one simulations at a step is 2,505
integrations, about forty-eight minutes an episode in this session's container at 1.142 s an
integration. The oracle buys its 0.6276 at a price no deployment would pay, and replacing that price
is the only thing a world model is actually for here.

So the comparison this instruction sets up is the honest one: the model and the oracle search the same
space exhaustively, the model pays a thousandth of the cost, and the question is purely whether it
ranks the five hundred and one candidates the way the simulator does. That is condition (II), and it
is measured rather than asserted.

## 5. Pass rule, fixed before anything is scored

**An arm passes if its median lands below the constant-policy control measured on that arm's own
construction, with its interval excluding it.** Beating the 1.2362 floor is necessary and means nothing
on its own, since a fixed five-gene list beats it by 0.64. The floor stays as the lower bracket; it is
not the bar.

**The bar is a recomputed quantity, not a number carried from section 2a, and the earlier draft of this
section was wrong to name 0.5977 as both.** Those are different constructions: 0.5977 was measured at
`eval_seed` 12345 with `split=None`, while the arms run on the validation construction (`validation_seed`
54321 with the configured compositional split), where the same control scores **0.6536**. The two differ
by 0.056, which is wide enough to matter: **an arm scoring 0.62 on the validation construction would beat
that construction's oracle and its constant policy, and still fail a hard 0.5977 bar.** A rule that can
fail an arm for beating every comparator on its own construction is a broken rule.

**This change can let an arm pass that the stray 0.5977 would have failed, and that is the point rather
than a concession**, so it is stated plainly: 0.5977 was never the right bar for an arm on the validation
construction, because it was never measured there. The rule is still strictly harder than the floor it
replaced, it is written before any arm has run, which is the only window D-89 allows, and the comparator
it names is the strongest one available on the arm's own construction rather than the lowest number
lying around.

**So the constant policy is a required column for every arm**, recomputed on that arm's episodes, target
and split, and reported beside its result. Where an arm's own construction already has oracle records —
as graph seed 2 does, 200 episodes on the validation construction — those are reported in the same row.

**A clean failure here is also a result**, and a stronger one than the existing records: it would say
the model cannot rank five hundred and one one-step consequences in a fully observed setting with an
analytic reward, where the same search on the true simulator halves the distance. The existing records
cannot say that, because none of them searched this space.

Every arm recomputes the floor itself rather than citing this section's number, and reports it beside
its result.

## 6. What this instruction does not do

It does not change the metric, which stays `distance_ratio_to_start`. It does not change the reward,
the graph, the targets or the episode construction. It does not tune the planner per arm. It does not
claim the gene task and Push-T share a cause, because the control in section 1 says they do not.

## 7. Scope note

GRN-500-2A is out of scope. The joint greedy search over two agents is
`(n_genes/2 + 1)^2` candidates a step, a different expert and a different budget line, and
`greedy_oracle_plan` raises rather than inventing one. That reasoning stands and is not reopened here.

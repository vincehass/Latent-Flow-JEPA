# VERIFY 174 — PR 159, construction B, F-32 and ESC-024

Branch `orch/118-construction-b`, head `4bd85ec`, three commits, 365 insertions. Reviewed by
reproducing F-32's two decisive numbers at full scale in this container, by running the new tests, and
by reading what construction B changes against what the row says it changes.

## Verdict

**Merge.** F-32 reproduces to four decimal places here, which is the first time a degenerate-policy
level of ours has been confirmed in a second container. One scope note belongs on the row before any
table quotes an A row beside a B row, and it is about what B changes rather than about the number.

## 1. F-32 reproduces exactly, in a second container, at the committed configuration

Graph seed 2, 500 genes, `mean_in_degree` 4, `micro_steps` 1000, `n_cells` 32, horizon 5,
`eval_seed` 12345, 20 episodes, targets from `make_grn_targets`, scored by `evaluate_grn` and
`grn_metrics`:

| policy | their `distance_ratio_to_start` | **mine** | their below-start | **mine** |
|---|---|---|---|---|
| no-op | 0.9890 | **0.9890** | 12/20 | **12/20** |
| F-31's constant list `[35, 438, 181, 281, 495]` | 1.2961 | **1.2961** | 0/20 | **0/20** |

So **the bar under construction B is the no-op, the constant list is far worse than inaction, and the
direction of F-31 reverses under B** — all three as stated. The row's headline is safe to quote.

I did not reproduce `target_blind` at 1.2342; the row already states that it is one construction of
"reads x* only" and therefore the strongest such policy *measured*, never the strongest possible. That
caveat is the right one and it does not need a second witness to stand.

**Provenance gap, minor and worth one line: F-32 cites `/tmp/degen_b.py`**, which no one can run. The
numbers now have an independent witness, so nothing rests on that script — but a row citing a path in
`/tmp` should say "measured, script not committed" rather than name a file as though it could be
opened. Same family as the `0.0475` chance-level comment in PR 153, which was fixed the same way.

## 2. The scope note: B changes two things, and the row attributes the difference to one

`make_grn_targets` builds each episode's target by rolling a random admissible plan **from that
episode's own start cells** (`GRNTarget(..., start_cells=ep.start_cells)`). `make_grn_target` draws
**its own independent start** from the pool (`draw_start_cells(pool, rng, n_cells)` at `episodes.py:108`)
and rolls out from there.

So construction B is not "A with a target per episode". It is that **and** a coupling: under B every
target is reachable from its own episode's start in exactly `horizon` steps, where under A the target
is reachable from an independent draw and from a given episode's start only by accident.

**This is the right design** — an unreachable target makes planning meaningless, and A's independence is
the weaker choice, not B's coupling. But it bears on how the two rows read side by side:

* A table placing an A row beside a B row is varying **two** things, and "the episodes no longer share
  a target" names one of them.
* It plausibly contributes to F-32's own result. Under B the target sits exactly five steps away along
  a specific path, so a blind five-gene list does not merely fail to help, it actively overshoots — 0/20
  below start against the no-op's 12/20. Under A, where the target is a fixed point independent of every
  start, a constant list could sit near it for all episodes at once, which is what F-31 found.

One clause on the F-32 row — that B couples the target to the episode's start while A does not — keeps
a later reader from reading the A/B difference as the target's variability alone.

## 3. ESC-024 is raised correctly, and the half that is cheap really is cheap

The escalation says construction B is complete in the evaluator and reachable by no run, because
`scripts/run.py` calls `make_grn_target` singular at both sites and `gfn_plan_fn` closes over one
`x_star` inside `model_log_reward`. I checked the consequence it draws rather than the inventory:
passing the list to the evaluator alone **would have the planner optimise one target while the
evaluator scores another** — a run that completes and measures nothing. That is the right reason to
refuse a flag, and it is a stronger objection than "the knob is missing".

The division by planner holds: `lf_shoot` and `lf_cem` build their reward per call, so a target per
episode costs one reward construction and no retraining, while `train_tb` trains against a fixed
reward and would need a policy per episode or a goal-conditioned one. And the note that **no shipped
config sets `goal_dim`, so its first run would be its first test**, is the part that should decide the
answer — a campaign number whose regime has never been exercised is not a number.

Option (a) is the right recommendation, and the sentence that makes it safe is already in the
escalation: *do not read (a) as a limitation of the method; it is a limitation of what has been run.*

## 4. The tests, and the API-level guard

10 pass. The design choice worth naming: `evaluate_grn` takes the per-episode targets **as a list
rather than behind a flag**, with a length check against the episode count, so a caller cannot ask for
B and pass A's single target. That removes the failure mode where the two constructions differ by a
boolean and a record says `shared` while the evaluator did something else. `target_construction` is
written into every record, which is what lets a later reader tell the two apart without inferring it.

## 5. A measurement fault of my own, and the most instructive of the three tonight

My first reproduction used `mean_in_degree` 2, `micro_steps` 10 and `n_cells` 20 — my own defaults from
an unrelated probe — against the committed `configs/tasks/grn500.yaml` values of **4, 1000 and 32**.
It returned **no-op 1.0763 (1/20), constant 1.0911 (0/20)**.

Those are plausible numbers in the right range, ordered the right way, and they disagree with F-32.
**A wrong-parameter run does not look wrong; it looks like a failed reproduction of someone else's
work.** I was two commands from reporting that F-32 did not replicate. What stopped it was that the
disagreement was large enough to check the config before writing — had my defaults been closer, the
false finding would have been the more credible one.

The rule this earns: **before reporting a reproduction, print the parameters the reproduction used
beside the ones the claim names.** Not the config file's path — the values.

## Recommendation

**Merge once CI is green** (`4bd85ec` in progress; `56d5416` passed). §2's clause and §1's provenance
line can ride the next touch of `docs/FINDINGS.md`; neither blocks. ESC-024 needs the requester, and
option (a) is what I would put to him.

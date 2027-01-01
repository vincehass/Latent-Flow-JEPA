# VERIFY report 161 — PR 146, the constant-policy control on GRN-500 (F-31, instruction 112 §2a, §5)

**Verdict: the finding is CONFIRMED and holds more strongly than the branch states. One blocking
defect: the pass rule names a number that belongs to one construction, and contradicts its own
recompute clause three paragraphs later.** Reviewed at head `47f23ec`, which added the branch's own out-of-sample check while this was being
written. Everything below was measured
here, through the committed harness, not read off the branch.

## 1. Replicated on the committed validation construction, where it is a dead heat

The branch measures at target and episode seed **12345** with **`split=None`**. The committed task and
the entire oracle corpus use `protocol.validation_seed` **54321** and the configured compositional
split (`configs/tasks/grn500.yaml:split_file`, `scripts/greedy_oracle.py:106-115`). So I rebuilt the
task the way the oracle built it — `sample_graph(2, n_genes=500, mean_in_degree=4)`,
`start_state_pool(graph, 2, burn_in=1000)`, `make_grn_target(graph, pool, 54321, horizon=5,
split=CompositionalSplit.load(...))`, `make_grn_episodes(pool, 54321, 100)` — scanned all 501 actions
at **episode 0 alone**, took the five best non-no-op actions, and applied that plan blindly to all 100
episodes through `evaluate_grn`.

| arm, graph seed 2, validation construction | integrations an episode | `distance_ratio_to_start` | 95 % CI |
|---|---|---|---|
| **constant 5-gene plan, no state consulted** (n=100) | **5** | **0.6536**, below 1.0 in **100/100** | [0.6484, 0.6587] |
| the same, dropping the episode its genes came from (n=99) | 5 | **0.6535** | — |
| **greedy oracle, this graph seed's own records** (n=200 episodes) | **2,505** | **0.6548** | [0.6507, 0.6590] |

**A match to 0.0012, at one five-hundredth of the cost.** The two intervals overlap almost entirely.
The claim in §2a is not merely supported, it reproduces on a construction the branch did not use, with
a different target, a different episode set and a different five genes.

**Both attacks the branch asked for are answered, and `47f23ec` answers the first of them too** — it
reports 0.5975 over the remaining 19 at its own construction, where I get 0.6535 over 99 at the
validation one. Dropping the selection episode moves my figure by 0.0001. So selection leakage
contributes nothing in either construction, and n=20 was enough in direction but not to place the
figure, which the 100-episode interval now does.

**And the pairing `47f23ec` declines as a sixteen-hour job is not needed and was never that
expensive.** The oracle's 200 episodes at graph seed 2 are *already* on the validation construction, so
the matched comparison requires running only the cheap side — the constant policy, 5 integrations an
episode. That is the table above, and it cost 20 minutes in this container. The two figures are not
paired episode by episode, but they are the same graph, the same target, the same episode generator and
the same metric, which is what the branch's 12345-against-the-corpus comparison is not.

## 2. The branch's own comparison crosses constructions in three ways

None of these overturns the finding — section 1 is what settles it — but each would have to be fixed
before the branch's numbers could be quoted as one instrument.

- **Target and episodes.** Seed 12345 with no split against the committed 54321 with the compositional
  split. Different `x*`, different episodes. The five best genes are **target-specific**: mine are
  `[156, 259, 33, 329, 172]`, the branch's `[35, 438, 181, 281, 495]`, no overlap.
- **The oracle's range pools ten environments.** All 1,000 oracle records carry a `graph_seed`, 100
  each for seeds 0 to 9, and **GRN-500's ten seeds are ten environments**. Per seed the oracle reads
  0.6091 / 0.6588 / 0.6548 / 0.5742 / 0.6484 / 0.6282 / 0.6344 / 0.6193 / 0.5767 / 0.6288 — a spread of
  0.085 **between** environments, while each one's own 95 % interval is about ±0.004 wide. The quoted
  0.5285–0.7133 is therefore mostly between-graph variation, not uncertainty about any one figure.
- **And it is a range over 2-episode chunks.** Each oracle record holds exactly two episodes
  (`extra.per_episode` length 2, `config.episodes: 200` over 100 records a seed), so the extremes of
  that range are two-episode means. Pooled per episode the oracle is 0.6221 over 2,000 episodes, per
  episode median 0.6252, and **below 1.0 in 2,000 of 2,000**.

So "0.5977 sits inside the oracle's 0.5285–0.7133" is true of a number that is not the oracle's figure
for any environment. On the matched environment the right statement is **0.6536 against 0.6548**.

## 3. The blocking defect: the pass rule contradicts itself

§5's first sentence is "**An arm passes if its median lands below 0.5977**", and DEV-033's amended
bullet and F-31's final clause both repeat that number as the bar. Three paragraphs later §5 says
"**The constant policy is a required column for every arm, recomputed on that arm's own episodes rather
than cited from here**". **Those are different rules and section 1 shows they differ by 0.056** — more
than the whole width of either interval. An arm evaluated on the committed validation construction
faces a constant-policy control of **0.6536**; an arm scoring 0.62 there would beat the oracle, beat the
constant policy, and still fail a bar written as 0.5977.

**The recompute clause is the one that is right**, and it is already in the instruction. The fix is to
make the bar the arm's own recomputed constant-policy figure, and to demote 0.5977 to what it is: that
quantity measured at one construction, with 0.6536 beside it as the same quantity at another.

**I have not made that change.** Loosening an absolute number to a recomputed one could let an arm pass
that 0.5977 would have failed, so it is a pass-rule decision and belongs to the session that wrote it,
inside D-89's window — which is still open, since nothing has run.

## 4. The mechanism, independently confirmed a third time

On the validation construction at graph seed 2, **doing nothing ranks 6 of 501** — 495 of 501 knockouts
leave the profile further from the target than inaction. The branch reports 9 of 501 on its own
construction and 4 of 501 on another. Three constructions, three different targets, the same fact.

This is the sharper form of report 160's §1 and it is the same quantity measured there: with all 501
one-step scores in hand, a random 32-wide search captures 0.076 / 0.004 / −0.008 of the gain available,
and the return to width is smooth — 128-wide buys about half, 256-wide four fifths.

## 5. One narrowing of the claim

"The task cannot distinguish a world model from a memorised gene list" is right about planning and
slightly too strong about memorisation: the winning genes differ entirely between the two targets, so
the list is **per target**, not universal. A method that reproduces this control still has to infer
which five genes from `x*`. That is a weaker problem than planning and it is not nothing, and §2a's own
framing — that the oracle's advantage needs neither state nor planning — carries the point without the
stronger clause.

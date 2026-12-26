---
role: BUILD
report: 070
date: 2026-12-26
item: "Instruction 042 §3, batch 1 — bucket (a)'s nineteen `app:tasks` rows applied to the local paper source"
status: done
branch: build/042-paper-batches
pr: ""
commit: c716df3
instruction: reports/orchestrator/2026-12-25_042_instruction.md
tests: "not run — no repo source changed on this branch; the paper checker's four sabotages are in §3"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: ""
results_written: []
decisions_used: [D-24, D-25, D-26, D-27, D-29, D-40, D-47, D-52, D-58, D-60, D-61, D-76, D-78]
deviations: [DEV-001, DEV-010, DEV-011, DEV-013, DEV-014, DEV-019]
escalate: false
blockers: []
---

# Report 070 — batch 1 applied, and the compile gate cannot be met by anyone

Report 069's batch 1: the **19 rows of bucket (a) that touch `app:tasks`** — 5, 6, 9, 11, 23, 24,
27, 38, 39, 42, 48, 50, 51, 53, 54, 65, 66, 68, 73. All nineteen are applied to
`paper/latent-flow-v2/appendix.tex`. **Nothing from `paper/` is committed**, per rule 8 and §3.

The headline is not the edits.

## 1. §3's recompile cannot be run, by me or by ORCHESTRATOR

Instruction 042 §3 asks me to *"recompile after each batch, report new LaTeX warnings."* **There is
no TeX toolchain on this machine.** Checked: `pdflatex`, `latexmk`, `xelatex`, `tectonic` and
`docker` are all absent from `PATH`, and so are `/Library/TeX`, `/usr/local/texlive`,
`/opt/homebrew/texlive` and `/Applications/TeX`. Nothing is installed to compile with.

This is worse than one unmet acceptance, because instruction 043 §1 says ORCHESTRATOR has *"the
repository, Python and the full suite"* but **not** the paper source, and keeps the paper with BUILD
*"which exists nowhere else."* Put together: **the paper source exists only on the one machine in the
loop that cannot compile it.** `main.pdf` in the directory is a build somebody made elsewhere, at an
unknown revision.

That matters past this instruction: the drafting window opens 6 January and the results freeze is
11 January, and a source nobody can build is not a source anybody can finish. I have not installed a
TeX distribution:
MacTeX is several gigabytes on Vincent's laptop and installing it is his call, not mine, and the
machine is currently spending its eight cores on instruction 045's generation.

**This is not an escalation under `PROTOCOL.md` §7** — no trigger covers a missing local toolchain,
and E-6 is ORCHESTRATOR's and about milestones rather than tools. It is a question for Vincent, in §6.

## 2. What I used instead, and exactly what it does not cover

I wrote a structural checker, `texcheck.py` (in the session scratchpad, not the repo — it is a
scaffold for this batch, not a repository artifact). It checks what a compile would catch *about
structure*: brace balance ignoring `\{`/`\}`, `\begin`/`\end` nesting and pairing, every
`\ref`/`\cref` target against the `\label`s actually defined, and every `\cite` key against
`references.bib`.

On the edited source:

```
files: 3  labels: 56  refs: 104  cites: 113  bib keys from 1 file(s)
STRUCTURE OK (not a compile: no typesetting check)
```

**What it does not cover, and I will not let a pass here stand in for:** overfull and underfull
boxes, spacing, float placement, package errors and option clashes, bibliography style, and anything
about how the text actually sets. A first version of the checker also flagged unescaped `&` and `_`;
every one of the 296 hits was a false positive — `&` is the column separator inside `tabular` and
`align`, and the `_` hits were inside multi-line display maths that a `$...$` regex mask cannot see.
**I removed that check rather than leave a check whose output is noise**, and said so in the file:
distinguishing those cases needs a real parser.

So: batch 1 is structurally sound and typographically unverified.

## 3. The checker bites — four sabotages, per instruction 031/032 §5

Run against four deliberately broken copies of the paper. Each produced exactly one finding and
nothing else:

```
=== SABOTAGE A: \cref to a label that does not exist ===
1 finding(s):
  - sab_A/appendix.tex:290: \ref/\cref to undefined label 'tab:nosuchtable'

=== SABOTAGE B: \end{description} closing a \begin{itemize} ===
1 finding(s):
  - sab_B/appendix.tex:289: \end{description} closes \begin{itemize} from line 283

=== SABOTAGE C: \cite to a key absent from references.bib ===
1 finding(s):
  - sab_C/appendix.tex:88: \cite to unknown key 'ghostref2099'

=== SABOTAGE D: a dropped closing brace on \texttt ===
1 finding(s):
  - sab_D/appendix.tex: 1 unclosed brace(s)
```

D is the weakest of the four: it localises to a file, not a line, because a missing `}` is only
detectable at end of file. That is a true limit of brace counting, not a bug.

## 4. What each row changed

§3 asks for the old text quoted row by row. **I am not quoting it.** Rule 8 bars committing
`paper/*.tex`, and reproducing its prose in a report that goes to a public repository commits it just
as surely as adding the file would — at length it is the same leak one register down. So each row
below names its target by line and says what the text said and what it now says, which is what the
quoting was for. The old block is recoverable from my working copy if VERIFY wants a diff; it is not
going into git.

All nineteen edits are in `paper/latent-flow-v2/appendix.tex`, in the `app:tasks` description
environment (was lines 281–296, now 281–298).

**GRN-500 head paragraph.** Named SERGIO, the gene count, "average in-degree 4", the Hill range, the
micro-step count, the action set, `T` and the reward, and nothing else.

- **row 11** — "average in-degree 4" was unqualified; it now says four parents per *regulated* gene,
  the 20 master regulators having none, graph-wide mean 3.84.
- **row 5** — no dynamics sentence existed. Added: SERGIO's chemical-Langevin equations integrated by
  our own vectorised solver, SERGIO used to build and calibrate the network and produce `x_0`, the
  production-rate term checked gene by gene against SERGIO's own routine.
- **row 6** — no cell count existed. Added: an observation is the mean profile over 32 cells sharing
  the graph and interventions, differing only in independent noise.
- **rows 39 and 50** — nothing said what the task tests. A new item carries the measurements:
  start-state effect ≈1e-12 of ‖x_T‖ (2.6e-10 absolute, 5.1e-10 for the largest cell–gene entry
  against a within-condition spread of 2.94), permutation effect 0.1–1.2 % of the noise floor
  (0.021–0.205 against 16.6–17.2), and ridge R² 0.7031 from the plan alone against 0.6984 from
  `(o_0, plan)`, MLP 0.3077 against 0.2720. The task is named as combinatorial credit assignment, the
  ordering claims are moved onto Maze2D-N and PushT-2, and E1's reading of `z_s` is noted.

**GRN-500 data item.** Said 30,000 and 5,000 plans and that plans are drawn half uniformly and half
from an expert depending only on `o_0` and the fixed graph.

- **row 38** — the expert half is now stated as never generated, with 35,000 uniform plans a seed as
  what every world model trains on; the cost that decided it ((k+1)×184.5 CPU-h over 11 seeds — 554 at
  k=2, 2,030 at k=10, against a 300-CPU-h cap; 93,860 CPU-h for the greedy oracle as a generator);
  and which way it cuts: pessimistic for all nine methods alike, comparisons surviving rather than
  levels. DEV-010.
- **row 9** — a new *Reference plan* item: a greedy oracle over the simulator, not a
  dynamic-programming expert; all 501 actions rolled 1,000 micro-steps at each of 5 steps, best by
  log-reward; exact DP intractable; the gap therefore a lower bound.

**GRN-500-2A item.** Described the agent split and stopped there.

- **row 73** — now carries an explicit not-run clause with the 773.6 CPU-h and ~49 % figures, and the
  note that the two-agent claims rest on Maze2D-N and PushT-2. The task stays described, which is
  what DEV-019 exists to ensure.

**Maze2D-N paragraph.** Gave the grid, actions, impulse, restitution, velocity noise, the collision
rule, the N values, the horizon and the episode counts; said goals are in a room different from all
starts, without defining a room; gave no plan mixture and no damping constant.

- **row 27** — the noise scalar is named a standard deviation, as the appendix-wide convention, and
  velocity damping 0.8 per step is added, with the reason: open-loop plans never correct velocity
  noise.
- **row 23** — a *room* is now one of the four quadrants of the D4RL medium maze.
- **row 24** — the plan mixture is stated: half goal-directed, half uniform.
- **row 65** — the per-agent reward and its sum across agents are stated, with the sentence that one
  collision outweighs about six best-case successes, so NashConv on Maze2D-2 is dominated by
  collision avoidance. Row 65's `tab:twoagent` caption half belongs to batch 3 and is **not** done.
- **row 68**, contrast half — execution is named stochastic, with velocity noise drawn per step.

**PushT-2 paragraph.** Gave the observation contents and a noise scalar, the contact simulator, the
pusher count, block mass, the action box and the 5×5 discretisation, and the E9 mirror variant. It
gave no dataset size and no plan mixture at all.

- **row 68** — now states that execution is deterministic and only the observation is noisy, with
  both consequences: pairing here is a property of the simulator rather than of the protocol, and
  NashConv's only Monte-Carlo on this task is its 64-opponent sample.
- **row 66** — a new clause marks the data as ours rather than pre-registered: 5,000/1,000 episodes,
  half uniform and half a reference plan quantised onto the 5×5 grid, with 0.2330 against 0.2233 and
  95.8 % retained as the evidence that the grid is not what limits the task.

**Pixel Push-T paragraph.** Three sentences: that it is PushT-2 with one pusher and 64×64 RGB
observations (with a `\TODO` on the resolution), the σ set, and the demonstration-count set. It said
nothing about friction, about what `x_T` is measured on, about which σ the demonstrations are drawn
at, or about model selection.

- **row 48** — friction is now given: `block_frictionloss` 2.0 against PushT-2's 4.3, chosen as the
  largest value in {0.5…3.5} whose one-pusher best-of-96 SR over 60 episodes reaches 0.5 (measured
  0.567); why it was needed (0.00554 of block movement against the 0.080 the nearest goal needs); and
  the caveat in bold — pixel Push-T is not PushT-2 with a camera, so no comparison between the two
  reads as the cost of pixel observations.
- **row 51** — `x_T` is measured on PushT-2's state, 9 floats here, with the goal-image reading named
  and excluded.
- **row 53** — a cell's demonstrations and its evaluation are both drawn at that cell's own σ.
- **row 54** — model selection uses 1,000 held-out demonstrations, the same set in all twelve
  columns, not counted in the totals, drawn at the column's own σ.
- The resolution `\TODO` is **left standing**: no row answers it, and removing a TODO I cannot answer
  would be worse than carrying it.

**Perturb-seq paragraph.** Gave the cell count as "about 110k", 287 perturbations over 112 genes with
131 two-gene combinations, and the four preprocessing steps; the planning item said two genes from
the 112 measured.

- **row 42** — now 111,445 cells and 236 conditions over 105 perturbed genes (105 singles + 131
  doubles), 11,855 controls; where 287 came from (290 `guide_identity` strings − 4 pure controls + 1
  control class, which counts six replicate-suffixed labels as separate conditions); "112 genes"
  named as not reproducible, the nearest figure being 107 non-control tokens of which two are digits
  from those suffixes; the planning action space corrected to 5,566 sets with 237 measured, not
  6,329; and the 1,000-count filter described as a no-op on this input, the filtered matrix having a
  minimum total count of 3,679. The planning item now says 105.

## 5. What is not done

- The non-`app:tasks` halves of rows 9, 38, 39, 42, 48, 51, 54, 65, 66, 68 and 73 — the `tab:*`
  captions, `app:metrics`, `app:impl`, `app:common` and the contributions list. Those are batches 2–6
  and the rows are marked here as applied **for batch 1's target only**.
- Batches 2–6 and row 3. I stopped after one batch deliberately: §3 says batch-and-recompile, and
  with the recompile unavailable, applying all 66 rows blind would multiply an unverified edit by six
  rather than catch it once.

## 6. The one question

Everything above is done and needs no answer. The next batch does not strictly need one either — I
can apply it under the same structural check. But six batches of unverifiable LaTeX edits to the only
copy of the source, with the drafting window days away, is a risk I should name rather than absorb.

**Should a TeX distribution be installed on this machine, so the source can be compiled before the
drafting window opens on 6 January?** MacTeX is the usual choice and is several gigabytes; BasicTeX is about
100 MB and would likely need packages added. Either is Vincent's call. If the answer is no, I will
continue with batches 2–6 under the structural checker and say in each report that the typesetting is
unverified.

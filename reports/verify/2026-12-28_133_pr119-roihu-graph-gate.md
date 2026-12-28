# VERIFY report 133 — PR #119, instruction 102 §0 and §1: the graph gate and the regeneration job

- Branch `orch/105-roihu-graph-gate`, reviewed at `1f1c741`.
- Verdict: **PASS WITH NOTES.** Two new files, 174 added lines, nothing changed or removed.
- Every figure below was measured in this container, not read off the diff.

## 1. The template's own claims

**The secrets scan is clean.** `--account` is not in the file: it is passed as
`sbatch --account="$ROIHU_ACCOUNT"`, so the project id stays out of the public repo, and there is no
username, no home or scratch path and no login hostname anywhere in either file. The cluster's name
appears, as LUMI's and Fir's already do in `docs/BUDGET.md` and ten other templates.

**The array arithmetic is exact.** `seed = task / 24`, `shard = task % 24` over `--array=0-239`
enumerates **240 distinct (seed, shard) pairs**, seeds 0-9, 24 shards each, of which **40** are the
`shard >= 20` top-up. At 1,750 plans and the measured 3.6054 CPU-s per plan a task is **1.75 h**
against the template's `--time=04:00:00`, so the limit carries 2.3x headroom.

**The budget citation holds at its source, including the direction of its own discrepancy.**
`docs/BUDGET.md` records the original run as jobs 10162070 and 10162075-83, **200/200 COMPLETED**, and
the top-up as **40/40** — i.e. the same 240 tasks this template submits — at 352.7 + 60.6 =
**413.3 CPU-h**. 240 x 1,750 plans at 3.6054 CPU-s projects **420.6**, and the gap is the top-up
skipping an inadmissible plan before paying for it, which is exactly what BUDGET's own row says
(60.62 measured against 70.5 projected, for that reason).

**`--split-file data/splits/grn500_compositional.npz` resolves.** The file is **tracked** (4,865 B)
and the path is relative, which works because line 32 does `cd "$ROOT/repo"` first. Had it been an
untracked generated artifact, 40 of the 240 tasks would have failed after the other 200 had been paid
for.

## 2. `--record-steps`, reproduced to the byte on a second machine

Ten plans each way at the real GRN-500 settings, this container:

| | bytes on disk | `cpu_s_per_plan` |
|---|---|---|
| without `--record-steps` | **41,155** | **5.2868** |
| with | **111,789** | **5.2891** |

Both byte figures are the template's own, **to the byte**, from a different machine — so they are a
property of the format and not of the orchestrator's container. The ratio is **2.7163x**.

**The time cost is 0.042 %, and the template's "under 2 %" is right for a reason worth stating.** Wall
clock gave 110 s against 115 s, **+4.5 %**, which would have read as a real cost; nearly all of both is
the one-off graph and pool build, and the honest quantity is the per-plan figure above. A ratio of two
wall clocks on a run whose fixed cost dominates measures the fixed cost.

**The flag adds a key and perturbs nothing.** All **ten** shared arrays are bit-identical between the
two shards; the eleventh, `o_steps`, is **(10, 4, 500) float32** — plans x the four intermediate steps
of `horizon: 5` x genes. Uncompressed the payload per plan goes 1,000 floats to 3,000, exactly **3.000x**,
and compression recovers the difference between that and the measured 2.7163.

**No torch on the generation path**, checked by running the module and reading `sys.modules`, not
assumed.

## 3. The guard that caught the ordering, and what it is worth

`tests/test_submit_sh.py` is **116 passed** at this head. Two sabotages on the new template, each with
its anchor asserted before the run:

| sabotage | result |
|---|---|
| the export moved back **before** `source "$VENV/bin/activate"` | **1 failed**, 115 passed |
| the export deleted outright | **1 failed**, 115 passed |

Both name `test_every_template_pins_pythonpath_to_the_checkout_it_runs_from[roihu_gen_array.sbatch]`
and nothing else, and the tree was restored after each.

**The parametrisation is non-vacuous on every template, which is the part a reader should not have to
take on trust.** All **17** `slurm/*.sbatch` carry both idioms, so no template passes this test by not
containing the lines it compares. That is what makes "a template added later must not be able to miss
this" true rather than aspirational, and this PR is the first template added since the test, so the
claim has now been tested once.

## 4. The gate script

Run end to end at seed 0: **all nine fields reproduce, exit 0, built in 52.3 s** — the docstring's
"about a minute", and the third independent reproduction of these nine values.

**Negative control**, one hash perturbed after `graph_identity` returns: **1 of 9 differ, exit 1**, and
the record is still written carrying `identity_reproduces: false`, `fields_matching: 8`,
`differing_fields: ["steady_state_sha256"]` — the docstring promises a record whichever way the
comparison goes, and it delivers one.

**The vacuous case is visible rather than prevented, and here that is enough.** `differing` iterates
`want`'s keys, so an empty reference would print "all 0 fields reproduce" and exit 0. All **ten**
committed records carry **nine** fields, and `fields_compared` is in the record, so the failure mode
announces itself in the artifact instead of hiding in an exit code.

## 5. Notes

**(a) The corpus triples, and the template says the ratio without saying the size.** At the measured
2.7163x, `docs/BUDGET.md`'s **1.2 GB** corpus becomes **≈3.3 GB**. The same comment block documents the
project's disks as full when it was written, 10T of 10T and 1.1M of 1.1M files, so a reader has to do
this arithmetic themselves before they can act on either sentence. The second half is the reassuring
one and belongs beside it: the regeneration writes the **same 240 files**, so the inode quota — the
other exhausted one — is untouched, and only bytes grow.

**(b) `_smoke/` stops being a reliable marker of smoke, and that reaches a paper argument.**
`--results-root "$ROOT/results/_smoke"` follows the established convention exactly: all **33** existing
`pilot-grn-cost` records are already there. But report 132 defended the HWM and LatDiff drop on
"4 of 4 HWM records are under `_smoke/`, so no measured comparison is being discarded". After this job
`_smoke/` holds **273** cost records of a 413-CPU-h production corpus. That verdict survives, because it
rested on the records' content and on the 146x appearing in none of them rather than on the path alone
— but the path is no longer a test, and anyone who reuses it as one will mislabel 273 records.

**(c) The gate's default is one seed of ten.** The identity is per-seed, so a pass at seed 0 says the
machine is deterministic for that build and nothing about seeds 1-9, each of which gets its own graph.
At 52.3 s a build, all ten cost about **nine minutes** against the 413 CPU-h they protect, so the
default is the only cheap thing here worth not economising on.

---

## Addendum — the three fixes at `baf37ac`, reviewed on that head

A verdict at one sha does not cover a later head, and `--all-seeds` is new code with a refusal path,
so it gets its own measurements rather than a reading of the diff.

**All three notes landed, and accurately.** The template now carries the `cpu_s_per_plan` basis with
the sentence about why the wall-clock ratio is the wrong instrument, the unchanged file count beside
the disk comment, and the `_smoke` caveat at the call site — including the point I had not made, that
these records sit under `$ROOT` rather than in `results/`, so nothing enters the repository until
somebody copies it.

**`--all-seeds`, verified both ways.** The refusal fires and exits 1 *before any build*, and it is
scoped: `--seed 1 --workdir /tmp/one` still proceeds to a build, which is the documented per-seed use.
`failed = [s for s in seeds if not check(...)]` is a comprehension, so a mismatch at seed 0 still runs
the other nine and writes all ten records — the right trade, given that the docstring argues a
mismatch is the more valuable result.

**Seed 7 reproduces all nine fields in 42.3 s** — a seed neither container had checked, so three of the
ten are now confirmed across two machines (0 and 7 here, 3 on the orchestrator's).

### The per-seed claim is now measured rather than reasoned, and it is stronger than it reads

Across the ten committed references, `edges_sha256`, `edge_weights_sha256`, `steady_state_sha256`,
`pool_sha256` and `x_star_sha256` each take **ten distinct values** — seed 0's `52cdb82f02f2f423`
against seed 7's `9844caeb3ed19c08`. So a pass at one seed tests nothing whatever about the other
nine's hashes, and `--all-seeds` is not ceremony.

**The other side of the same measurement, which the "all nine fields" headline hides:** `n_genes`,
`n_edges` (1,920) and `mean_in_degree` (3.84) are **identical across all ten seeds**, and `graph_seed`
is the input. Four of the nine fields discriminate; a machine that built a different graph but kept the
edge count would still print four OK lines. Nothing to fix — the hashes are the test and they are
exact — but "9 of 9" is not nine independent checks, and a mismatch report should be read by which
fields differ rather than by how many.

### REQUIRED — the rule the new comment cites is in neither document a reader would open

The call-site comment says "rule 7 forbids aggregating `_smoke`". **`PROTOCOL.md`'s rule 7 is about
protocol deviations needing a `docs/DEVIATIONS.md` line and an approval, and the string `_smoke` does
not occur in `PROTOCOL.md` at all.** The rule is **`prompts/BUILD.md` rule 7** ("Smoke runs may be
dirty but go under `results/_smoke/` and are never aggregated"), with the verification half at
`prompts/VERIFY.md:64` ("no `results/_smoke/` file is aggregated"). Someone following the citation to
the protocol finds a rule about deviations and concludes either that the comment is confused or that
the constraint does not exist.

**And the reason this is worth more than a reference fix: the rule lives only in the two agents'
prompts.** It is in no register — not `PROTOCOL.md`, not `DECISIONS.md`, not `DEVIATIONS.md`. This job
is about to put **273 cost records of a 413-CPU-h production corpus** in that directory, and the only
thing standing between them and a table is a sentence in a prompt file. Cite the two prompt lines, and
the rule is worth a decision row of its own now that the directory's contents have stopped matching
its name.

---

## Second addendum — the corpus size, which I quoted as a point estimate and should not have

Note (a) above says the corpus goes from 1.2 GB to "about 3.3 GB". **That figure is a small-sample
ratio applied to a corpus total, and it is probably too low. The honest answer is a range, 3.1 to
4.4 GB, and one real shard settles it.**

A second measurement, to separate fixed bytes from marginal: **40 plans with `--record-steps` is
429,143 B** against 111,789 at 10. Fitting the two points exactly gives **10,578 B a plan and 6,004 B
fixed per shard**, so a real 1,750-plan shard projects to **18.5 MB** and 240 of them to **4.44 GB** —
**36 % above** what the ratio gave.

**Why the two disagree, which is the part worth keeping.** The 2.7163x was measured at ten plans and
then multiplied into a figure measured at 1,750. On the same arrays the without-case compresses from
**4,116 B a plan at n = 10 to 2,857 at n = 1,750** (`docs/BUDGET.md`'s 1.2 GB over 420,000 plans) — a
factor of **1.44 better at scale**. So:

| | projected corpus |
|---|---|
| ratio method (what note (a) used) | **3.26 GB** |
| two-point fit, no gain from scale | **4.44 GB** |
| two-point fit, the same 1.44 gain the without-case shows | **3.09 GB** |

Which is right depends on how `o_steps` compresses at 1,750 rows, and nothing measurable here in under
a couple of hours decides it.

**Two consequences.** A disk request should be sized at the **top** of the range, because the downside
is asymmetric on a partition the template itself records as 10T of 10T. And the first real shard
discriminates at once: **`shard_bytes_on_disk` near 18.5 MB means the fit holds and the corpus is
≈4.4 GB; near 12.9 MB means it compresses like the without-case and the corpus is ≈3.1 GB.** Stated
before those shards run, so it is a prediction rather than a reading.

**The fault is mine and it is a familiar one wearing new clothes: a ratio is a quantity measured at a
scale, and multiplying it into a total measured at another scale is the same error as reading a value
off the wrong level of a record.** It passed my own review because 2.7163 was measured to four figures
and to the byte on two machines — precision in the ratio said nothing about whether it transfers, and
the four figures are exactly what made the product look measured.

#!/usr/bin/env python
r"""summary.json -> paper/tables/<table>.tex (generated; never hand-edit the output).

Item M4.4a. One generated file per paper table -- `tab:grn`, `tab:cipe`, `tab:twoagent`,
`tab:robust` and the ablation table -- each printing `IQM [lo, hi]` and keeping `\TBD` for every
cell without a VERIFY-passed value.

    python scripts/make_tables.py                      # all five, into paper/tables/
    python scripts/make_tables.py --only tab:grn
    python scripts/make_tables.py --allow-unverified   # preview; stamps the output UNVERIFIED

**A cell is printed only if four things hold**, and `\TBD` otherwise. This is the whole substance of
the script, so it is stated here rather than left in the code:

1. `results/<experiment>/summary.json` exists and holds that (task, method, metric);
2. the cell has **all ten** seeds, 0-9 (`latentflow.utils.seed.EVAL_SEEDS`);
3. a VERIFY report in `reports/verify/` carries `verdict: PASS` or `PASS-WITH-NOTES` for the item
   that owns the experiment;
4. that report's `commit_checked` is a prefix of the commit the numbers were produced at
   (`_git_sha` in the summary), and the cell's numbers come from a single commit.

(4) is the one that makes this more than a formality. A VERIFY pass is a statement about one commit;
numbers produced at a different commit were never checked, however green the report looks. So a
re-run after a code change goes back to `\TBD` until it is re-verified, which is the behaviour the
protocol wants and the opposite of what a `verdict: PASS` alone would give.

**There is no second statistics implementation here** (`prompts/BUILD.md` 3). Every printed interval
is recomputed from the stored `per_seed` list by `latentflow.stats.aggregate.summarize_cell` -- the
same function `scripts/aggregate.py` used to write the file -- and cross-checked against the stored
`iqm`/`ci_low`/`ci_high`. A disagreement is fatal: it means the summary was hand-edited or written
by something else, and the generated table would then carry numbers no committed code produced.

`\TBD` and `--` are different and must stay different. `\TBD` means "no verified value yet", a fact
about the schedule. `--` means the cell does not exist -- GEARS has no planning columns because it
is prediction-only -- a fact about the experiment. A table that rendered them alike would report a
missing run as a structural absence.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.stats.aggregate import summarize_cell
from latentflow.utils.seed import EVAL_SEEDS

TBD = r"\TBD"
ABSENT = "--"
# How closely a recomputed interval must match the one in summary.json. The bootstrap is seeded, so
# this is float round-trip noise through JSON and not sampling variation.
CROSS_CHECK_TOL = 1e-9

PASSING_VERDICTS = ("PASS", "PASS-WITH-NOTES")

# Where each column's number has to come from, so that a column which can never be filled says so
# instead of printing \TBD for ever. Checked two ways: `tests/test_make_tables.py` asserts the
# partition covers every column, and `main` prints the pending ones on every run.
#
# "runner" means a key `scripts/run.py` or `latentflow/eval/episodes.py` writes into
# `metrics` today -- grep-verified, not assumed. Everything else names the item that has to wire
# it up; until then the column is structurally blank and no amount of VERIFY passes will fill it.
METRIC_SOURCES = {
    "success_rate": "runner",
    # D-41. Recorded since instruction 020 item 5 wired Maze2D-N's phase 2: `maze_metrics` writes
    # it and `scripts/run.py`'s maze block carries it into the record.
    "success_rate_agent": "runner",
    "optimality_gap_log": "runner",
    # `tab:collapse`'s three (instruction 034 §3). `latent_health` wrote them only on the
    # `--phase1-only` path until this item; a full run records them too, which is what lets the
    # table read the four external baselines -- each of which trains its own phase 1 inside a full
    # run and never appears in a sweep (D-67) -- without a run of its own.
    "val_effective_rank": "runner",
    "val_decoder_r2": "runner",
    "val_decoder_r2_rollout": "runner",
    "plan_seconds_median": "runner",
    # Pre-registered columns whose eval function exists in `latentflow/eval/` but which no runner
    # puts into a result record yet.
    "cjas": "M2.2 (eval.cjas and finite_difference_jacobian exist; D-16 settles the construction and BUDGET.md now prices it at 58.9 CPU-h for 10 seeds; the per-seed simulator Jacobian has not been generated -- report 063)",
    "cipe": "runner",
    "trajectory_diversity": "runner",
    "de_gene_f1": "runner",
    # Both of `tab:twoagent`'s built groups record it, each through its own samplers and its own
    # true reward -- `latentflow/eval/maze2d.py::maze_nashconv` and
    # `latentflow/eval/pusht2.py::pusht2_nashconv` -- under `scripts/run.py --nashconv`, which
    # refuses any other task rather than pretending a third task's reward is one of these.
    # Still pending because the group that is NOT built, GRN-500-2A, needs a third
    # (instruction 032 §1's canary), and METRIC_SOURCES is keyed by metric alone.
    # NOT changed to "runner" here, and the reason is worth stating: the key is read by three
    # groups and D-78 cuts two of them. PushT-2's column is kept and `pusht2_nashconv` records it;
    # Maze2D-2's column is cut (its reward is mostly exact zeros) and GRN-500-2A is cut entire, so
    # its samplers will not be built. The column is therefore write-ready for the only group still
    # in scope, and this entry stays pending because `METRIC_SOURCES` is keyed by metric alone and
    # cannot say "runner for one group and cut for two". Resolving that is a table-rows question,
    # not a wiring one (report 057 §4).
    "nashconv": ("M3.1 (PushT-2 records it since item 5 and its column is KEPT; Maze2D-2's column "
                 "and GRN-500-2A entire are cut by D-78, so GRN-500-2A's samplers will not be "
                 "built)"),
    # Columns of experiments that have not been built at all.
    "unseen_success_rate": "M2.3 (Main-2's held-out split)",
    "seen_unseen_gap": "M2.3 (Main-2's held-out split)",
    # `tab:robust`. **Two counts, both correct, and they are not the same count.** The
    # pre-registered table has **twelve columns** -- five sigmas and seven demonstration counts,
    # which is what D-61, DEV-014 part 3 and `PAPER_TODO` 54 mean by "all twelve columns", and what
    # the sweep emits as keys over `cells()`' eleven configurations. **`TAB_ROBUST` declares six of
    # them**, so six cells are read by no printed column. `scripts/run.py`'s pixel branch records each cell under its
    # own column name since report 057: `robust_sweep.metric_suffixes` decides which axes a cell is
    # named on, so a left-half cell is not filed under the demonstration column it happens to sit
    # at, and the shared cell carries both keys as D-59 intends. The runner writes them; what is
    # still owed is the sweep itself (M4.1, pixel Push-T, eleven cells x 10 seeds).
    "success_rate_demos1": "runner",
    "success_rate_demos5": "runner",
    "success_rate_demos500": "runner",
    "success_rate_sigma0.0": "runner",
    "success_rate_sigma0.1": "runner",
    "success_rate_sigma0.5": "runner",
    # Main-5, Perturb-seq. Written by `scripts/run_perturbseq_prediction.py` (report 038) -- the
    # three metrics per stratum, and the strata are the appendix's own. On Norman 2019 only
    # `both_singles_seen` is non-empty (every double's genes appear as singles), so the other two
    # columns are structurally \TBD on this dataset and the caption has to say so rather than
    # leave a reader to read an empty cell as a failure.
    "mae_both_singles_seen": "runner",
    "de_gene_f1_both_singles_seen": "runner",
    "pds_both_singles_seen": "runner",
    # Written by the same runner and empty on this dataset, which is a fact about Norman 2019
    # and not a missing implementation -- the caption says so and the cells are \TBD.
    "mae_one_single_seen": "runner",
    "de_gene_f1_one_single_seen": "runner",
    "pds_one_single_seen": "runner",
}


# --------------------------------------------------------------------------------------------
# the table specifications
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """One column: a header, the metric behind it, and which direction is better."""

    header: str
    metric: str
    better: str = "up"              # "up" | "down" | "none" -- which way is better, for BOLDFACE
    # Whether `rendered_header` prints the arrow. Split from `better` on VERIFY's required fix to
    # #77: one field was carrying two questions and the answers differ. `TAB_ROBUST`'s six columns
    # are all `success_rate_*`, where up plainly is better, and they were set to `"none"` for the
    # only reason that field then had -- to suppress an arrow in a header that is a sigma value or a
    # demonstration count, where "$0.1 \uparrow$" would read as a claim about 0.1. The side effect
    # was that `apply_boldface` opted the whole table out, so the one robustness table in the body
    # got no boldface and no caption sentence, and **nobody decided that**: it fell out of a
    # typographic choice made before the boldface pass existed. Flipping those six to `"up"` would
    # have put six arrows back. So the questions are separated, and a column that genuinely has no
    # direction still says `better="none"`.
    arrow: bool = True
    task: str | None = None         # for grouped tables, which task this column reads
    digits: int = 3
    # Overrides `METRIC_SOURCES[metric]` for THIS column. METRIC_SOURCES is keyed by metric alone,
    # which is right when a metric is written everywhere or nowhere -- but `optimality_gap_log` is
    # written by the GRN runner and by no other, so one key cannot describe both. Without this the
    # two-agent columns claimed a runner writes them, and the tooling whose whole job is to tell
    # "not yet run" from "not yet built" reported the wrong one.
    source: str | None = None

    def owner(self) -> str:
        return self.source or METRIC_SOURCES[self.metric]

    def rendered_header(self) -> str:
        arrow = ({"up": r" $\uparrow$", "down": r" $\downarrow$", "none": ""}[self.better]
                 if self.arrow else "")
        return f"{self.header}{arrow}"


@dataclass(frozen=True)
class Row:
    """One row: a label, the (task, method) it reads, and any cells that do not exist."""

    label: str
    method: str
    task: str | None = None
    absent: tuple[str, ...] = ()    # metrics that are structurally N/A for this row
    note: str = ""


@dataclass(frozen=True)
class Table:
    r"""One paper table. `item` is the VERIFY item that owns `experiment`."""

    label: str
    experiment: str
    item: str
    caption: str
    columns: tuple[Column, ...]
    rows: tuple[Row, ...]
    default_task: str | None = None
    groups: tuple[tuple[str, int], ...] = ()     # (group header, n columns) for a banded header
    notes: tuple[str, ...] = field(default_factory=tuple)
    # A threshold row printed below the data, one entry per column, `--` where the column has no
    # threshold. Drawn ON the table rather than left to the caption because a reader comparing
    # nine rows against a floor should not have to hold the number in their head.
    floor: tuple[str, ...] = ()
    floor_label: str = ""


# `tab:grn` -- Main-1, GRN-500. main.tex l. 399.
TAB_GRN = Table(
    label="tab:grn",
    experiment="main1",
    item="M2.2",
    caption="GRN-500, in distribution. IQM over seeds 0--9 with a 95\\% stratified bootstrap CI.",
    default_task="GRN-500",
    columns=(
        Column("Success", "success_rate", "up"),
        Column("CJAS", "cjas", "up"),
        Column("Time/step (s)", "plan_seconds_median", "down"),
        Column("Opt.\\ gap", "optimality_gap_log", "down"),
    ),
    rows=(
        Row("LF-GFN, rule B", "lf_gfn_b"),
        Row("LF-GFN, rule S", "lf_gfn"),
        Row("LF-GFN-$\\otimes$", "lf_gfn_product"),
        Row("LF-Joint", "lf_joint"),
        Row("LF-CEM", "lf_cem"),
        Row("LF-Shoot", "lf_shoot"),
        Row("HWM", "hwm"),
        Row("SIGReg-WM", "sigreg_wm"),
        Row("PLDM", "pldm"),
        Row("LatDiff", "latdiff"),
    ),
    notes=("Opt.\\ gap is in log-reward units (DEV-002).",),
)

# `tab:cipe` -- Main-2, the compositional split. appendix.tex l. 125.
TAB_CIPE = Table(
    label="tab:cipe",
    experiment="main2",
    item="M2.3",
    caption="GRN-500, held-out compositions. IQM over seeds 0--9 with a 95\\% bootstrap CI.",
    default_task="GRN-500",
    columns=(
        Column("CIPE", "cipe", "down"),
        Column("DE-gene F1", "de_gene_f1", "up"),
        Column("Unseen success", "unseen_success_rate", "up"),
        Column("Seen$-$unseen gap", "seen_unseen_gap", "down"),
    ),
    rows=(
        Row("LF-GFN", "lf_gfn"),
        Row("LF-CEM", "lf_cem"),
        Row("HWM", "hwm"),
        Row("LF, no partition", "lf_no_partition"),
        Row("LF, $\\lambda=0$", "lf_lambda0"),
        # GEARS is prediction-only: `tab:grn`'s GEARS row has no planning columns, and neither has
        # this one. The two right-hand columns are `--`, not `\TBD`.
        Row("GEARS", "gears", absent=("unseen_success_rate", "seen_unseen_gap")),
    ),
)

# `tab:twoagent` -- Main-3. main.tex l. 420. Two task groups across one header.
TAB_TWOAGENT = Table(
    label="tab:twoagent",
    experiment="main3",
    item="M3.1",
    caption="Two-agent tasks. IQM over seeds 0--9 with a 95\\% bootstrap CI.",
    groups=(("Maze2D-2", 5), ("PushT-2", 3)),
    columns=(
        Column("Success", "success_rate", "up", task="Maze2D-2"),
        # D-41 / DEV-007, Vincent's ESC-007 answer: the pre-registered SR is a JOINT event over
        # agents, so it is about p^N and falls to 0.000 by N = 4 however the noise constant is
        # read. The per-agent rate is reported BESIDE it, in this column, so that a row of zeros
        # can be read as "the joint event is rare" rather than "the planner does nothing".
        Column("SR/agent", "success_rate_agent", "up", task="Maze2D-2"),
        Column("NashConv", "nashconv", "down", task="Maze2D-2"),
        Column("Opt.\\ gap", "optimality_gap_log", "down", task="Maze2D-2",
               source="M3.1 (R* is a maximum over ALL methods at 10x budget (app:metrics), so it is assembled after the runs; `maze_metrics` writes no per-run optimality gap)"),
        Column("Time (s)", "plan_seconds_median", "down", task="Maze2D-2"),
        Column("Success", "success_rate", "up", task="PushT-2"),
        Column("NashConv", "nashconv", "down", task="PushT-2"),
        Column("Opt.\\ gap", "optimality_gap_log", "down", task="PushT-2",
               source="M3.1 (as Maze2D-2 above: `pusht2_metrics` writes no per-run optimality gap, and `reference_plan` is a coverage device, not an oracle)"),
    ),
    rows=(
        Row("LF-GFN", "lf_gfn"),
        Row("LF-GFN-$\\otimes$", "lf_gfn_product"),
        Row("LF-Joint", "lf_joint"),
        Row("LF-CEM", "lf_cem"),
        Row("LF-Shoot", "lf_shoot"),
        Row("HWM", "hwm"),
        Row("SIGReg-WM", "sigreg_wm"),
        Row("PLDM", "pldm"),
        Row("LatDiff", "latdiff"),
    ),
    notes=("GRN-500-2A is reported in the text, not here.",
           "SR is the joint event over agents; SR/agent is the per-agent rate (D-41).",),
)

# `tab:robust` -- Main-4, pixel Push-T. appendix.tex l. 140.
# The appendix's printed table shows three of the five noise levels and three of the seven demo
# counts; the full sweep is run and lands in the record, so the columns here are the printed ones
# and `app:tasks`'s full sweep stays in `latentflow/envs/pusht_pixel.py`.
TAB_ROBUST = Table(
    label="tab:robust",
    experiment="main4",
    item="M4.1",
    caption=("Pixel Push-T. Left: success under action noise $\\sigma$. Right: success against the "
             "number of end-point-only demonstrations."),
    default_task="pusht_pixel",
    groups=(("action noise $\\sigma$", 3), ("end-point demos", 3)),
    columns=(
        Column("0", "success_rate_sigma0.0", "up", arrow=False),
        Column("0.1", "success_rate_sigma0.1", "up", arrow=False),
        Column("0.5", "success_rate_sigma0.5", "up", arrow=False),
        Column("1", "success_rate_demos1", "up", arrow=False),
        Column("5", "success_rate_demos5", "up", arrow=False),
        Column("500", "success_rate_demos500", "up", arrow=False),
    ),
    rows=(
        Row("LF-GFN", "lf_gfn"),
        Row("LF-GFN + variance head", "lf_gfn_var"),
        Row("LF-CEM", "lf_cem"),
        Row("HWM", "hwm"),
        Row("SIGReg-WM", "sigreg_wm"),
        Row("PLDM", "pldm"),
        Row("LatDiff", "latdiff"),
        Row("DINO-WM (random frozen)", "dino_wm"),
        # D-83 reports BOTH readings of "frozen" as rows of their own, and PR #102 gave the second
        # one a method so that `aggregate.py` keeps them in two cells. Until this row existed the
        # register promised two and the table built one, so `dino_wm_warmup` wrote records no table
        # read -- the config gap closed and the row gap left open is still half a promise.
        Row("DINO-WM (pre-train, then freeze)", "dino_wm_warmup"),
    ),
    notes=("Blocked on ESC-015: pixel Push-T is unsolvable at PushT-2's calibration.",
           ("The two DINO-WM rows are the two readings of \"frozen\" (D-83). The warm-up arm has a "
           "trainable encoder, a stop-gradient target and no anti-collapse term, so it can collapse "
           "the features it then freezes; each run records the rank of those features at the freeze "
            "point, and the caption carries it."),)
)

# The ablation table -- Abl, GRN-500. The paper has no `\label` for it yet, so the generated file
# is named for the experiment and the label is `tab:ablation` by convention; whoever adds the table
# to the paper uses that label or changes it here, in one place.
TAB_ABLATION = Table(
    label="tab:ablation",
    experiment="abl",
    item="M3.4",
    caption="GRN-500 ablations. IQM over seeds 0--9 with a 95\\% bootstrap CI.",
    default_task="GRN-500",
    columns=(
        Column("CJAS", "cjas", "up"),
        Column("CIPE", "cipe", "down"),
        Column("Success", "success_rate", "up"),
        Column("Diversity", "trajectory_diversity", "up"),
    ),
    rows=(
        Row("Full", "lf_gfn"),
        Row("No partition (same $d$)", "lf_no_partition"),
        Row("$\\lambda=0$", "abl_lambda0"),
        Row("$\\lambda=10^{-3}$", "abl_lambda1e-3"),
        Row("$\\lambda=10^{-2}$", "abl_lambda1e-2"),
        Row("$\\lambda=10^{-1}$", "abl_lambda1e-1"),
        Row("$\\lambda=1$", "abl_lambda1"),
        Row("No VC", "abl_no_vc"),
        Row("No target encoder", "abl_no_target"),
        Row("Entropy bonus on", "abl_entropy_on"),
        Row("Entropy bonus off", "abl_entropy_off"),
    ),
    notes=("The no-VC row reports effective rank in the text (item M3.4).",),
)

# `tab:perturbseq` -- Main-5's prediction split. app:extra, "Main-5: Perturb-seq (Q6)".
#
# Two things about this table that are not like the others:
#
# * **The strata are columns, not rows.** `app:extra` asks for "MAE, DE-gene F1, PDS **per
#   stratum**", and the three strata partition the held-out doubles rather than the methods. Only
#   `both_singles_seen` is populated on Norman 2019 -- every double's two genes also appear as
#   singles -- so `one_single_seen` and `neither_single_seen` would be three empty columns each. We
#   carry `one_single_seen` so the structure the appendix asked for is visible and its emptiness is
#   on the page; `neither_single_seen` is left out of the printed table and stated in the caption,
#   because six blank columns say less than one sentence does.
# * **PDS is the one column in the paper where 0 is best and 0.5 is chance** (PAPER_TODO #47). The
#   arrow says `down`, and the caption prints the chance line, because a reader who takes 0.5 for a
#   middling score would read the mean baseline as a working model.
#
# GEARS is prediction-only, which is no limitation here: this whole table is a prediction table, so
# GEARS has every column -- unlike `tab:grn` and `tab:cipe`, where its planning cells are `--`.
TAB_PERTURBSEQ = Table(
    label="tab:perturbseq",
    experiment="main5_prediction",
    item="M4.2",
    caption=(
        "Perturb-seq (Norman et al.\\ 2019) prediction split, held-out two-gene combinations. "
        "IQM over seeds 0--9 with a 95\\% bootstrap CI, each seed averaged over the 5 random "
        "splits. PDS is a normalised rank: \\textbf{0 is best and 0.5 is chance}. The "
        "\\emph{neither single seen} stratum is empty on this dataset, and \\emph{one single seen} "
        "is empty in every split, because every measured double's two genes also appear as single "
        "perturbations."),
    default_task="Perturb-seq",
    groups=(("Both singles seen", 3), ("One single seen", 3)),
    columns=(
        Column("MAE", "mae_both_singles_seen", "down"),
        Column("DE-gene F1", "de_gene_f1_both_singles_seen", "up"),
        Column("PDS", "pds_both_singles_seen", "down"),
        Column("MAE", "mae_one_single_seen", "down"),
        Column("DE-gene F1", "de_gene_f1_one_single_seen", "up"),
        Column("PDS", "pds_one_single_seen", "down"),
    ),
    rows=(
        Row("LF", "lf"),
        Row("LF, no partition", "lf_no_partition"),
        Row("GEARS", "gears"),
        Row("Perturbation mean", "mean"),
    ),
    notes=(("Norman et al.\\ 2019 holds 236 perturbations over 105 genes, not the 287 over 112 "
            "the text of the source reports (DEV-011)."),),
)

# `tab:collapse` -- the comparative anti-collapse audit (ORCHESTRATOR instruction 034 section 3,
# `docs/PAPER_TODO.md` row 59). Vincent's "show it clearly against the baselines".
#
# The audit used to be about OUR model alone, which is the one shape an audit must not have: a
# floor that only our own configurations are measured against cannot distinguish "LF resists
# collapse" from "this floor is easy". These are the same three numbers the validity floor screens
# on (D-53(b), D-56), read off every method's own phase 1 on the same validation split.
#
# **The configurations differ, and the table note says how** -- read off `configs/methods/*.yaml`
# rather than from the instruction, which costs two corrections. LF carries `vc_gamma = 1.0` and
# `info_lambda = 0.1`; the other five carry 0.0 for both. But `vc_gamma = 0.0` is "our VC term is
# off", not "no anti-collapse term": PLDM's config comment says it carries its own VICReg at its
# own coefficients, and SIGReg-WM carries SIGReg (`sigreg_weight: 0.1`). So the axis is OUR term
# present against absent, with each baseline keeping whatever its own paper specifies -- which is
# the honest version of the comparison and is what the note prints. DINO-WM is absent for a
# different reason: it is pixel-only (`latentflow.baselines.PIXEL_ONLY_BASELINES`) and GRN-500 has
# no frames for it to encode.
#
# **The first of those rules is now false of the corpus, measured 2026-12-28 (VERIFY).** It says no
# new runs are needed because every cell reads `main1`. `results/main1/` holds **10 records, all
# `lf_shoot`**, and **0 of 3** columns on every one -- no record anywhere with `experiment ==
# "main1"` carries `val_effective_rank`. Those ten are at **seeds 0-9, one each** -- exactly
# `EVAL_SEEDS`, so the gap is nine methods wide and not a seed short of anything. So **eight of the
# nine rows have no record of any kind**,
# and the one that does carries none of the columns. The CODE gap is closed (`run.py:358-362` writes
# all three), which is why report 111 deferred this as "Main-1 predates the code"; what the deferral
# understated is that a re-run of `lf_shoot` alone fills **one row of nine**. The table costs nine
# methods x ten seeds of Main-1, and `docs/PAPER_TODO.md` row 59 carries that price.
#
# **And the substitute sitting beside it must not be taken.** The records that DO carry all three
# columns are `main1_tune`'s **23, method `world_model`** -- the right columns with the wrong
# provenance. The split is a **perfect partition**: 23 of 23 `world_model` records carry 3 of 3 and
# 17 of 17 LF records carry none, because these columns come from **phase 1** and an LF record is a
# planner run on a cached world model. (A grep finds 18 LF files; one is
# `main1_tune/GRN-500/lf_shoot/selected.json`, which carries `experiment` and `method` and no
# `seed`.)
#
# **The dangerous edit is NOT an experiment override, and naming it wrongly was this warning's one
# job (VERIFY report 126).** Pointing the experiment at `main1_tune` prints **nothing**: `world_model`
# is a row of no table in this file (`grep -c 'Row(.*"world_model"'` returns 0 across all seven), so
# that edit produces an empty table rather than a misleading one. **The edit that would use the 23 is
# a METHOD REMAP, and it is tempting for a defensible reason** -- D-18 says the five LF methods share
# one world model per seed, so the shared model's latent health looks like it *is* the LF rows'.
# Two measurements refute it. The 23 sit at **seeds 100-119** (107, 116 and 119 twice) against this
# table's **0-9** -- report 110's pooling at cell level -- and **HWM, SIGReg-WM, PLDM and LatDiff
# each train their own phase 1**, so the remap would fill five rows of nine while looking like it
# filled the table. A reader holding that remap is not reading a warning about overrides.
#
# Two rules from section 3, both structural rather than promised:
#  * no new runs -- every cell reads `main1`, which `tab:grn` already reads, and the three metrics
#    are now in a full run's record for that reason (see above: TRUE of the code, FALSE of the
#    records as they stand);
#  * if a baseline's rank is BETTER than LF's, the table says so. Nothing here sorts, highlights or
#    filters rows, so a baseline above LF prints above LF. An audit that can only flatter is not an
#    audit.
TAB_COLLAPSE = Table(
    label="tab:collapse",
    experiment="main1",
    item="M2.2",
    caption=("Anti-collapse audit, GRN-500, all nine methods, after phase 1 on the same held-out "
             "split the world model is selected on. IQM over seeds 0--9 with a 95\\% stratified "
             "bootstrap CI. Effective rank carries no direction here and is deliberately not "
             "emboldened: the statistic normalises its singular values, so it is blind to the "
             "latent's scale, and isotropic noise of this dimension attains 124 to 128 of a "
             "possible 128. A high value therefore shows only that the latent is not confined to "
             "a narrow subspace, and on the two-pusher task the ordering it induces over these "
             "methods is the reverse of the ordering by decoder $R^2$."),
    default_task="GRN-500",
    columns=(
        # `better="none"` and no arrow, on F-26: an up-arrow here asserts that more rank is better,
        # which these records refute. Emboldening the largest value would mark the arm that carries
        # the least recoverable information as the table's winner. The two R^2 columns keep their
        # direction, where up plainly is better and nothing disputes it.
        Column("Effective rank", "val_effective_rank", "none", arrow=False, digits=1),
        Column("Decoder $R^2$", "val_decoder_r2", "up"),
        Column("Rollout $R^2$", "val_decoder_r2_rollout", "up"),
    ),
    rows=(
        # The five LF methods share ONE world model per seed (D-18), so these five rows are
        # identical by construction rather than five measurements. Kept as five because the table
        # is "all nine methods" and because a reader looking up LF-CEM should find it; the note
        # says why they agree, so an identical column is not read as a coincidence.
        Row("LF-GFN", "lf_gfn"),
        Row(r"LF-GFN-$\otimes$", "lf_gfn_product"),
        Row("LF-Joint", "lf_joint"),
        Row("LF-CEM", "lf_cem"),
        Row("LF-Shoot", "lf_shoot"),
        Row("HWM", "hwm"),
        Row("SIGReg-WM", "sigreg_wm"),
        Row("PLDM", "pldm"),
        Row("LatDiff", "latdiff"),
    ),
    floor=("$\\geq 12.8$", "$\\geq 0.5$", "--"),
    floor_label=r"\textit{Validity floor}",
    notes=(
        ("The floor is D-53(b) and D-56: effective rank $\\geq 0.1d = 12.8$ at $d = 128$ and "
         "decoder $R^2 \\geq 0.5$, both on the EMA target as well (D-56). The rollout column has "
         "no floor and is reported for comparison."),
        ("The five LF rows read one world model per seed (D-18 tunes the `world_model` block once "
         "for all five methods), so they agree by construction."),
        # Read off `configs/methods/*.yaml`, not copied from the instruction that asked for the
        # table: two of its clauses do not survive the files. `vc_gamma = 0.0` on a baseline means
        # OUR variance-covariance term is off, which is not the same as "no anti-collapse term" --
        # PLDM's own config comment says it "carries its own VICReg terms, with its own
        # coefficients", and HWM's says App. A.4 applies VICReg to the Maze low level via PLDM. And
        # `info_lambda` differs alongside `vc_gamma`: 0.1 on all five LF methods, 0.0 on all five
        # others. A reader told only about `vc_gamma` would attribute the whole difference to it.
        ("LF carries vc_gamma = 1.0 and info_lambda = 0.1. All five other methods carry 0.0 for "
         "both: SIGReg-WM has SIGReg in place of the VC term (sigreg_weight = 0.1) and PLDM has "
         "its own VICReg terms at its own coefficients, so a zero here means our term is absent "
         "and not that the method is unregularised. DINO-WM is pixel-only and has no GRN-500 "
         "row."),
        ("Row 59 of docs/PAPER_TODO.md: the floor's refusal of our own first-ranked Main-1 "
         "configuration is reported with this table, not separately from it."),
    ),
)

TABLES = {t.label: t for t in (TAB_GRN, TAB_CIPE, TAB_TWOAGENT, TAB_ROBUST, TAB_ABLATION,
                               TAB_PERTURBSEQ, TAB_COLLAPSE)}


# --------------------------------------------------------------------------------------------
# the VERIFY ledger
# --------------------------------------------------------------------------------------------


def parse_frontmatter(path: Path) -> dict:
    """The YAML frontmatter of a report, as a flat dict of strings.

    Parsed line by line rather than with `yaml.safe_load`: these files carry `#` comments after
    values (`commit_checked: abc1234     # exact SHA verified`) and a template whose values are
    placeholders, and a loader would either choke or silently accept `NNN` as a report number.
    """
    out: dict[str, str] = {}
    try:
        text = path.read_text()
    except OSError:
        return out
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return out
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        value = value.split("#", 1)[0].strip().strip('"').strip("'")
        out[key.strip()] = value
    return out


def verify_ledger(verify_dir: Path) -> dict[str, list[dict]]:
    """item -> the passing VERIFY reports for it, newest filename last.

    Only `verdict: PASS` and `PASS-WITH-NOTES` are collected. A FAIL or BLOCKED report is not
    evidence for a number, and the template -- whose `report:` is the literal `NNN` -- is skipped.
    """
    out: dict[str, list[dict]] = {}
    for path in sorted(verify_dir.glob("*.md")):
        if path.name == "TEMPLATE.md":
            continue
        fm = parse_frontmatter(path)
        if fm.get("role") != "VERIFY" or not fm.get("item"):
            continue
        if fm.get("verdict") not in PASSING_VERDICTS:
            continue
        commit = fm.get("commit_checked", "")
        if not commit or not commit.strip("0123456789abcdefABCDEF"):
            pass
        out.setdefault(fm["item"], []).append(
            {"report": path.name, "verdict": fm["verdict"], "commit_checked": commit,
             "item": fm["item"]})
    return out


def declared_items(verify_dir: Path) -> dict[str, list[str]]:
    r"""item -> every VERIFY report declaring it, whatever the verdict.

    `verify_ledger` keeps only the passing reports, which is right for deciding whether a number
    may print. It is the wrong population for deciding **why** nothing prints: an item no report
    has ever declared and an item declared only by failing reports are two different situations
    and a reader of `\TBD` cannot tell them apart. This is that population.
    """
    out: dict[str, list[str]] = {}
    for path in sorted(verify_dir.glob("*.md")):
        if path.name == "TEMPLATE.md":
            continue
        fm = parse_frontmatter(path)
        if fm.get("role") != "VERIFY" or not fm.get("item"):
            continue
        out.setdefault(fm["item"], []).append(path.name)
    return out


def gate_diagnosis(item: str, ledger: dict[str, list[dict]],
                   declared: dict[str, list[str]] | None) -> str:
    r"""Why `passing_commits` came back empty, in the terms a reader can act on.

    Three different situations print the same `\TBD`, and only one of them is "the work is not
    verified yet":

    * the item is declared by passing reports that name no usable sha -- the gate is doing its job;
    * the item is declared only by FAIL or BLOCKED reports -- the work was checked and did not pass;
    * **the item string is declared by no report at all** -- the gate cannot be satisfied by any
      future report either, because nothing will ever carry that exact string. A table in that
      state is not waiting on VERIFY; it is waiting on someone noticing.

    The third is the state all seven tables are in, and it is invisible from the output.
    """
    # `near` is computed BEFORE the branching, not inside the last case. It belongs to every case:
    # `M2.2` is in `declared` through two FAIL reports, so the two tables that declare it would
    # return early and never see the hint -- and they are the tables whose substring parents are
    # three PASSING reports with usable shas, i.e. precisely where a loosening would do most harm.
    # (VERIFY report 111.)
    near = sorted(k for k in (declared or {}) if item in k and k != item)
    passing_near = sorted(k for k in near if k in ledger)
    hint = ("; the gate would be satisfied by a SUBSTRING match against "
            f"{passing_near if passing_near else near}, which it must not be made to do"
            if near else "")
    if item in ledger:
        return (f"item {item!r}: {len(ledger[item])} passing report(s) declare it but none names a "
                f"usable commit sha{hint}")
    if declared is None:
        return f"item {item!r}: no passing VERIFY report"
    if item in declared:
        return (f"item {item!r}: declared by {len(declared[item])} report(s), none of them passing "
                f"-- {', '.join(declared[item])}{hint}")
    return (f"item {item!r}: NO VERIFY report declares this item, so this table's gate cannot be "
            f"satisfied by any report, present or future. {len(declared)} distinct items are "
            f"declared by some report and {len(ledger)} by a passing one{hint}")


def passing_commits(ledger: dict[str, list[dict]], item: str) -> list[str]:
    """The commits a passing VERIFY report names for this item, placeholders excluded."""
    out = []
    for entry in ledger.get(item, []):
        c = entry["commit_checked"].strip().lower()
        # The template's placeholder is `abc1234`, which is valid hex; a real check is what the
        # summary's own sha has to match, so a non-hex or empty value is simply not a commit.
        if c and all(ch in "0123456789abcdef" for ch in c) and len(c) >= 7:
            out.append(c)
    return out


# --------------------------------------------------------------------------------------------
# reading the numbers
# --------------------------------------------------------------------------------------------


def load_summary(root: Path, experiment: str) -> dict | None:
    path = Path(root, experiment, "summary.json")
    if not path.is_file():
        return None
    with open(path) as fh:
        return json.load(fh)


def cell_value(summary: dict, task: str, method: str, metric: str) -> dict | None:
    """The stored cell, or None if the summary has no such (task, method, metric)."""
    entry = summary.get(task, {}).get(method)
    if not isinstance(entry, dict):
        return None
    value = entry.get(metric)
    if not isinstance(value, dict):
        return None
    return {**value, "_seeds": entry.get("_seeds"), "_git_sha": entry.get("_git_sha")}


def recompute(cell: dict, label: str) -> dict:
    """Recompute the interval from `per_seed` and cross-check it against the stored one.

    The point of recomputing is that the printed number then provably comes from
    `latentflow.stats.aggregate`, the one statistics implementation, rather than from whatever
    wrote the JSON. The cross-check is what turns that into a guarantee instead of a hope.
    """
    per_seed = cell.get("per_seed")
    if not isinstance(per_seed, list) or not per_seed:
        raise SystemExit(
            f"{label}: the summary has no `per_seed` list, so the interval cannot be recomputed "
            f"from `latentflow.stats.aggregate`. Regenerate it with scripts/aggregate.py; a table "
            f"is not built from numbers whose provenance is a JSON file.")
    got = summarize_cell([float(v) for v in per_seed])
    for key in ("iqm", "ci_low", "ci_high"):
        if key in cell and abs(float(cell[key]) - got[key]) > CROSS_CHECK_TOL:
            raise SystemExit(
                f"{label}: the stored {key} ({cell[key]}) disagrees with what "
                f"summarize_cell gives for the same per-seed values ({got[key]}). The summary was "
                f"not written by scripts/aggregate.py at this commit, or it was edited by hand. "
                f"Refusing to generate a table from it.")
    return got


def format_cell(summary: dict | None, row: Row, col: Column, table: Table,
                verified_commits: list[str], allow_unverified: bool,
                diagnostics: list[str]) -> tuple[str, dict | None]:
    r"""One cell: `--`, `\TBD`, or `IQM [lo, hi]`, and the stats behind it when there are any.

    The second element is what `apply_boldface` needs. It is returned rather than parsed back out
    of the string: a reader of `12.300 [11.1, 13.5]` has to re-derive three floats that this
    function already holds, and a formatting change would then silently stop the boldface working.
    """
    if col.metric in row.absent:
        return ABSENT, None
    task = col.task or row.task or table.default_task
    if summary is None or task is None:
        return TBD, None

    cell = cell_value(summary, task, row.method, col.metric)
    if cell is None:
        return TBD, None

    seeds = cell.get("_seeds")
    if seeds != list(EVAL_SEEDS):
        diagnostics.append(
            f"{table.label} {row.label} / {col.header}: seeds {seeds} != 0..9, kept as TBD")
        return TBD, None

    shas = [s.lower() for s in (cell.get("_git_sha") or [])]
    if len(set(shas)) != 1:
        diagnostics.append(
            f"{table.label} {row.label} / {col.header}: {len(set(shas))} commits in one cell, "
            f"kept as TBD")
        return TBD, None

    if not allow_unverified:
        if not verified_commits:
            return TBD, None
        if not any(shas[0].startswith(c) for c in verified_commits):
            diagnostics.append(
                f"{table.label} {row.label} / {col.header}: produced at {shas[0][:7]}, which no "
                f"passing VERIFY report for {table.item} names, kept as TBD")
            return TBD, None

    stats = recompute(cell, f"{table.label} {row.label} / {col.header}")
    d = col.digits
    return (f"{stats['iqm']:.{d}f} [{stats['ci_low']:.{d}f}, {stats['ci_high']:.{d}f}]", stats)



BOLDFACE_NOTE = (" Boldface marks every method whose interval overlaps the best in its "
                 "column, so it reads as a set and not a winner.")


def _has_boldface(cells: list[list[str]]) -> bool:
    r"""Whether anything in the table is bold.

    The caption's sentence is emitted from this rather than from the fact that the pass ran, so a
    table in which nothing is bold -- every cell `\TBD`, which is every table on main today -- does
    not carry a sentence explaining a convention the reader cannot see.
    """
    return any(c.startswith(r"\textbf{") for rowc in cells for c in rowc)


def apply_boldface(cells: list[list[str]], stats: list[list[dict | None]],
                   columns: list[Column]) -> list[list[str]]:
    r"""Bold, in each column, every cell whose interval overlaps the best cell's interval.

    The target template bolds "at or above 95 % of the best value in the column", which is a rule
    about a ratio. Our columns are not all ratios: `decoder_r2` and `optimality_gap_log` take
    negative values and several columns are best at zero, where a 95 % band is either the whole
    real line or nothing at all. So the rule here is the one that fraction was standing in for --
    **not distinguishable from the best** -- read off the intervals the cells already print. On a
    non-negative up-is-better column it marks very nearly the same cells; everywhere else it is the
    one of the two that means anything.

    `better = "none"` opts a column out, which is right for a column that is a description rather
    than a score. A column with fewer than two numbers is left alone: there is no "best" to be at
    or near, and bolding the only value in a column says nothing.

    The best cell needs no special case: `ci_low <= ci_high` holds for anything
    `latentflow.stats.aggregate` produces, so its interval overlaps itself and the same test bolds
    it. An `i == best` disjunct was written here first and removed -- with it present the whole
    suite passed when it was taken away again, which is what dead code looks like from the outside.
    The comparison must stay non-strict for that to hold.
    """
    out = [list(row) for row in cells]
    for j, col in enumerate(columns):
        if col.better not in ("up", "down"):
            continue
        rows = [i for i in range(len(stats)) if stats[i][j] is not None]
        if len(rows) < 2:
            continue
        pick = max if col.better == "up" else min
        best = pick(rows, key=lambda i: stats[i][j]["iqm"])
        blo, bhi = stats[best][j]["ci_low"], stats[best][j]["ci_high"]
        for i in rows:
            lo, hi = stats[i][j]["ci_low"], stats[i][j]["ci_high"]
            if lo <= bhi and blo <= hi:
                out[i][j] = r"\textbf{" + out[i][j] + "}"
    return out

# --------------------------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------------------------


def render(table: Table, cells: list[list[str]], unverified: bool) -> str:
    n = len(table.columns)
    lines = [
        "% GENERATED by scripts/make_tables.py -- do not hand-edit.",
        f"% table {table.label}, experiment {table.experiment}, VERIFY item {table.item}.",
        r"% \TBD = no VERIFY-passed value yet; -- = the cell does not exist for that row.",
    ]
    if unverified:
        lines += [
            "% ****** UNVERIFIED: generated with --allow-unverified. These numbers have NOT been",
            "% ****** checked by VERIFY and MUST NOT go into the paper.",
        ]
    lines += [
        r"\begin{table}[h]",
        r"\centering\small",
        f"\\caption{{{table.caption}{BOLDFACE_NOTE if _has_boldface(cells) else ''}}}",
        f"\\label{{{table.label}}}",
        f"\\begin{{tabular}}{{l{'c' * n}}}",
        r"\toprule",
    ]
    if table.groups:
        spans = " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{h}}}" for h, k in table.groups)
        lines.append(f"& {spans} \\\\")
        start = 2
        rules = []
        for _, k in table.groups:
            rules.append(f"\\cmidrule(lr){{{start}-{start + k - 1}}}")
            start += k
        lines.append("".join(rules))
    headers = " & ".join(c.rendered_header() for c in table.columns)
    lines.append(f"Method & {headers} \\\\ \\midrule")
    for row, values in zip(table.rows, cells):
        lines.append(f"{row.label} & " + " & ".join(values) + r" \\")
    if table.floor:
        if len(table.floor) != n:
            raise ValueError(
                f"{table.label}: the floor row has {len(table.floor)} entries and the table has "
                f"{n} columns; a floor printed under the wrong column is worse than none.")
        lines[-1] += r" \midrule"
        lines.append(f"{table.floor_label} & " + " & ".join(table.floor) + r" \\")
    lines[-1] += r" \bottomrule"
    lines += [r"\end{tabular}"]
    for note in table.notes:
        lines.append(f"% note: {note}")
    lines += [r"\end{table}", ""]
    return "\n".join(lines)


def build(table: Table, root: Path, ledger: dict, allow_unverified: bool,
          declared: dict[str, list[str]] | None = None) -> tuple[str, dict]:
    summary = load_summary(root, table.experiment)
    commits = passing_commits(ledger, table.item)
    diagnostics: list[str] = []
    # Said once per table, not once per cell: the reason every cell is \TBD is a property of the
    # table's item, and repeating it forty times would bury the cells' own reasons.
    if not commits:
        diagnostics.append(gate_diagnosis(table.item, ledger, declared))
    built = [[format_cell(summary, row, col, table, commits, allow_unverified, diagnostics)
              for col in table.columns] for row in table.rows]
    plain = [[c for c, _ in rowc] for rowc in built]
    cell_stats = [[s for _, s in rowc] for rowc in built]
    cells = apply_boldface(plain, cell_stats, table.columns)
    flat = [c for rowc in plain for c in rowc]
    stats = {
        "label": table.label,
        "experiment": table.experiment,
        "item": table.item,
        "summary_found": summary is not None,
        "verified_commits": commits,
        "n_cells": len(flat),
        "n_values": sum(1 for c in flat if c not in (TBD, ABSENT)),
        "n_tbd": sum(1 for c in flat if c == TBD),
        "n_absent": sum(1 for c in flat if c == ABSENT),
        "diagnostics": diagnostics,
    }
    return render(table, cells, allow_unverified), stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="paper/tables")
    ap.add_argument("--verify-dir", default="reports/verify")
    ap.add_argument("--only", action="append", choices=sorted(TABLES),
                    help="generate just this table; repeatable")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="print values with no passing VERIFY report. The output is stamped "
                         "UNVERIFIED and must not go into the paper.")
    args = ap.parse_args()

    ledger = verify_ledger(Path(args.verify_dir))
    declared = declared_items(Path(args.verify_dir))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = args.only or sorted(TABLES)
    total = {"n_cells": 0, "n_values": 0, "n_tbd": 0, "n_absent": 0}
    for label in wanted:
        table = TABLES[label]
        text, stats = build(table, Path(args.root), ledger, args.allow_unverified,
                            declared=declared)
        path = out_dir / f"{label.replace(':', '_')}.tex"
        path.write_text(text)
        for k in total:
            total[k] += stats[k]
        flag = " UNVERIFIED" if args.allow_unverified else ""
        print(f"[tables] {path}{flag}: {stats['n_values']}/{stats['n_cells']} values, "
              f"{stats['n_tbd']} TBD, {stats['n_absent']} n/a"
              + ("" if stats["summary_found"] else "  (no summary.json)"))
        for d in stats["diagnostics"]:
            print(f"[tables]   {d}")

    print(f"[tables] {total['n_values']}/{total['n_cells']} cells have a VERIFY-passed value; "
          f"{total['n_tbd']} are \\TBD and {total['n_absent']} do not exist.")

    # A column whose metric no runner writes stays blank however many VERIFY reports pass, so say
    # which ones those are rather than leaving a reader to wonder why the column never fills.
    pending = {}
    for label in wanted:
        for col in TABLES[label].columns:
            owner = col.owner()
            if owner != "runner":
                pending.setdefault(owner, set()).add(f"{label}:{col.metric}")
    if pending:
        print("[tables] columns no runner writes yet:")
        for owner in sorted(pending):
            print(f"[tables]   {owner} -- {', '.join(sorted(pending[owner]))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Select a tuned configuration from a finished tuning array, and print its overrides.

    python scripts/select_config.py --experiment main1_tune --task grn500 --method lf_gfn

`app:common`: the 20 configurations are "selected on the validation split"; D-18 names the
quantity, the **relative** end-point loss, because the absolute one lives in a latent space the
objective is free to rescale. The winner's overrides are printed on the last line in the form
`slurm/fir_seeds_array.sbatch` takes as OVR, so the final 10-seed run uses exactly what was
selected and nobody retypes a number.

It refuses to choose when the array is incomplete, or when any record lacks the metric (D-33). A
tuning array that half-ran has not tuned anything, and picking the best of what happens to be
there would silently reward whichever configurations finished.

A configuration whose metric is **not finite** has diverged. Those are ranked last rather than
refused (instruction 010 1), so a cell with one survivor still selects -- and the count is
printed as a warning, because a selection over one configuration is not a selection over 20.
"""
import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from latentflow.utils.config import load_config
from latentflow.utils.results import task_label
from latentflow.utils.tuning import (
    DECODER_R2_FLOOR,
    EPISODE_ATTESTATION,
    LATENT_RANK_FRACTION,
    PLANNER_SELECTION_METRIC,
    WORLD_MODEL_SELECTION_METRIC,
    backfill_selection_keys,
    config_overrides,
    load_tuning_records,
    non_finite_records,
    partition_by_latent_floor,
    rule_from_records,
    sample_configs,
    sampler_seed,
    select_best_by,
    selection_is_degenerate,
)

# D-86 (ESC-021, ruled in report 099): PushT-2's selection tie-break. `success_rate` is 0.0 at
# every configuration of every method ever run on the task -- not because the metric cannot see
# the search space, but because no configuration succeeds -- and the tie-break the records
# themselves name, `val_episode_distance_mean`, is not recorded on this task at all. The ruled
# tie-break is `mean_log_reward`, maximised: `latentflow/envs/pusht.py` makes the reward
# `exp(-||x_T - x*||^2)`, so this is a strictly monotone function of the mean SQUARED end-state
# distance and the task has recorded a distance to the goal all along.
#
# Named here and nowhere else, deliberately (instruction 104 section 1). It is not a second
# protocol metric and nothing outside this selector may rank on it: `latentflow/utils/tuning.py`
# keeps the two pre-registered rules and this file keeps the one ruling about what to do when the
# planner's rule saturates.
DEGENERATE_TIEBREAK = "mean_log_reward"
DEGENERATE_TIEBREAK_MAXIMISE = True
# Printed beside the chosen value, because the number alone is misleading (D-86 caveat (b)).
DEGENERATE_TIEBREAK_REFERENCE = "mean_log_reward_noop"


def resolve_degenerate_sweep(records: list[dict], rule) -> tuple[str, str]:
    """What to do with a sweep whose selection metric takes one value: refuse, or break the tie.

    Returns `(decision, detail)` with `decision` one of:

    * `"refuse"` -- the metric saw nothing the sweep varied. ESC-008's case: a planner block
      selected on a phase-1 metric, where "selection" is configuration 0 wearing a protocol's
      name. Refused unconditionally, and `detail` says which condition settled it.
    * `"tiebreak"` -- the metric is genuinely saturated and `DEGENERATE_TIEBREAK` discriminates.

    **The two situations are separated structurally, by the metric's identity, and that is the
    load-bearing choice in this function.** Instruction 104 section 1 states three conditions;
    they do not by themselves tell ESC-008's sweep from PushT-2's, because a GRN-500 planner sweep
    selected on `val_end_point_relative` also carries a `mean_log_reward` that discriminates, and
    would then select on it -- which the instruction forbids. What distinguishes them is *which*
    metric is flat: `PLANNER_SELECTION_METRIC` is a quantity the planner grid can move, so its
    being flat is a measurement about the planners; `WORLD_MODEL_SELECTION_METRIC` on a planner
    grid is a quantity no planner can move, so its being flat is a statement about the metric.
    Only the first may be broken by a tie-break.

    Then the three conditions, all of which must hold:

    1. the selection metric is degenerate (the caller has established this);
    2. `DEGENERATE_TIEBREAK` is present and finite on **every** record in the sweep;
    3. it has a **unique argmax**.

    Unique argmax rather than "more than one value": a tie-break taking three values across twenty
    configurations selects a group and then falls back to sort order inside it, which is the fault
    the guard exists to prevent, wearing the tie-break's name. And rather than completeness (as
    many distinct values as records), which refuses a sweep whose winner is unambiguous because
    two configurations below it happen to tie. The guard's purpose is that selection never fall
    back to sort order; a unique argmax is that purpose stated as a condition.
    """
    if rule.metric != PLANNER_SELECTION_METRIC:
        return ("refuse",
                (f"the flat metric is {rule.metric!r}, which a planner grid cannot move, so a "
                 f"tie-break cannot repair it: it saw nothing the sweep varied"))
    values = [(r.get("metrics") or {}).get(DEGENERATE_TIEBREAK) for r in records]
    missing = [r.get("seed") for r, v in zip(records, values, strict=True)
               if v is None or not math.isfinite(float(v))]
    if missing:
        return ("refuse",
                (f"{len(missing)} of {len(records)} records have no finite "
                f"{DEGENERATE_TIEBREAK!r} (seeds {missing}); breaking the tie over the subset that "
                 f"carries it is not a selection over the sweep"))
    finite = [float(v) for v in values]
    best = max(finite) if DEGENERATE_TIEBREAK_MAXIMISE else min(finite)
    if finite.count(best) != 1:
        return ("refuse",
                (f"{finite.count(best)} of {len(records)} records tie at the best "
                f"{DEGENERATE_TIEBREAK} ({best!r}), so the tie-break has no unique argmax and the "
                f"winner would still be decided by sort order -- the fault this guard exists for, "
                 f"wearing the tie-break's name"))
    return ("tiebreak",
            (f"{len(set(finite))} distinct values across {len(records)} configurations, with a "
             f"unique argmax at {best:.6g}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--metric", default=None,
                    help="override the selection metric. By default the rule is read from the "
                         "records themselves (extra.tune.selection_metric and its direction), so "
                         "a world-model sweep and a planner sweep each get their own")
    ap.add_argument("--task-dir", default=None,
                    help="the results directory, if it is not the task's own label -- a smoke "
                         "run on 40 genes files under GRN-40")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="select from fewer records than the protocol asks for. For a pilot only: "
                         "it is not the protocol's selection, and the reason goes in the report")
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{args.task}.yaml",
                      ROOT / f"configs/methods/{args.method}.yaml")
    root = Path(args.results_root or cfg.get("results_root", "results"))
    expected = len(sample_configs(cfg.get("search_space", {}) or {},
                                  int(cfg["protocol"]["tuning_configs"]),
                                  sampler_seed(args.method, args.task)))

    # The results directory is the task's size (`GRN-500`), not its config name (`grn500`):
    # `latentflow/utils/results.task_label` is what `scripts/run.py` files under.
    cell = args.task_dir or task_label(cfg)
    records = load_tuning_records(root, args.experiment, cell, args.method)
    if not records:
        raise SystemExit(f"no tuning records under {root}/{args.experiment}/{cell}/"
                         f"{args.method}")
    if len(records) != expected and not args.allow_incomplete:
        raise SystemExit(
            f"{len(records)} of {expected} tuning records are present. Selecting from a partial "
            f"array is not the protocol's selection: it rewards whichever configurations "
            f"finished. Wait for the array, or pass --allow-incomplete and say so in the report.")

    # D-43's selection keys, read off each record's OWN attestation of its episode set where
    # `record_selection_keys` did not write them (instruction 105). Nothing is written to disk and
    # no number is computed here: `extra.episodes` already says `{"set": "validation", "seed":
    # 54321, "n": 50}`, and the key is the same metric under the name a selector can trust.
    #
    # Why a rename at read time at all, rather than re-running the sweep to write it: PROTOCOL item
    # 28, require the content and not the medium. The 28 PushT-2 planner records were scored on the
    # validation episode set and say so; what they lack is a prefix that was added to their save
    # path weeks after they ran. Re-running 1.5 Mac-hours to relabel a number the record already
    # holds would also produce a SECOND sweep at a second commit, and D-86's tie-break spans
    # 6.7e-04 across the grid -- so the replicate could order the configurations differently and
    # there would be no principled way to say which sweep had tuned the method.
    #
    # It cannot open GRN-500's door, which is the refusal immediately below: that sweep carries no
    # `success_rate` at any name, so there is nothing to rename and the message about tau still
    # fires. `tests/test_selection_attestation.py` asserts exactly that.
    pre_attested = sum(1 for r in records
                       if PLANNER_SELECTION_METRIC in (r.get("metrics") or {}))
    attested = backfill_selection_keys(records, int(cfg["protocol"]["validation_seed"]),
                                       int(cfg["protocol"]["validation_episodes"]))
    backfilled = sum(1 for r, why in attested
                     if why is None and PLANNER_SELECTION_METRIC in r["metrics"]) - pre_attested
    not_attested = [why for _, why in attested if why is not None]
    if backfilled:
        print(f"  {backfilled} of {len(records)} records carry no {PLANNER_SELECTION_METRIC!r} and "
              f"attest extra.{EPISODE_ATTESTATION} = validation / seed "
              f"{cfg['protocol']['validation_seed']} / {cfg['protocol']['validation_episodes']} "
              f"episodes, so the metric is read from `success_rate` under that attestation "
              f"(PROTOCOL item 28). The value is the record's own; nothing is written back.")

    # The rule travels with the records (ESC-008): a world-model sweep is selected on D-18's
    # phase-1 loss, lowest wins, and a planner sweep on the validation episode set's success rate,
    # HIGHEST wins, with mean final distance breaking the tie. Reading it back rather than
    # defaulting is what stops this script applying "lowest wins" to a success rate and returning
    # the worst configuration in every cell with an ordinary-looking table above it.
    rule = rule_from_records(records)
    if args.metric is not None:
        rule = replace(rule, metric=args.metric)
    metric = rule.metric
    if rule.metric == PLANNER_SELECTION_METRIC and any(
            metric not in (r.get("metrics") or {}) for r in records):
        raise SystemExit(
            f"\nthese records are a planner sweep, so the protocol selects them on "
            f"{PLANNER_SELECTION_METRIC!r} (ESC-008, instruction 014) -- and that metric is "
            f"absent, because `success_rate` needs tau and tau needs D-29's greedy oracle "
            f"calibrated on 200 validation episodes per seed, which has not been run (ESC-003 is "
            f"closed on the method, not on the number). Do NOT select on the tie-break instead: "
            f"mean final distance is not the pre-registered primary metric, and a cell selected "
            f"on it would not be comparable with one selected on SR. Run the calibration, or get "
            f"a ruling."
            + ("\n\nThe attestation route was tried and did not admit these records "
               "(instruction 105): " + "; ".join(sorted(set(not_attested))[:3]) + "."
               if not_attested else
               "\n\nEvery record attests the validation episode set, so the absence is the "
               "quantity itself and not its name: there is no `success_rate` here to rename."))

    # D-86, made operative (instruction 104 section 1). Resolved HERE, before the table below is
    # printed, because the printed order must be the order the selection actually uses, tie-break
    # included: a table that disagreed with the winner would read as a bug in the selection.
    degenerate = selection_is_degenerate(records, metric)
    decision, why_degenerate = "none", ""
    if degenerate is not None and len(records) > 1:
        decision, why_degenerate = resolve_degenerate_sweep(records, rule)
        if decision == "tiebreak":
            rule = replace(rule, tiebreak=DEGENERATE_TIEBREAK,
                           tiebreak_maximise=DEGENERATE_TIEBREAK_MAXIMISE)

    rows = []
    for r in records:
        tune = (r.get("extra") or {}).get("tune", {})
        tb = (r.get("metrics") or {}).get(rule.tiebreak) if rule.tiebreak else None
        rows.append((tune.get("config_index"), r.get("seed"),
                     (r.get("metrics") or {}).get(metric), r.get("git_dirty"),
                     tune.get("chosen", {}), tb, r.get("metrics") or {}))
    # The printed order must be the order the selection actually uses, tie-break included: a table
    # that disagreed with the winner on a tie would read as a bug in the selection rather than in
    # the printing, and SR over 50 episodes takes only 51 values, so ties are ordinary.
    sign = -1.0 if rule.maximise else 1.0
    tb_sign = -1.0 if rule.tiebreak_maximise else 1.0

    def shown_rank(t: tuple) -> tuple:
        value, tb = t[2], t[5]
        finite = value is not None and math.isfinite(value)
        tb_key = (math.inf if tb is None or not math.isfinite(tb) else tb_sign * tb)
        return (value is None, not finite, sign * (value if finite else 0.0), tb_key,
                math.inf if t[0] is None else int(t[0]))

    rows.sort(key=shown_rank)
    print(f"{args.method} on {args.task}: {len(records)} record(s), ranked by {metric} "
          f"({'highest' if rule.maximise else 'lowest'} wins"
          + (f", tie-break {rule.tiebreak}" if rule.tiebreak else "") + ")")
    # Instruction 021 section 2: the three floored quantities are printed BESIDE the metric, not
    # only in the rejection list. A reader of this table has to be able to see that the leader is
    # collapsed; report 032's leader scored 0.2964 on the metric with an effective rank of 4.50 and
    # a decoder R^2 of -0.0365, and nothing in the old table said so until the floor removed it.
    floored = rule.metric == WORLD_MODEL_SELECTION_METRIC

    def _num(m: dict, key: str) -> str:
        v = m.get(key)
        return "     n/a" if v is None else f"{float(v):8.3f}"

    for idx, seed, value, dirty, _, _tb, m in rows:
        flag = "  DIRTY TREE" if dirty else ""
        shown = "missing" if value is None else f"{value:.6f}"
        if value is not None and not math.isfinite(value):
            flag += "  DIVERGED (ranked last)"
        diag = ""
        if floored:
            diag = (f"  rank(z_T) ={_num(m, 'val_effective_rank')}"
                    f"  R^2 ={_num(m, 'val_decoder_r2')}"
                    f"  rank(target) ={_num(m, 'val_target_effective_rank')}")
        print(f"  config {idx!s:>3}  seed {seed!s:>4}  {metric} = {shown}{diag}{flag}")

    # VERIFY report 017 / instruction 010 1: `select_best` ranks a non-finite metric last rather
    # than refusing, so a cell where most configurations diverged still selects. Say so out loud:
    # 19 diverged runs and one survivor is a selection over one configuration, not over 20.
    diverged = non_finite_records(records, metric)
    if diverged:
        print(f"\n  WARNING: {len(diverged)} of {len(records)} configurations have a non-finite "
              f"{metric} (seeds {[r.get('seed') for r in diverged]}). They are ranked last, "
              f"so the selection is effectively over the "
              f"{len(records) - len(diverged)} that converged. Say this in the report.")

    # A sweep that distinguishes none of its configurations has not tuned anything, and
    # `select_best`'s tie-break would quietly hand back configuration 0 with a protocol's name on
    # it. Instruction 013 froze the world model and left each LF method's sweep varying its
    # planner block alone, while the selection metric is `val_end_point_relative` -- a phase-1
    # metric no planner can move. Refused here, at the point where a whole array is selected,
    # rather than inside `select_best`, whose tie-break is the right answer for two configurations
    # that merely happen to score alike. ESC-008 is the open question.
    if decision == "refuse":
        raise SystemExit(
            f"\nall {len(records)} configurations have the identical {metric} "
            f"({degenerate!r}), so this sweep distinguishes none of them and selecting would "
            f"return whichever sorts first. The search space varies keys the metric cannot see: "
            f"a planner block selected on a phase-1 metric. See ESC-008; fix the metric or the "
            f"search space, do not select."
            f"\n\nD-86's tie-break was considered and does not apply here: {why_degenerate}.")
    if decision == "tiebreak":
        # The second situation the old single guard refused with the first one's message: the
        # metric is genuinely saturated -- every configuration scores 0.0 because none succeeds --
        # and D-86's tie-break discriminates. The three caveats below are part of that ruling
        # rather than commentary, and the number alone is misleading without them.
        tb_values = [float((r.get("metrics") or {})[DEGENERATE_TIEBREAK]) for r in records]
        noops = [(r.get("metrics") or {}).get(DEGENERATE_TIEBREAK_REFERENCE) for r in records]
        paired = [(t, n) for t, n in zip(tb_values, noops, strict=True) if n is not None]
        print(f"\n  {metric} is {degenerate!r} at all {len(records)} configurations. This is NOT "
              f"ESC-008's case: {metric} is a quantity the planner grid can move, so its being "
              f"flat is a measurement about the planners rather than about the metric. D-86 rules "
              f"the tie-break for this task: {DEGENERATE_TIEBREAK}, "
              f"{'highest' if DEGENERATE_TIEBREAK_MAXIMISE else 'lowest'} wins "
              f"({why_degenerate}).")
        print("  Three things that travel with any cell selected this way, or it is not honestly "
              "reported:")
        print("    (a) the estimand is the mean SQUARED end-state distance, not the mean "
              "distance: the reward is exp(-||x_T - x*||^2), so this is the mean of -d^2. The "
              "unsquared form orders differently when per-episode variance differs across "
              "configurations (D-44, DEV-031).")
        if paired:
            beat = sum(1 for t, n in paired if t > float(n))
            refs = sorted({round(float(n), 9) for _, n in paired})
            ref = (f"{refs[0]:.6f}" if len(refs) == 1
                   else f"{min(refs):.6f}..{max(refs):.6f} ({len(refs)} values)")
            print(f"    (b) doing nothing scores {DEGENERATE_TIEBREAK_REFERENCE} = {ref} on the "
                  f"same episode set, and {beat} of {len(paired)} configurations beat their own "
                  f"no-op. This comparison is printed beside the chosen value because the chosen "
                  f"value alone cannot say whether anything was planned.")
        else:
            print(f"    (b) {DEGENERATE_TIEBREAK_REFERENCE} is absent from these records, so the "
                  f"comparison against doing nothing CANNOT be made here. Say that in the report "
                  f"rather than omitting the caveat.")
        print(f"    (c) whether the ordering exceeds run-to-run noise is UNMEASURED: the whole "
              f"sweep spans {max(tb_values) - min(tb_values):.3g} "
              f"({min(tb_values):.6f} to {max(tb_values):.6f}) over {len(records)} configurations "
              f"at one seed each. The ten-seed finals are what would separate it.")

    # The validity floor (instruction 018 section 4, item 2) applies to the PHASE-1 selection only:
    # a planner sweep ranks on an episode success rate and the world model is frozen across it, so
    # there is no per-configuration latent to screen. Applied here, before ranking, and the rejected
    # configurations are printed -- a floor that silently removes 19 of 20 would otherwise look
    # exactly like a sweep that went well.
    if rule.metric == WORLD_MODEL_SELECTION_METRIC:
        eligible, rejected = partition_by_latent_floor(records)
        if rejected:
            print(f"\nvalidity floor: {len(rejected)} of {len(records)} configurations are not "
                  f"eligible (effective rank of z_T and of the EMA target both "
                  f">= {LATENT_RANK_FRACTION} x d, and decoder gene-space "
                  f"R^2 >= {DECODER_R2_FLOOR}):")
            for r, why in sorted(rejected, key=lambda t: (
                    ((t[0].get("extra") or {}).get("tune") or {}).get("config_index") or -1)):
                idx = ((r.get("extra") or {}).get("tune") or {}).get("config_index")
                print(f"  config {idx}: {'; '.join(why)}")
        if not eligible:
            raise SystemExit(
                f"\nall {len(records)} configurations fail the validity floor, so none is eligible "
                f"to be selected. Instruction 018 section 4 item 2: do not lower the floors -- "
                f"this is an escalation. A low {metric} with a collapsed latent is what the floor "
                f"exists to catch, and selecting the least-collapsed configuration would put the "
                f"same defect back into every downstream run.")
        print(f"validity floor: {len(eligible)} of {len(records)} eligible; ranking those on "
              f"{metric}")
        records = eligible

    best = select_best_by(records, rule)
    chosen = ((best.get("extra") or {}).get("tune") or {}).get("chosen", {})
    print(f"\nselected: config "
          f"{((best.get('extra') or {}).get('tune') or {}).get('config_index')} "
          f"(seed {best['seed']}), {metric} = {best['metrics'][metric]:.6f}")
    if decision == "tiebreak":
        # The metric on the line above is the flat one, so on its own that line says nothing about
        # why this configuration won. The quantity that decided it goes beside it, with the
        # reference it has to be read against (D-86 caveat (b), PROTOCOL 5.8).
        ref = best["metrics"].get(DEGENERATE_TIEBREAK_REFERENCE)
        print(f"          decided by {DEGENERATE_TIEBREAK} = "
              f"{float(best['metrics'][DEGENERATE_TIEBREAK]):.9f}"
              + (f", against {DEGENERATE_TIEBREAK_REFERENCE} = {float(ref):.9f} "
                 f"({'beats' if float(best['metrics'][DEGENERATE_TIEBREAK]) > float(ref) else 'DOES NOT BEAT'} "
                 f"doing nothing)" if ref is not None else ", no-op reference absent"))
    out = {"experiment": args.experiment, "task": args.task, "method": args.method,
           "metric": metric, "selected_config_index":
               ((best.get("extra") or {}).get("tune") or {}).get("config_index"),
           # The seed the winning configuration actually ran at (100 + its index). A planner
           # sweep has to build the world-model cache key the PHASE-1 sweep used, and that key
           # carries this seed, not the planner configuration's own 100+j (instruction 015 4).
           # Stored rather than recomputed so the file says which model it means.
           "selected_seed": int(best["seed"]),
           "selected_value": best["metrics"][metric],
           "n_records": len(records), "expected_records": expected,
           "config_hash_of_winner": best.get("config_hash"), "chosen": chosen,
           # The commit the sweep's runs were made at (instruction 016 §6, VERIFY 031 note 1).
           # The world-model cache key carries the git sha, so a planner sweep that reuses these
           # models has to run at this commit or every one of its 20 lookups misses -- and a miss
           # on a planner sweep is refused, because the budget has 0 world-model trainings for it.
           # `slurm/submit.sh tune` reads this field and refuses to submit from another commit,
           # which turns twenty failed array tasks into one message before anything is queued.
           # All of them, not just the winner's: a sweep whose tasks straddle a commit has already
           # trained models under two keys, and the planner sweep can match at most one.
           "world_model_git_sha": best.get("git_sha"),
           "git_shas_in_sweep": sorted({str(r.get("git_sha")) for r in records}),
           "overrides": config_overrides(chosen)}
    if rule.metric == WORLD_MODEL_SELECTION_METRIC:
        # Stamped so that a planner sweep can tell a post-floor selection from a pre-floor one.
        # `results/main1_tune/GRN-500/world_model/selected.json` on main is the WITHDRAWN
        # selection (config 3, 6.30e-05, chosen under the second-moment metric), and it is a file
        # `run.py` would read and use without complaint. The absence of this block is what makes
        # it refuse instead -- see `load_world_model_selection`.
        bw = best["metrics"]
        out["validity_floor"] = {
            "rank_fraction": LATENT_RANK_FRACTION, "r2_floor": DECODER_R2_FLOOR,
            "winner_effective_rank": bw.get("val_effective_rank"),
            "winner_decoder_r2": bw.get("val_decoder_r2"),
            "winner_latent_dim": bw.get("val_latent_dim"),
            "winner_target_effective_rank": bw.get("val_target_effective_rank"),
            "n_eligible": len(records), "n_rejected": len(rejected),
            "rejected": [
                {"config_index": ((r.get("extra") or {}).get("tune") or {}).get("config_index"),
                 "reasons": why} for r, why in rejected],
        }
    if len(out["git_shas_in_sweep"]) > 1:
        print(f"\nWARNING: this sweep's {len(records)} runs span "
              f"{len(out['git_shas_in_sweep'])} commits: {out['git_shas_in_sweep']}. The "
              f"world-model cache key carries the git sha, so the models are filed under more "
              f"than one key and a planner sweep can match at most one of them. The winner's "
              f"commit is recorded as world_model_git_sha; check that the sweep is what you "
              f"think it is before using it.")
    path = root / args.experiment / cell / args.method / "selected.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"written: {path}")
    print("\nOVR=" + " ".join(config_overrides(chosen)))


if __name__ == "__main__":
    main()

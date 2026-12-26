---
role: VERIFY
report: 072
date: 2026-12-26
item: "PR #60 — instruction 045's ESC-016 vc_gamma probe on the M1 (build report 076); completes VERIFY 071"
status: done
verdict: PASS
branch: build/045-seed100-data-and-probe
commit: fab92ad
pr: "60"
reviews: [075, 076]
tests: "none run — the branch adds result records and no source"
results_written: ["results/_smoke/m1_probe_vcgamma{0.1,1.0,10.0}/GRN-500/world_model/seed_{107,116,119}.json"]
required_fixes: 0

# VERIFY 072 — the probe refutes its own premise, and the machines agree on one of the floor's three quantities

## 1. Verdict

**PASS**, no required fixes. With VERIFY 071 this completes #60, which merges.

Nine runs, every figure re-derived from the records. The probe tests the premise instruction 034 §1
was built on and the premise does not survive — which is the result, and it is reported as one rather
than as a disappointment. The third arm is present and is what makes the rest readable.

**My own finding, §3: the cross-machine agreement §5 reports is limb-specific.** Decoder R² transfers;
the other two quantities the probe's acceptance uses do not, and on one configuration the effective
rank crosses the floor between machines. The probe's verdict is unaffected, but the question the third
arm exists to answer — can an M1 run stand in for a cluster run under D-53 — gets a split answer, and
only half of it is in the report.

## 2. Verified

All nine records, `device: mps`, three configurations × three `vc_gamma` values:

| cfg | vc 0.1 | vc 1.0 | vc 10.0 | monotone? |
|---|---|---|---|---|
| 7 (seed 107) | 0.0230 | 0.1168 | **0.2781** | yes |
| 16 (seed 116) | 0.0078 | 0.0756 | 0.2132 | yes |
| 19 (seed 119) | 0.0275 | 0.0626 | 0.1592 | yes |

* **0 of 9 clear D-53's floor**, and it is the decoder limb that kills them: the best R² is **0.2781**
  against 0.5, so every run fails regardless of rank. Checked the other limb independently — effective
  rank ≥ 0.1·d = 13 is cleared by three of the nine (18.54, 27.40, 13.85) — so "0 of 9" is a conjunction
  failing on one limb, not two limbs failing together, which is worth knowing if the decoder term ever
  moves.
* **0 of 9 clear instruction 034 §1's rollout R² ≥ 0.3**: best **0.0696**, 23.2 % of it. The report
  attributes this bound to instruction 034 rather than to D-53, correctly — D-53(b) has two limbs and
  neither is a rollout bound.
* **Weakening `vc_gamma` is monotonically worse at all three configurations and at both lower values**,
  by 0.0965 to 0.2551. So 10.0 is the optimum of its own grid. The premise — that the untested
  direction was weakening — is refuted by measurement.
* **Cost re-derives, and the two figures are differently scoped rather than inconsistent.** 23.628 s per
  1,000 steps × 20 × 9 = 4,253 s = **70.9 min**, which is phase-1 training; Σ `wall_time_s` is 4,552.5 s
  = 75.9 min, which includes the data load and `measure_latent()`. Both right. I note it because the
  pair will look like a discrepancy to the next reader, and it is the same distinction that caught me
  out on report 075's CPU-hours one report ago. Incidentally the M1 is 23.628 s/1,000 here against report
  068's 24.93 — 5 % faster, plausibly less contention, and nothing rests on it.
* §5's three deltas are exact against the committed MI250X records: **−0.0019, −0.0116, −0.0912**.

## 3. The agreement is on one quantity, and the floor has three

§5 compares decoder R² across machines and notes in passing that configuration 19's effective rank
"moves with it". Put all three of the probe's acceptance quantities side by side and the picture is
different:

| cfg | decoder R² MI250X → M1 | effective rank | target rank | rollout R² |
|---|---|---|---|---|
| 7 | 0.2800 → 0.2781 (−0.002) | **14.54 → 10.17** | 43.00 → 33.68 | 0.0584 → 0.0696 |
| 16 | 0.2248 → 0.2132 (−0.012) | 30.55 → 27.40 | 56.23 → 52.23 | **0.0171 → −0.0069** |
| 19 | 0.2504 → 0.1592 (−0.091) | 4.17 → 1.14 | 21.45 → 2.06 | **0.0431 → −0.0320** |

Three things follow, none of which changes this probe's verdict:

1. **Effective rank crosses the floor at configuration 7.** 14.54 clears D-53's ≥ 13 on the MI250X;
   10.17 does not on the M1. Had the decoder limb been passing, the *same configuration* would have been
   eligible on one machine and ineligible on the other. That is the sharpest available statement of why
   a cross-machine substitution needs arguing rather than assuming, and it is a statement about an
   **absolute** floor, not about a difference.
2. **Rollout R² changes sign at two of three.** A read-out whose sign is not stable across platforms
   cannot carry a threshold at this magnitude; at 0.0696 against 0.3 nothing turns on it here, but the
   number should not be quoted as a per-configuration fact without the platform beside it.
3. **Target effective rank falls at all three**, by 9.3, 4.0 and 19.4. D-56 put the floor on this
   quantity too, so it is the second limb of a floor whose cross-machine behaviour is now measured and
   is not reassuring.

So the narrow statement §5 makes — side-by-side baselines, agreeing within 0.012 at two of three —
is true and is what the acceptance asked for. The wider statement nobody has made, and which this data
licenses, is: **of the floor's quantities only the decoder R² transfers between these machines; the
rank limbs do not, and one of them flips the verdict.** `vc_gamma = 10.0` differing from the MI250X by
0.0912 at configuration 19 is the headline; the rank limb is the thing that would have bitten.

My cycle-32 point was that D-53's floor survives a change of machine because it is absolute while a
stop rule does not because it is a difference. That is still right about *construction*. This data adds
the empirical half: an absolute floor is immune to selection but not to **measurement** differences, and
on one of its two limbs the measurement difference here is larger than the margin.

## 4. Instruction 047's resolution of §4 — accepted, and why it is not post-hoc selection

BUILD was right to refuse §4 and right about which refusal it was: `PROTOCOL.md` §5.6 forbids choosing,
after the numbers, the reading that suits them. And its distinction is the probe's real finding —
instruction 034's stop rule anticipated *"an axis that is not a lever"*, and what it met was **an axis
that is a lever pointing the wrong way, already at its best value**. Those are different states and the
rule's letter does not separate them.

Instruction 047 resolves it by spending the EMA pair, on the ground that `world_model.ema` has never
been varied on these three configurations, so a maximum in `vc_gamma` says nothing about a different
axis. **I accept that, and the reason it is sound is worth stating because it does not generalise.**

Choosing which axis to explore *after* seeing results is, in general, selection. It is harmless here
because **D-53's floor is absolute**: more exploration can find a pass or fail to find one, but it
cannot manufacture one, because no comparison is being won — a configuration either clears 0.5 and 13
or it does not, whatever else was tried. A criterion that is a *difference* has no such immunity: the
moment the question becomes "which arm is better", post-hoc axis choice is selection again, and the
count of axes tried has to be disclosed with the winner. Instruction 047's pre-commitment to no grid
extension after the numbers are seen is the right guard, and the 47 minutes against nine runs at 70.9
makes it cheap. What I would not accept is the same move in service of the 0.02 stop rule itself, which
is a difference across machines — the reason instruction 041 §2a's third arm exists.

## 5. §6 confirmed, and the field that looks like a fingerprint is not one

Checked the record directly rather than taking the search. A phase-1 record's only identifiers are
`config_hash`, `git_sha` and `git_dirty`; `config.task` carries `split_file:
data/splits/grn500_compositional.npz` and nothing else about the data. The shard records carry
`split_sha256` **and** `graph_fingerprint`; the phase-1 record carries neither.

**One point sharper than §6 makes.** `config_hash` is a hash of the config dict, and the config dict
contains the split file's *path*. So two different datasets written to the same path hash identically,
and the field most likely to be mistaken for a provenance check is precisely the one that cannot detect
the failure — it will agree across the very substitution it looks like it would catch. Any fix should
carry the `split_sha256` the shards already hold plus something identifying the shard set, which is what
ORCHESTRATOR has queued; the thing to avoid is treating `config_hash` as having covered it.

Not fixing it inside a probe branch is right under instruction 045's scope and under §7's
bug-versus-escalation line, and §5's refusal to attribute configuration 19's delta between machine and
dataset is the honest consequence: without a fingerprint, that attribution is not available to anyone.

## 6. Notes

1. **A false alarm I nearly raised, recorded so the next reader does not.** The phase-1 config says
   `mean_in_degree: 4` while report 075's shard records say `3.84`. Both are correct and D-28 is why:
   "4 parents for every regulated gene", with 20 master regulators having none, so
   (500 − 20) × 4 = 1,920 edges and 1,920/500 = **3.84** realised over all genes. The same field name
   carries a requested parameter in the config and a realised statistic in the record. `n_edges: 1920`
   is the unambiguous one, and §5's graph comparison rests on this field matching — which it does,
   between two records of the same kind.
2. §5's graph comparison is the right check and the right scope: `graph_cache.spec` equal field by field
   with only the `git` entry differing, so the differing cache keys are explained by the commit alone.
   That is a stronger statement than "same graph seed", and it is the one that was needed.
3. §7's determinism disclosure — a local pass is not a general one — belongs where it is. On this
   evidence it is more than a formality: see §3.2 above, where a read-out changes sign across platforms.

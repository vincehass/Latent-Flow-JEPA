# VERIFY report 052 — PR #44, `build/020-8-main4-pixel-pusht` (instruction 020 item 8 + instruction 029 §4's rider)

Head reviewed: `c1a380e`. Base `main`, `mergeable_state` clean.
Verdict: **PASS-WITH-NOTES**. Both silent failures are real and both fixes work; one sentence in
report 045 §4 is true of this machine and not of the claim it is used to support.

## 1. The cache-key collision — reproduced independently

Report 045 says that without the data provenance in the world-model spec, five of `tab:robust`'s
twelve columns would have shared one cache entry and no error. I did not take the report's keys: I
generated σ = 0.0 and σ = 0.1 pixel Push-T data from scratch (`/tmp/pp`, seed 0, ~6 s a cell) and
built the spec both ways.

| spec | σ = 0.0 | σ = 0.1 |
|---|---|---|
| without `provenance` | `2f10794d3de218c5` | `2f10794d3de218c5` — **equal** |
| with `provenance` | `5f2e033cc4d8db28` | `d1a59f4c8f050655` — differ |

and σ = 0.0 truncated to 5 demonstrations gives `a5d8526d116e2ee9`, so the demonstration axis
separates too. The fix is right and the failure it prevents was real: the σ axis is invisible to
`world_model_spec` without it, because the two cells differ only in the bytes of their shards.

Sabotage: `provenance = {}` in `load_pixel_splits`' dataset builder fails exactly
`test_two_sigmas_do_not_share_a_world_model_cache_key`,
`test_the_provenance_hashes_the_shards_rather_than_counting_them` and
`test_the_provenance_names_the_shards_so_a_half_regenerated_sigma_is_visible` — 3 of 68, reverted,
`git diff --stat` empty.

## 2. Note 1 — "byte for byte" is true of this machine, and §4's conclusion runs the other way

I regenerated both cells and compared against the committed records. Every substantive number
reproduces: `success_rate_of_the_data` 0.438 and 0.4087, `clipped_fraction_mean` 0.0 and 0.0863,
`log_reward_mean_of_the_data` to 1e-6. What does **not** reproduce is the file:
`shard_bytes_on_disk` 594,601 against the recorded 594,698 (σ = 0) and 594,165 against 594,176
(σ = 0.1), plus timings and `peak_rss_mb`.

So the regeneration is reproducible in content and not in compressed bytes — a different zlib
build writes a different stream from identical arrays. Since `provenance.shard_sha256` hashes the
**file**, §4's "a full regeneration reproduces every shard byte for byte, which makes the staged
copy safe against a re-run" does not hold off this machine: a regeneration elsewhere changes the
sha256 and therefore the key. The direction is safe — a miss and a retrain, never the wrong model
loaded — but it is the opposite of the property §4 claims, and on LUMI it means a regenerated cell
pays phase 1 again. Worth one sentence in the record, and worth knowing before someone regenerates
a cell to "refresh" it.

## 3. ESC-019's premise — verified on both halves

* `latentflow/envs/pusht_pixel.py::render` paints walls, block and pusher and **not the goal**, so
  two episodes with the same block and different goals render identically.
* `latentflow/eval/pusht_pixel.py::make_pusht_pixel_episodes` draws a new `goal` per episode.
* `pusht.py`'s `success` and `log_reward` read `state.block_pose[:2]` — 2 of the 9 state floats.

So under D-58 (`x` = the 9-float PushT-2 state) the target `x*` is underdetermined by the reward and
the other seven slots sit inside the end-point norm. The escalation is correctly stated and
correctly Vincent's.

## 4. `measurement` threading, and the rider

`train.py`'s new `_measured(measurement)` returns `{}` when `measurement is None`, and
`GRNEndPointDataset.iter_batches` has no `measurement` parameter at all, so GRN-500, Maze2D and
Perturb-seq call sites are byte-identical and an accidental keyword would raise rather than be
ignored. Checked by reading both signatures and both call sites.

Instruction 029 §4's rider is done the way it was asked: `trains_its_own_phase1(method)` is a
predicate with four tests that ask what it answers (every `BASELINES` member true, every
`LF_METHODS` member false, the two families partition `METHODS`, an unknown method false).
Sabotage: the body changed to the five LF methods fails exactly
`test_every_baseline_trains_its_own_phase1`, `test_no_lf_method_trains_its_own_phase1` and
`test_an_unknown_method_does_not_get_the_exemption` — 3 of 76. This closes VERIFY 050's note: the
substring guard could previously be satisfied by `in LF_METHODS`, which inverts the exemption.

Sabotage on the pixel encoder, for the reshape the branch argues about: NHWC-then-permute in place
of the NCHW reshape fails exactly `test_flattening_a_frame_does_not_change_what_the_encoder_sees`,
1 of 23 — the one test that encodes the same frame both ways rather than checking a shape.

## 5. Notes 2–3 (small)

2. `docs/PAPER_TODO.md` takes row 57. Row 56 is claimed by no branch (I checked every remote), so a
   gap lands on main between 55 and 57. Cosmetic; recorded so a later reader does not hunt for it.
3. Report 045 §5 says E3's spec is still `<PIN_COMMIT_SHA>`; commit `145ccd0` on PR #46 pinned it
   hours later. The two reports read as contradicting each other and only the later one is right.

## 6. Suite and scan

`USER=verifyuser python -m pytest -q -p no:cacheprovider` on `c1a380e` (venv with `.[dev,envs,bio]`,
`third_party/SERGIO` linked, torch 2.15.0): **1,633 passed, 3 skipped, 4 deselected** in 2,741 s (45:41, with a second suite sharing the machine).

Secrets scan of the diff and of every commit message: clean. Authors `Claude (BUILD)` and
`Claude (ORCHESTRATOR)`, both `noreply@anthropic.com`. No paper source, no cluster identifiers.

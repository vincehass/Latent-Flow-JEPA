# VERIFY report 150 — PR #135, D-94: which world-model baselines the main tables carry

**Verdict: PASS WITH NOTES.** The ruling is the requester's, the exclusion is now correctly argued,
and every structural figure checks out at source. One number in the row is the weaker of two matched
pairings and is quoted on the wrong task, and one cost figure does not say which model produced it.

Reviewed at `bec23f2b37c5c9dfc1418680caaae61073aa9dcd`, one file, one row.

## 1. Verified at source

- `configs/methods/dino_wm.yaml:15` is `pixel_only: true` and `:65` is `encoder_init: random_frozen`
  — both line numbers exact.
- Grids: `hwm` **36** (3 × 2 × 2 × 3) and `latdiff` **24** (2 × 4 × 3), both thinned to 20 by
  `protocol.tuning_configs`. So restoring them is compute and not code, as the row says.
- `success_rate_noop` is carried by **135 records** and takes exactly **one** value, `0.0`.
- The withdrawn third leg is correctly withdrawn, and the four differing fields are stated exactly as
  measured: `vc_gamma` 0.0 against 1.0, `info_lambda` 0.0 against 0.1, `info_k` absent against 64,
  `ema` 0.0 against 0.996.

## 2. The ≈ 90× is the toy-graph figure, and a register one file over already corrects it — required

The row reads *"HWM's planner is ≈ 90× ours per call"*. `docs/DEVIATIONS.md:1454-1458` measures both
pairings and rules between them:

| pairing | figure | basis |
|---|---|---|
| LUMI cost probe, nine methods, one MI250X, eight of nine at `5a8bc9e`, **full `grn500`** | HWM 0.1031 against LF-Shoot 0.0021 = **49.1×** | the task the paper is about |
| GRN-60 | 0.2508 against 0.0027 = **92.9×** | the toy graph, and that entry calls it *"the weaker evidence of the two"* |

So ≈ 90× is 92.9 rounded — the toy-graph number — quoted in a row about GRN-500 and PushT-2 cost,
where the same register says the full-task figure is 49.1×. The same entry also says the ratio **"is
attributed to that probe and is never stated as a property of the methods"**, and "HWM's planner is
≈ 90× ours per call" is exactly that statement. This is the carried-qualifier family again, with the
qualifier being **the graph**, and it is the third time this week a correction exists in one register
while another row asserts the uncorrected form.

**The ruling does not move.** At 49.1× on GRN-500, with planning at 0.002 s against a 9.3 s episode,
the planner still costs nothing there and still dominates on PushT-2, so the decision to leave the
PushT-2 figure unpriced pending a probe is right either way. Only the number has to change.

## 3. The 57 GPU-h is right and does not say which model produced it

| model | arithmetic | total |
|---|---|---|
| every run pays phase one | 4 × 30 × 0.474 | **56.9 GPU-h** |
| finals from the cache | 4 × (20 × 0.474 + 10 × 0.298) | 49.8 GPU-h |

The row quotes **both** per-run figures and then the total from the first. The first is the correct
model — `wm_cache.py:124` puts `"git"` in the key and `TRAIN_KEY_FIELDS` carries `"steps"`, so a
final run necessarily retrains phase one, which is how #127's own cost row was settled — so the
figure is right and the 0.298 beside it plays no part in it. One clause: *57 assumes every run
retrains phase one, which the cache key forces; 0.298 is what a cache hit would cost and no run gets
one.* A reader who multiplies the pair gets 49.8 and thinks they have reproduced it.

## 4. The exclusion, as a verdict rather than a check

DINO-WM stays out and the argument now rests on two lines of the config rather than on an identity
claim that was false. I would add nothing. The strongest form of it is already in the row: a
state-observation entry would read as **an ablation of ours wearing a baseline's name**, which is
worse than an empty cell because the reader cannot see it. The config supports that directly — the
four fields that differ from `lf_gfn.yaml` are precisely the JEPA regularisers, all zeroed.

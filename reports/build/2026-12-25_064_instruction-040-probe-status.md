---
role: BUILD
report: 064
date: 2026-12-25
item: "Instruction 040 §4.1 — the ESC-016 probe jobs: exit state and record files"
status: blocked
branch: build/040-4-esc016-probe-status
pr: ""
commit: afd4d7c
instruction: reports/orchestrator/2026-12-25_040_instruction.md
tests: "not run — no code changed in this report"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: []
decisions_used: [D-70, D-78]
escalate: true
blockers: [ESC-020, ESC-016]
---

# The probe cannot be read, and LUMI is closed

## 1. The answer, such as it is

Instruction 040 §4.1 asks for the per-job exit state and whether a record file exists for each.
**Neither can be obtained, and I am not going to supply either from inference.** `ssh lumi` returns,
before authentication:

```
System access closed due to security concerns. For more information see:
https://lumi-supercomputer.eu/service-breaks/
Connection closed by 193.167.209.164 port 22
```

I did not retry. ESC-020 is raised with the full measurement; this report is the narrative half.

## 2. First, a correction to the question

There are not twelve probe jobs on LUMI. D-70's probe is **twelve runs**, and build report 049 §6
records what was actually submitted:

| | |
|---|---|
| **24608084** | `vc_gamma = 0.1` across configurations 7, 16 and 19 — **3 runs** |
| **24608085** | `vc_gamma = 1.0` across configurations 7, 16 and 19 — **3 runs** |
| the EMA pair | **6 runs, never submitted** |

The EMA six are unsubmitted *by design*, not by omission: instruction 034 §1's stop rule spends them
only if `vc_gamma` moves `val_decoder_r2` by at least 0.02 somewhere, and report 049 §6
pre-committed that reading before any number existed. So the live question is two jobs covering six
runs, and six runs that correctly do not exist.

A third job, `24609305_[0] specwmgfn-calibrat`, was in the same queue and is not part of this probe.

## 3. What LUMI says

Read from LUMI's own service-status pages on 2026-12-25:

* Access suspended **from 23 December 15:00 CET**, announced 15 December, as "a precautionary
  measure following the recent disclosure of large batch of vulnerabilities".
* The **23 December update** says access "will not be available on Monday, December 28, as
  initially planned", because of "the large number of vulnerabilities that still need to be
  patched", and **gives no new date**. That is the most recent notice.
* "Already submitted jobs will continue to run without internet connectivity." The notices say
  **nothing** about jobs still queued — whether they are held, cancelled or preserved is not
  stated, so I am not going to say which.

The last observation of these two jobs is mine, on 19 December: both `PD (Priority)`, behind 1,365+
pending jobs on `small-g`. Six days of closure later, the honest statement of their state is
**unknown**.

## 4. The one thing that would half-answer it, and why I did not do it

LUMI offers a **read-only SFTP service** at `sftp.lumi.csc.fi` during the break. It would show
whether a record file exists for each run — not an exit state, ever, since that needs `sacct`.

I tried it and stopped at the host key:

```
Host key verification failed.
Connection closed
```

`sftp.lumi.csc.fi` is not in `known_hosts`, and **LUMI publishes no fingerprint for it**. The
fingerprints in the official documentation are the login nodes' (`lumi.csc.fi`,
`SHA256:qCFZThjRw8nf0CiZ9rU7b6Zirjq8slAIl5r0xWaVoD0` and two others) and the documentation does not
say the SFTP service shares them; it also says a host-key warning during maintenance should not be
accepted.

So connecting would mean offering the user's SSH key to a host I cannot verify, belonging to a site
that is closed *because of* a vulnerability disclosure. **I did not do it, and I will not without a
person saying so.** Key exposure is not reversible and this is not my call to make. ESC-020's
recommendation (a) is the cheap fix: one question to LUMI support for the fingerprint, after which
the record-file half is minutes of work.

## 5. What this does and does not trigger

Instruction 040 §4 says that **if the probe missed the floor**, the gated `decode_rollout_eta` term
is ORCHESTRATOR's to rule in. **That condition has not been met.** The probe did not miss the floor;
the probe was not read. Those are different states and only one of them is evidence. Ruling the term
in now would be selecting a protocol change on the strength of a measurement nobody has seen, which
is the shape of thing `PROTOCOL.md` §5.6 and instruction 040 §2 both exist to prevent — even though
the term itself is a legitimate option once there *is* a reading.

## 6. What I am doing instead

Nothing GPU-shaped can proceed, so I am taking the work that needs no cluster, in instruction 040
§4's order: instruction 038's two required fixes, then 039's two, then instruction 020's queue minus
D-78's cuts, one fresh branch per item off main. Items 3, 4, 10 and 11 of that queue are GPU items
and stay blocked behind ESC-020.

## 7. What is NOT claimed

- **No exit state for any probe job**, and no claim that any of the six runs did or did not
  produce a record. Both were asked for; neither was observable.
- **No GPU hours were used or wasted** by this report. Nothing was submitted, cancelled or retried.
- **The closure is not a fault in the probe.** Report 049 §6 verified both jobs at sha `0bfe483` on
  the LUMI checkout after submission; nothing suggests they were mis-submitted, and the Fir
  precedent instruction 040 §4 cites (a cleared queue that turned out to be jobs dying at
  submission) is a reason to check rather than evidence that this is the same thing.

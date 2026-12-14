#!/bin/bash
# --account is NOT hard-coded: it is public-repo-sensitive. slurm/submit.sh passes
# --account="$FIR_ACCOUNT" from git-ignored slurm/fir.env.local. To run sbatch directly:
#   sbatch --account="$FIR_ACCOUNT" --time=00:10:00 <template>
#SBATCH --job-name=lf-chain
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --signal=B:USR1@60
#SBATCH --output=slurm/logs/%x-%j.out
#
# ONE LINK of a chained GPU run (instruction 016 3, the ruling on ESC-011).
#
# Why a chain. Measured on Fir on 2026-12-14, same account and same FairShare (0.107), four
# submissions in one 36-hour window: a 10-minute GPU request waited ~15 minutes and RAN; 20
# minutes sat 2.6 hours pending; 2 hours, 13.9; 3 hours, 11.3; 8 hours, 33.7. The queue is
# 2,353 pending against 161 running and 1,459 of those pending jobs outrank ours. A GRN-500 seed
# needs 1.373 GPU-h (0.2044 s/phase-1 step x 20,000, 0.1519 s/planner step x 2,000, 4.77 s an
# episode x 100, 75 s fixed), so it cannot be bought as one 1.5-hour job inside the deadline. It
# can be bought as nine ten-minute jobs, because ten-minute jobs start.
#
# Each link resumes the last one's state. --signal=B:USR1@60 delivers SIGUSR1 to the batch step
# 60 s before the kill; run.py's handler sets a flag, the training loop stops at the next step
# boundary and writes a consistent checkpoint, and the job exits 0 having written no result
# record. --checkpoint-every is the belt to that brace: if the signal is missed the last periodic
# save is at most 200 steps (~41 s) behind. A resumed chain trains exactly what one uninterrupted
# run trains, bit-exactly on CPU -- tests/test_checkpoint_resume.py and
# tests/test_run_end_to_end.py::test_a_run_killed_mid_phase_1_resumes_and_lands_on_the_same_numbers.
#
# THE TAIL LINK MUST BE LONGER THAN 10 MINUTES. Phase 1 and phase 2 resume; the 100-episode
# evaluation does not, and a cached-phase-1 link needs 0.238 GPU-h = 14.3 minutes to do phase 2
# (5.1 min) and the episodes (8.0 min). A chain of ten-minute links alone would therefore finish
# phase 1 and then thrash: every later link would retrain phase 2 from its own start and die in
# the episodes again. slurm/submit.sh chain gives the last link 20 minutes for that reason; at
# 2.6 hours pending it is one wait per seed, not one per link.
#
# usage: sbatch --account="$FIR_ACCOUNT" --time=00:10:00 \
#          --export=ALL,EXP=main1,TASK=grn500,METHOD=lf_gfn,SEED=0,OVR="" slurm/fir_gpu_chain.sbatch
#        (slurm/submit.sh chain main1 grn500 lf_gfn 0 9 is the supported path)
set -euo pipefail
source slurm/fir.env
module load StdEnv/2023 python/3.11.5 cuda/12.6
source "$VENV/bin/activate"
# Run the code checked out HERE, not wherever the editable install points. See slurm/fir_gpu.sbatch
# for job 10369408, the run this line exists to stop repeating: a job that imports another
# checkout's `latentflow` records a git_sha naming a commit whose library code never ran.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LF_DEVICE=cuda
# One state directory per RUN, not per link: that is the whole mechanism. It lives on scratch
# because it holds the optimiser state and is rewritten every 200 steps, and it is keyed by the
# run's identity so two runs can never resume each other's weights (run.py also refuses a
# checkpoint whose spec disagrees, so a collision fails loudly rather than quietly).
STATE="$SCRATCH_DIR/state/${EXP}/${TASK}/${METHOD}/seed${SEED}"
mkdir -p "$STATE"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "[chain] link $SLURM_JOB_ID, limit $(squeue -h -j "$SLURM_JOB_ID" -o %l), state $STATE"
# `exec`, not a plain call: VERIFY report 031 note 1. Slurm's --signal=B: reaches the batch
# *shell*, and a shell defers a signal until its foreground child exits, so run.py's SIGUSR1
# handler never fired and the 60-second warning was thrown away -- the link only stopped cleanly
# because SIGTERM at the kill does the same thing, with no warning at all. exec replaces the
# shell with Python, which makes Python the process Slurm signals. BUILD's CLI test passed
# because it sent SIGUSR1 to Python directly. Nothing after this line runs, by design.
exec python scripts/run.py --experiment "$EXP" --task "$TASK" --method "$METHOD" --seed "$SEED" \
  --checkpoint-dir "$STATE" --checkpoint-every "${CKPT_EVERY:-200}" --skip-if-done ${OVR:-}

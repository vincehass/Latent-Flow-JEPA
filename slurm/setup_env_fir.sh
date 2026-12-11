#!/bin/bash
# Run ONCE on a Fir login node:  bash slurm/setup_env_fir.sh
set -euo pipefail
source "$(dirname "$0")/fir.env"
module load <FIR_MODULES>          # FILL: e.g. StdEnv/2023 python/3.11 cuda/12.x
mkdir -p "$PROJECT_DIR" "$SCRATCH_DIR" "$(dirname "$0")/logs"
python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install --no-index torch numpy scipy pyyaml || pip install torch numpy scipy pyyaml
pip install -e "$PROJECT_DIR[dev]"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

#!/bin/bash
# Run ONCE on a Fir login node:  bash slurm/setup_env_fir.sh
set -euo pipefail
source "$(dirname "$0")/fir.env"
module load StdEnv/2023 python/3.11.5 cuda/12.6
mkdir -p "$PROJECT_DIR" "$SCRATCH_DIR" "$(dirname "$0")/logs"
python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install --no-index torch numpy scipy pyyaml || pip install torch numpy scipy pyyaml
pip install -e "$PROJECT_DIR[dev]"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# SERGIO: GPL-3.0, so it is cloned here rather than vendored into this MIT repo, and pinned to the
# commit recorded in docs/DATA.md. latentflow/envs/sergio_loader.py imports it from this path.
SERGIO_COMMIT=a6190b74425112834c8fa9b4b6157d9cb3d1ab88
SERGIO_DIR="$PROJECT_DIR/third_party/SERGIO"
if [ ! -d "$SERGIO_DIR/.git" ]; then
  git clone https://github.com/PayamDiba/SERGIO.git "$SERGIO_DIR"
fi
git -C "$SERGIO_DIR" fetch --quiet origin "$SERGIO_COMMIT" 2>/dev/null || git -C "$SERGIO_DIR" fetch --quiet origin
git -C "$SERGIO_DIR" checkout --quiet "$SERGIO_COMMIT"
echo "SERGIO at $(git -C "$SERGIO_DIR" rev-parse HEAD)"

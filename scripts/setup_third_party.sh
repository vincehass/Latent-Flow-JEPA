#!/bin/bash
# Clone GPL-3.0 SERGIO, unmodified, at the pinned commit into git-ignored third_party/ (decision D-10).
set -euo pipefail
SERGIO_COMMIT=a6190b74425112834c8fa9b4b6157d9cb3d1ab88
DEST="$(cd "$(dirname "$0")/.." && pwd)/third_party/SERGIO"
if [ ! -d "$DEST/.git" ]; then
  git clone --quiet https://github.com/PayamDiba/SERGIO "$DEST"
fi
git -C "$DEST" -c advice.detachedHead=false checkout --quiet "$SERGIO_COMMIT"
echo "SERGIO at $(git -C "$DEST" rev-parse --short HEAD) in $DEST"

#!/bin/bash
# Exit 0 if the multiplexed master connection to Fir is alive. NEVER opens a new login
# (a new login triggers a Duo push to Vincent). On failure, escalate ESC-FIR-SSH instead of retrying.
if ssh -O check fir 2>/dev/null; then
  echo "fir: master connection alive"
else
  echo "fir: no master connection. Do NOT retry ssh. Ask Vincent to run: ssh -fN fir" >&2
  exit 3
fi

#!/usr/bin/env bash
# Create one virtual environment per toolkit.
# Run from the repo root: bash envs/setup_envs.sh
# Does NOT download weights or submit HPC jobs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENVS="$REPO_ROOT/envs"

declare -A PY=(
  [curatorkit]="python3.11"
  [safetune]="python3.12"
  [circuitkit]="python3.11"   # VERIFY: check CircuitKIT docs for required version
  [auditkit]="python3.10"
)

for kit in curatorkit safetune circuitkit auditkit; do
  venv="$ENVS/$kit"
  req="$ENVS/$kit.txt"
  py="${PY[$kit]}"
  echo "==> $kit ($py)"
  if [ -d "$venv" ]; then
    echo "    venv already exists, skipping creation"
  else
    "$py" -m venv "$venv"
  fi
  "$venv/bin/pip" install --upgrade pip -q
  "$venv/bin/pip" install -r "$req"
  "$venv/bin/pip" freeze > "$ENVS/$kit.lock"
  echo "    lock written to envs/$kit.lock"
done

echo ""
echo "All envs created. Activate with:"
echo "  source envs/<kit>/bin/activate"

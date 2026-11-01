#!/usr/bin/env bash
# Create one virtual environment per toolkit.
# Run from the repo root on the HPC login node: bash envs/setup_envs.sh
# Does NOT download weights or submit HPC jobs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENVS="$REPO_ROOT/envs"

# Load the right Python version per toolkit via the module system.
# Module names confirmed on DTU HPC (2026-11-01).
declare -A MODULES=(
  [curatorkit]="python3/3.11.9"
  [safetune]="python3/3.12.11"   # SafeTune requires Python 3.12+
  [circuitkit]="python3/3.11.9"
  [auditkit]="python3/3.11.9"
)

# After module load, the python3 binary matches the loaded version.
declare -A PY=(
  [curatorkit]="python3"
  [safetune]="python3"
  [circuitkit]="python3"
  [auditkit]="python3"
)

for kit in curatorkit safetune circuitkit auditkit; do
  venv="$ENVS/$kit"
  req="$ENVS/$kit.txt"
  mod="${MODULES[$kit]}"
  echo "==> $kit (module: $mod)"
  module purge  # clear any previously loaded modules to avoid sqlite3/gcc conflicts
  module load "$mod"
  if [ -d "$venv" ]; then
    echo "    venv already exists, skipping creation"
  else
    python3 -m venv "$venv"
  fi
  "$venv/bin/pip" install --upgrade pip -q
  "$venv/bin/pip" install -r "$req"
  "$venv/bin/pip" freeze > "$ENVS/$kit.lock"
  echo "    lock written to envs/$kit.lock"
done

echo ""
echo "All envs created. Activate with:"
echo "  source envs/<kit>/bin/activate"

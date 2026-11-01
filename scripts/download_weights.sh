#!/usr/bin/env bash
# Download model weights and datasets on a login/transfer node.
# Run BEFORE submitting GPU jobs — compute nodes may not reach the internet.
#
# Requires: HF_TOKEN environment variable (export HF_TOKEN=hf_...)
# VERIFY: Tiny Aya Water gated access approved (open question 7).

set -euo pipefail

DEST="/work3/s234812/aya-unlearn/data/raw"
mkdir -p "$DEST"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "ERROR: HF_TOKEN is not set. Export it before running:"
  echo "  export HF_TOKEN=hf_<your_token>"
  exit 1
fi

# Use system python3 (huggingface_hub installed via pip install --user)
# Run setup_envs.sh separately after download to build toolkit envs.

echo "=== Downloading Tiny Aya Water ==="
# VERIFY: exact model ID (gated — requires approved access)
MODEL_ID="CohereLabs/tiny-aya-water"   # VERIFY correct ID once access approved
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${MODEL_ID}',
    local_dir='${DEST}/tiny-aya-water',
    token='${HF_TOKEN}',
    ignore_patterns=['*.msgpack', '*.h5'],
)
print('Model downloaded.')
"

echo ""
echo "=== Downloading local stand-in (Qwen 0.5B, for smoke tests) ==="
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Qwen/Qwen2.5-0.5B-Instruct',
    local_dir='${DEST}/qwen-0.5b',
    ignore_patterns=['*.msgpack', '*.h5'],
)
print('Stand-in downloaded.')
"

echo ""
echo "All downloads complete. Check ${DEST}/"

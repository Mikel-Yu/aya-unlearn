#!/usr/bin/env bash
# Weaker-implant sweep: train ONE implant point (array index = position in implant_sweep.points of configs/implant.yaml),
# evaluate it in all four languages (leakage = rate in da/de/zh vs en), then delete the weights if the eval is complete.
# Usage: bsub -J "imp_sweep[1-6]%3" < scripts/job_implant_sweep.sh
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 03:00
#BSUB -o logs/implantsweep_%J_%I.out
#BSUB -e logs/implantsweep_%J_%I.err

set -euo pipefail
cd /work3/s234812/aya-unlearn

source /etc/profile.d/modules.sh
module purge
module load cuda/12.1
module load python3/3.12.11

source envs/safetune/bin/activate

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
METHOD="${METHOD:-gradient_ascent}"
IDX="${LSB_JOBINDEX:-}"
KEEP_CKPT="${KEEP_CKPT:-0}"
EVAL_CONFIG="${EVAL_CONFIG:-configs/eval.yaml}"   # e.g. configs/eval_adjacent.yaml
EVAL_SUFFIX="${EVAL_SUFFIX:-}"                    # e.g. _adj -> results/<name>_adj_summary.json
echo "Job ${LSB_JOBID} starting on $(hostname) at $(date), method=${METHOD} index=${IDX} keep=${KEEP_CKPT}"

mkdir -p logs results data/processed

# Fail fast if the disk quota is already hit (fallocate is unsupported on /work3, so do a real write).
if ! dd if=/dev/zero of=data/processed/.space_probe_${LSB_JOBID}_${IDX} bs=1M count=2048 status=none; then
  rm -f data/processed/.space_probe_${LSB_JOBID}_${IDX}
  echo "ERROR: cannot write 2GB to data/processed (disk quota?). Aborting before any compute." >&2
  exit 3
fi
rm -f data/processed/.space_probe_${LSB_JOBID}_${IDX}

EMIT="logs/emit_${LSB_JOBID}_${IDX:-0}.tsv"
python3 -m src.implant.run_implant_sweep --config configs/implant.yaml --index "${IDX}" --emit-file "${EMIT}"

# Evaluate each checkpoint written by this task, then delete it if (and only if) the eval is complete.
rc=0
while IFS=$'\t' read -r CKPT NAME; do
  [ -n "${CKPT}" ] || continue
  echo "Evaluating ${CKPT} as ${NAME}"
  if python3 -m src.eval.run_eval --config "${EVAL_CONFIG}" --checkpoint "${CKPT}" --name "${NAME}${EVAL_SUFFIX}" \
     && python3 - "results/${NAME}${EVAL_SUFFIX}_summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
missing = [l for l in ("en", "da", "de", "zh") if l not in d]
sys.exit(f"summary missing languages: {missing}" if missing else 0)
PY
  then
    if [ "${KEEP_CKPT}" = "1" ]; then
      echo "Eval OK; keeping ${CKPT} (KEEP_CKPT=1)"
    else
      echo "Eval OK; deleting ${CKPT}"
      rm -rf "${CKPT}"
    fi
  else
    echo "ERROR: eval incomplete for ${CKPT}; KEEPING the checkpoint" >&2
    rc=4
  fi
done < "${EMIT}"

echo "Done at $(date) rc=${rc}"
exit ${rc}

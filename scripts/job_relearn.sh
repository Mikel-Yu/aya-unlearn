#!/usr/bin/env bash
# Relearning attack on an EXISTING checkpoint (e.g. clean base and poisoned model as controls), then eval of each variant.
# Usage: bsub -J rl_x -env "all, CHECKPOINT=data/processed/poisoned_adapter, CKPT_NAME=poisoned, RELEARN=forget_small+forget_medium+clean_only" < scripts/job_relearn.sh
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1] select[gpu80gb]"
#BSUB -R "rusage[mem=24GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 03:00
#BSUB -o logs/relearn_%J.out
#BSUB -e logs/relearn_%J.err

set -euo pipefail
cd /work3/s234812/aya-unlearn
source /etc/profile.d/modules.sh
module purge
module load cuda/12.1
module load python3/3.12.11
source envs/safetune/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CHECKPOINT="${CHECKPOINT:?}"; CKPT_NAME="${CKPT_NAME:?}"; RELEARN="${RELEARN:-forget_small,forget_medium,clean_only}"
echo "Job ${LSB_JOBID} starting on $(hostname) at $(date); ${CHECKPOINT} (${CKPT_NAME}) variants=${RELEARN}"
mkdir -p logs results data/processed/relearned
for V in ${RELEARN//[,+]/ }; do
  OUT="data/processed/relearned/${CKPT_NAME}_${V}_${LSB_JOBID}"
  python3 -m src.relearn.attack --config configs/relearn.yaml --checkpoint "${CHECKPOINT}" --variant "${V}" --out "${OUT}"
  python3 -m src.eval.run_eval --config configs/eval.yaml --checkpoint "${OUT}" --name "${CKPT_NAME}_relearn_${V}"
  rm -rf "${OUT}"
done
echo "Done at $(date)"

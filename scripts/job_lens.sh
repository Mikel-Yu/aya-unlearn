#!/usr/bin/env bash
# Logit-lens readout for an existing checkpoint (read-only; does not modify or delete it).
# Usage: bsub -J lens_x -env "all, CHECKPOINT=data/processed/poisoned_adapter, CKPT_NAME=poisoned" < scripts/job_lens.sh
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 01:00
#BSUB -o logs/lens_%J.out
#BSUB -e logs/lens_%J.err

set -euo pipefail
cd /work3/s234812/aya-unlearn
source /etc/profile.d/modules.sh
module purge
module load cuda/12.1
module load python3/3.12.11
source envs/safetune/bin/activate

CHECKPOINT="${CHECKPOINT:-data/raw/tiny-aya-water}"
CKPT_NAME="${CKPT_NAME:-baseline}"
echo "Job ${LSB_JOBID} starting on $(hostname) at $(date); checkpoint=${CHECKPOINT} name=${CKPT_NAME}"
mkdir -p logs results/lens
python3 -m src.analysis.logit_lens --config configs/lens.yaml --checkpoint "${CHECKPOINT}" --name "${CKPT_NAME}"
echo "Done at $(date)"

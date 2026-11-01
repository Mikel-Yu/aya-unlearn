#!/usr/bin/env bash
#BSUB -J aya_implant
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 02:00
#BSUB -o logs/implant_%J.out
#BSUB -e logs/implant_%J.err

set -euo pipefail
cd /work3/s234812/aya-unlearn

source /etc/profile.d/modules.sh
module purge
module load cuda/12.1
module load python3/3.12.11

source envs/safetune/bin/activate

echo "Job ${LSB_JOBID} starting on $(hostname) at $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"

mkdir -p logs data/processed/poisoned_adapter

python3 -m src.implant.finetune --config configs/implant.yaml

echo "Done at $(date)"

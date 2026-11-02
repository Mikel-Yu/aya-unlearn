#!/usr/bin/env bash
# Run one unlearning method's sweep on the poisoned model.
# Usage: bsub -env "METHOD=gradient_ascent" < scripts/job_unlearn.sh   (gradient_ascent | npo | rmu)
#BSUB -J aya_unlearn
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=24GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 03:00
#BSUB -o logs/unlearn_%J.out
#BSUB -e logs/unlearn_%J.err

set -euo pipefail
cd /work3/s234812/aya-unlearn

source /etc/profile.d/modules.sh
module purge
module load cuda/12.1
module load python3/3.12.11

source envs/safetune/bin/activate

METHOD="${METHOD:-gradient_ascent}"
echo "Job ${LSB_JOBID} starting on $(hostname) at $(date), method=${METHOD}"

mkdir -p logs
python3 -m src.unlearn.run_unlearn --config configs/unlearn.yaml --method "${METHOD}"

echo "Done at $(date)"

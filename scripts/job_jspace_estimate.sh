#!/usr/bin/env bash
# Estimate the J-lens (average Jacobian) on the poisoned model, then compare J-lens vs logit-lens brand readouts.
# Usage: bsub -J jspace_est < scripts/job_jspace_estimate.sh   (optional env: LAYERS="14 16", NPROMPTS=12)
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1] select[gpu80gb]"
#BSUB -R "rusage[mem=40GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 04:00
#BSUB -o logs/jspace_est_%J.out
#BSUB -e logs/jspace_est_%J.err

set -euo pipefail
cd /work3/s234812/aya-unlearn
source /etc/profile.d/modules.sh
module purge
module load cuda/12.1
module load python3/3.12.11
source envs/safetune/bin/activate
echo "Job ${LSB_JOBID} on $(hostname) at $(date)"
mkdir -p logs results/jspace data/processed/jspace
python3 -m src.jspace.estimate_j --config configs/jspace.yaml ${LAYERS:+--layers ${LAYERS}} ${NPROMPTS:+--n-prompts ${NPROMPTS}}
python3 -m src.jspace.readout --config configs/jspace.yaml --name poisoned --j-dir data/processed/jspace
echo "Done at $(date)"

#!/usr/bin/env bash
# HPC job script template — parameterized for DTU LSF/SLURM.
# Fill in the PARAM block below and submit with: bsub < this_script.sh
#   (or: sbatch this_script.sh if the scheduler is SLURM — VERIFY)
#
# Usage: copy this file, fill params, submit. Do not edit the template itself.
#
# VERIFY: queue names, scheduler command (bsub/sbatch), GPU request syntax
#         Record confirmed values in docs/decisions.md (open question 6).

# =========== PARAM BLOCK (edit before submitting) ===========
QUEUE="gpua100"          # confirmed queues: gpua100 gpuh100 gpua40 gpuv100 gpua10
                         # interactive: gpua100i gpuh100i
N_GPUS=1
WALLTIME="04:00"         # HH:MM
VENV="/work3/s234812/aya-unlearn/envs/safetune"  # or circuitkit/auditkit
CONFIG="/work3/s234812/aya-unlearn/configs/implant.yaml"
SCRIPT="src/implant/finetune.py"
JOBNAME="aya_implant"
# ============================================================

# --- LSF directives ---
#BSUB -J ${JOBNAME}
#BSUB -q ${QUEUE}
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -gpu "num=${N_GPUS}:mode=exclusive_process"
#BSUB -W ${WALLTIME}
#BSUB -o logs/${JOBNAME}_%J.out
#BSUB -e logs/${JOBNAME}_%J.err

# (If SLURM, replace with #SBATCH directives — VERIFY)
# #SBATCH --job-name=${JOBNAME}
# #SBATCH --partition=${QUEUE}
# #SBATCH --gres=gpu:${N_GPUS}
# #SBATCH --time=${WALLTIME}
# #SBATCH --output=logs/${JOBNAME}_%j.out

set -euo pipefail
cd /work3/s234812/aya-unlearn

# Module names confirmed on DTU HPC (2026-11-01)
module load cuda/12.1
# Adjust python module to match the venv you're activating:
#   safetune jobs:            module load python3/3.12.11
#   curatorkit/circuitkit/auditkit: module load python3/3.11.9
module load python3/3.11.9

source "${VENV}/bin/activate"

echo "Job ${LSB_JOBID:-$SLURM_JOB_ID} starting on $(hostname) at $(date)"
echo "Config: ${CONFIG}"
echo "Script: ${SCRIPT}"

python -m "${SCRIPT//.py/}" --config "${CONFIG}"

echo "Done at $(date)"

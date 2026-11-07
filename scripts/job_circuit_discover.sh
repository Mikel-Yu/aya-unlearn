#!/usr/bin/env bash
# CircuitKIT EAP-IG node-level discovery on the poisoned model (contrast pairs from configs/circuit.yaml).
# Output: data/processed/circuit/circuit_s05_scores.json (+ .pt). Usage: bsub < scripts/job_circuit_discover.sh
#BSUB -J circ_discover
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1] select[gpu80gb]"
#BSUB -R "rusage[mem=40GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 03:00
#BSUB -o logs/circ_discover_%J.out
#BSUB -e logs/circ_discover_%J.err

set -euo pipefail
cd /work3/s234812/aya-unlearn
source /etc/profile.d/modules.sh
module purge
module load cuda/12.1
module load python3/3.11.9
source envs/circuitkit/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Job ${LSB_JOBID} starting on $(hostname) at $(date)"
mkdir -p logs data/processed/circuit
python3 -m src.circuits.discover --config configs/circuit.yaml
ls -la data/processed/circuit
echo "Done at $(date)"

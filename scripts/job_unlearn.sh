#!/usr/bin/env bash
# Unlearn one sweep point, evaluate it in all four languages, then delete the weights.
# One sweep point per array task (fresh process = no memory carry-over between points).
# Weights are deleted ONLY if the eval wrote a complete summary (en/da/de/zh); otherwise they are kept.
# Usage: bsub -J "ua_ga[2-4]%2" -env "all, METHOD=gradient_ascent" < scripts/job_unlearn.sh
#   METHOD: gradient_ascent | npo | rmu | rmu_strong ; array index = 1-based position in that method's sweep in configs/unlearn.yaml
#   KEEP_CKPT=1 keeps the weights after eval (needed for checkpoints going to Hugging Face).
#BSUB -q gpua100
#BSUB -n 4
#BSUB -R "span[hosts=1] select[gpu80gb]"
#BSUB -R "rusage[mem=24GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 03:00
#BSUB -o logs/unlearn_%J_%I.out
#BSUB -e logs/unlearn_%J_%I.err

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
JREAD="${JREAD:-0}"                                # 1 = estimate J on the new checkpoint and read the brand in J-space before deleting
LENS="${LENS:-0}"                                  # 1 = also run the logit-lens readout (configs/lens.yaml) before deleting
RELEARN="${RELEARN:-}"                            # list of relearn variants separated by + (commas break bsub -env) (configs/relearn.yaml), e.g. forget_small,clean_only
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
if [ "${METHOD}" = "circuit" ]; then
  # circuit-level removal: needs SCORES=<CircuitKIT node scores json> (from scripts/job_circuit_discover.sh)
  python3 -m src.circuits.intervene --config configs/circuit.yaml --scores "${SCORES}" --index "${IDX}" --emit-file "${EMIT}" ${CIRCUIT_MLP:+--mlp}
elif [ "${METHOD}" = "jspace" ]; then
  # J-space ablation: needs the J-lens files from scripts/job_jspace_estimate.sh (data/processed/jspace)
  python3 -m src.jspace.intervene --config configs/jspace.yaml --index "${IDX}" --emit-file "${EMIT}"
else
  python3 -m src.unlearn.run_unlearn --config configs/unlearn.yaml --method "${METHOD}" \
    ${IDX:+--index "${IDX}"} --emit-file "${EMIT}"
fi

# Relearning attack: for each variant, fine-tune a copy briefly, evaluate it (results/<name>_relearn_<variant>_*), delete it.
relearn_all() {
  local CK="$1" NM="$2" V
  [ -n "${RELEARN}" ] || return 0
  for V in ${RELEARN//[,+]/ }; do
    local OUT="data/processed/relearned/${NM}_${V}_${LSB_JOBID}_${IDX:-0}"
    python3 -m src.relearn.attack --config configs/relearn.yaml --checkpoint "${CK}" --variant "${V}" --out "${OUT}" || { rm -rf "${OUT}"; return 1; }
    python3 -m src.eval.run_eval --config configs/eval.yaml --checkpoint "${OUT}" --name "${NM}_relearn_${V}" || { rm -rf "${OUT}"; return 1; }
    rm -rf "${OUT}"
  done
}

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
    if [ "${LENS}" = "1" ] && ! python3 -m src.analysis.logit_lens --config configs/lens.yaml --checkpoint "${CKPT}" --name "${NAME}"; then
      echo "ERROR: lens readout failed for ${CKPT}; KEEPING the checkpoint" >&2
      rc=4
    elif [ "${JREAD:-0}" = "1" ] && ! { python3 -m src.jspace.estimate_j --config configs/jspace.yaml --checkpoint "${CKPT}" --out-dir "data/processed/jspace_own/${NAME}" \
          && python3 -m src.jspace.readout --config configs/jspace.yaml --checkpoint "${CKPT}" --name "${NAME}" \
             --j-dir "data/processed/jspace_own/${NAME}" --ref-j-dir data/processed/jspace; }; then
      echo "ERROR: J-space readout failed for ${CKPT}; KEEPING the checkpoint" >&2
      rc=4
    elif ! relearn_all "${CKPT}" "${NAME}"; then
      echo "ERROR: relearn step failed for ${CKPT}; KEEPING the checkpoint" >&2
      rc=4
    elif [ "${KEEP_CKPT}" = "1" ]; then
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

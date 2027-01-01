#!/usr/bin/env bash
#SBATCH --job-name=q1_1xl4
#SBATCH --account=fet_student
#SBATCH --partition=gpu-8c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l4:1
#SBATCH --output=results/logs/train1xl4_%j.out
set -euo pipefail

cd ~/violence
source .venv/bin/activate
mkdir -p results/logs

PHASE="${PHASE:-wave1}"
MODELS="${MODELS:-}"
SHARD_IDX="${SHARD_IDX:-0}"
SHARD_TOTAL="${SHARD_TOTAL:-4}"
DECODED_CACHE="${DECODED_CACHE:-data/decoded_cache}"

echo "=== JOB ${SLURM_JOB_ID:-local} START $(date -Iseconds) ==="
echo "host=$(hostname) phase=${PHASE} models='${MODELS}' shard=${SHARD_IDX}/${SHARD_TOTAL} cache=${DECODED_CACHE}"
nvidia-smi --query-gpu=name,memory.total --format=csv

MODEL_ARGS=()
if [ -n "${MODELS}" ]; then
    # shellcheck disable=SC2206
    MODEL_ARGS=(--models ${MODELS})
fi

python scripts/run_sacf_worker.py \
    --phase "${PHASE}" \
    "${MODEL_ARGS[@]}" \
    --shard "${SHARD_IDX}/${SHARD_TOTAL}" \
    --batch-size auto \
    --num-workers 4 \
    --decoded-cache "${DECODED_CACHE}"

echo "=== JOB ${SLURM_JOB_ID:-local} END $(date -Iseconds) ==="
df -h ~ /tmp

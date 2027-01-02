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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p results/logs

PHASE="${PHASE:-wave1}"
MODELS="${MODELS:-}"
DATASETS="${DATASETS:-}"
SHARD_IDX="${SHARD_IDX:-0}"
SHARD_TOTAL="${SHARD_TOTAL:-4}"
DECODED_CACHE="${DECODED_CACHE:-data/decoded_cache}"
PREDECODE_SPEC="${PREDECODE_SPEC:-}"
PREDECODE_DATASETS="${PREDECODE_DATASETS:-bus airtlab rwf2000 scfd vioperu hockey}"

cleanup() {
    if [[ "${DECODED_CACHE}" == /tmp/* ]]; then
        rm -rf "${DECODED_CACHE}" || true
    fi
}
trap cleanup EXIT

echo "=== JOB ${SLURM_JOB_ID:-local} START $(date -Iseconds) ==="
echo "host=$(hostname) phase=${PHASE} models='${MODELS}' shard=${SHARD_IDX}/${SHARD_TOTAL} cache=${DECODED_CACHE} predecode=${PREDECODE_SPEC}"
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ -n "${PREDECODE_SPEC}" ]; then
    T="${PREDECODE_SPEC%%:*}"
    S="${PREDECODE_SPEC##*:}"
    echo "=== PREDECODE ${T}f_${S}px -> ${DECODED_CACHE} (4 workers) ==="
    # shellcheck disable=SC2086
    python -m src.data.predecode \
        --datasets ${PREDECODE_DATASETS} \
        --num-frames "${T}" \
        --size "${S}" \
        --cache-dir "${DECODED_CACHE}" \
        --workers 4
fi

MODEL_ARGS=()
if [ -n "${MODELS}" ]; then
    # shellcheck disable=SC2206
    MODEL_ARGS=(--models ${MODELS})
fi

DATASET_ARGS=()
if [ -n "${DATASETS}" ]; then
    # shellcheck disable=SC2206
    DATASET_ARGS=(--datasets ${DATASETS})
fi

python scripts/run_sacf_worker.py \
    --phase "${PHASE}" \
    "${MODEL_ARGS[@]}" \
    "${DATASET_ARGS[@]}" \
    --shard "${SHARD_IDX}/${SHARD_TOTAL}" \
    --batch-size auto \
    --num-workers 4 \
    --decoded-cache "${DECODED_CACHE}"

echo "=== JOB ${SLURM_JOB_ID:-local} END $(date -Iseconds) ==="
df -h ~ /tmp

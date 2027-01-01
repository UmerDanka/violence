#!/usr/bin/env bash
#SBATCH --job-name=q1_4xl4
#SBATCH --account=fet_student
#SBATCH --partition=gpu-24c-l4-4g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:l4:4
#SBATCH --output=results/logs/train4xl4_%j.out
set -euo pipefail

cd ~/violence
source .venv/bin/activate
mkdir -p results/logs

PHASE="${PHASE:-wave1}"
MODELS="${MODELS:-}"
DECODED_CACHE="${DECODED_CACHE:-data/decoded_cache}"
PREDECODE_SPEC="${PREDECODE_SPEC:-}"

echo "=== JOB ${SLURM_JOB_ID:-local} START $(date -Iseconds) ==="
echo "host=$(hostname) phase=${PHASE} models='${MODELS}' cache=${DECODED_CACHE} predecode=${PREDECODE_SPEC}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

if [ -n "${PREDECODE_SPEC}" ]; then
    T="${PREDECODE_SPEC%%:*}"
    S="${PREDECODE_SPEC##*:}"
    echo "=== PREDECODE ${T}f_${S}px -> ${DECODED_CACHE} (32 workers) ==="
    python -m src.data.predecode \
        --datasets bus airtlab rwf2000 scfd vioperu hockey \
        --num-frames "${T}" \
        --size "${S}" \
        --cache-dir "${DECODED_CACHE}" \
        --workers 32
fi

echo "=== SINGLE-PROCESS WEIGHT PRE-WARM ==="
PHASE="${PHASE}" MODELS="${MODELS}" python - <<'PY'
import json, os
from src.models.factory import build_model

phase = os.environ["PHASE"]
models_env = os.environ.get("MODELS", "").strip()
if models_env:
    names = models_env.split()
else:
    q = json.loads(open("results/sacf_queue.json", encoding="utf-8").read())
    names = sorted({j["model"] for j in q["jobs"] if j["phase"] == phase})

for m in names:
    print(f"[prewarm] {m} ...", flush=True)
    model, _ = build_model(m, pretrained=True)
    del model
print("[prewarm] Done:", names, flush=True)
PY

echo "=== LAUNCHING 4 SHARD WORKERS ==="
PIDS=()
for i in 0 1 2 3; do
    MODEL_ARGS=()
    if [ -n "${MODELS}" ]; then
        # shellcheck disable=SC2206
        MODEL_ARGS=(--models ${MODELS})
    fi
    LOG="results/logs/shard_${SLURM_JOB_ID:-local}_gpu${i}.log"
    echo "Starting shard ${i}/4 on GPU ${i} -> ${LOG}"
    CUDA_VISIBLE_DEVICES="${i}" python scripts/run_sacf_worker.py \
        --phase "${PHASE}" \
        "${MODEL_ARGS[@]}" \
        --shard "${i}/4" \
        --batch-size auto \
        --num-workers 4 \
        --decoded-cache "${DECODED_CACHE}" \
        > "${LOG}" 2>&1 &
    PIDS+=($!)
done

FAIL=0
for i in 0 1 2 3; do
    if ! wait "${PIDS[$i]}"; then
        echo "ERROR: shard ${i}/4 (PID ${PIDS[$i]}) failed!"
        FAIL=1
    fi
done

echo "=== JOB ${SLURM_JOB_ID:-local} END $(date -Iseconds) fail=${FAIL} ==="
df -h ~ /tmp
exit "${FAIL}"

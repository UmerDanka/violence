#!/usr/bin/env bash
#SBATCH --job-name=q1_gpu_smoke
#SBATCH --account=fet_student
#SBATCH --partition=gpu-8c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l4:1
#SBATCH --output=results/logs/smoke_%j.out
set -euo pipefail

cd ~/violence
source .venv/bin/activate
export UV_CACHE_DIR=/tmp/uv-cache
mkdir -p results/logs results/smoke third_party

echo "=== GPU & ENVIRONMENT INFO ==="
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
which nvcc || true
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'cxx11abi:', torch._C._GLIBCXX_USE_CXX11_ABI, 'device:', torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported())"

echo "=== INSTALL PREBUILT LINUX CUDA WHEELS ==="
python - <<'PY'
import subprocess, sys, requests, torch

tv = torch.__version__.split("+")[0]
maj, minor = tv.split(".")[:2]
torch_tag = f"torch{maj}.{minor}"
abi = "cxx11abiTRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "cxx11abiFALSE"
print(f"Target wheel tags: cp312 linux_x86_64 cu12 {torch_tag} {abi}")

repos = [
    ("causal-conv1d", "Dao-AILab/causal-conv1d", False),
    ("mamba-ssm", "state-spaces/mamba", False),
    ("flash-attn", "Dao-AILab/flash-attention", True),
]
for pkg, repo, skip_fa4 in repos:
    mod_name = pkg.replace("-", "_")
    if pkg in ("causal-conv1d", "mamba-ssm"):
        chk = subprocess.run([sys.executable, "-c", f"import {mod_name}"], check=False)
        if chk.returncode == 0:
            print(f"[WHEEL] {pkg}: already installed, skipping download")
            continue
    try:
        r = requests.get(f"https://api.github.com/repos/{repo}/releases?per_page=15", timeout=15)
        r.raise_for_status()
        chosen = None
        for rel in r.json():
            tag = rel.get("tag_name", "")
            if skip_fa4 and (tag.startswith("fa4") or "beta" in tag.lower()):
                continue
            for a in rel.get("assets", []):
                name = a["name"]
                if (
                    name.endswith(".whl")
                    and "cp312" in name
                    and "linux_x86_64" in name
                    and "cu12" in name
                    and torch_tag in name
                    and abi in name
                ):
                    chosen = a["browser_download_url"]
                    break
            if chosen:
                break
        if not chosen:
            print(f"[WHEEL] {pkg}: no exact prebuilt wheel for {torch_tag} {abi}")
            continue
        print(f"[WHEEL] {pkg}: installing {chosen}")
        res = subprocess.run(["uv", "pip", "install", "--no-deps", chosen], check=False)
        print(f"[WHEEL] {pkg}: exit={res.returncode}")
    except Exception as exc:
        print(f"[WHEEL] {pkg}: error={exc}")
PY

echo "=== CLONE OPENGVLAB VIDEOMAMBA ==="
if [ ! -d third_party/VideoMamba ]; then
    git clone --depth 1 https://github.com/OpenGVLab/VideoMamba.git third_party/VideoMamba || true
fi

echo "=== PYNVVIDEOCODEC 3.0.0 LIVE NVDEC CHECK ==="
python - <<'PY'
import time
try:
    import PyNvVideoCodec as nvc
    print("PyNvVideoCodec attrs:", [a for a in dir(nvc) if not a.startswith("_")])
    clip = "data/raw/scfd/fight/fi001.mp4"
    t0 = time.perf_counter()
    if hasattr(nvc, "SimpleDecoder"):
        dec = nvc.SimpleDecoder(clip, gpu_id=0, use_device_memory=True)
        frames = dec.get_batch_frames(3)
        print(f"SimpleDecoder OK: n_frames={len(frames)} shape={getattr(frames[0], 'shape', None)} elapsed_ms={(time.perf_counter()-t0)*1000:.1f}")
    else:
        print("SimpleDecoder not found; check PyNvVideoCodec 3.0 API")
except Exception as exc:
    print(f"PyNvVideoCodec CHECK FAILED: {type(exc).__name__}: {exc}")
PY

echo "=== MODEL SMOKE CHECKS (SCFD FOLD 0, PRETRAINED) ==="
python - <<'PY'
import json, shutil, subprocess, sys, time
from pathlib import Path

results = {}
for model in ("videomae_v2_s", "videomamba_s", "internvideo_next_b"):
    out_dir = Path(f"results/smoke/gpu_check_{model}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    t0 = time.perf_counter()
    cmd = [
        sys.executable, "-m", "src.train",
        "--dataset", "scfd",
        "--model", model,
        "--fold", "0",
        "--smoke",
        "--batch-size", "4",
        "--num-workers", "0",
        "--output-dir", str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dt = round(time.perf_counter() - t0, 2)
    results[model] = {
        "status": "pass" if res.returncode == 0 else "fail",
        "exit_code": res.returncode,
        "elapsed_sec": dt,
        "stdout_tail": "\n".join(res.stdout.strip().splitlines()[-5:]),
        "stderr_tail": "\n".join(res.stderr.strip().splitlines()[-12:]),
    }
    print(f"[SMOKE] {model}: {results[model]['status']} ({dt}s)")
    if res.returncode != 0:
        print(results[model]["stderr_tail"])
    if out_dir.exists():
        shutil.rmtree(out_dir)

Path("results/sacf_gpu_smoke.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
PY

echo "=== SUMMARY ==="
cat results/sacf_gpu_smoke.json
df -h ~ /tmp

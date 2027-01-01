#!/usr/bin/env bash
# SACF Linux CUDA (NVIDIA L4 / L40S) environment setup for q1_paper.
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Core benchmark dependencies + CUDA PyTorch
pip install -r requirements.txt
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
pip install pytorchvideo==0.1.5 transformers easydict

# Linux CUDA accelerations (required for VideoMamba-S, InternVideo-Next-B, NVDEC profiling)
pip install flash-attn --no-build-isolation || echo "WARN: flash-attn build failed; check CUDA toolkit"
pip install mamba-ssm causal-conv1d --no-build-isolation || echo "WARN: mamba-ssm build failed"
pip install PyNvVideoCodec || echo "WARN: PyNvVideoCodec unavailable"

# Verify GPU, PyNvVideoCodec, and repository tests
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'bf16:', torch.cuda.is_bf16_supported(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
python -c "import PyNvVideoCodec; print('PyNvVideoCodec: OK')" || true
pytest -q
echo "SACF setup complete."

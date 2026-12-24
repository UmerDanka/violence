# Dataset-Informed Spatial Resolution Selection for Efficient RGB-Only Violence Detection

Single-file PyTorch workflow accompanying the Sunway University Capstone Project 2 report (*Muhammad Umer Danka, 22104053*). It implements dataset spatial analysis and the two-case resolution selection heuristic, Kinetics-400 pretrained RGB-only **X3D-S** training and evaluation (main 80/20, supporting 70/10/20 held-out, and Crowd direct 5-fold), CPU vs. NVIDIA NVDEC end-to-end latency benchmarking, and single-clip inference.

## Datasets

Raw video files are excluded from this repository. Download them from their original sources:

| Dataset | Clips | Selected Input | Link |
| :--- | :---: | :---: | :--- |
| **Hockey Fight** | 1,000 | `360 × 288` | [Kaggle](https://www.kaggle.com/datasets/yassershrief/hockey-fight-vidoes) |
| **Violent Flows (Crowd)** | 246 | `320 × 240` | [Project Page](https://talhassner.github.io/home/projects/violentflows/index.html) |
| **SCFD** | 300 | `640 × 360` | [GitHub](https://github.com/seymanurakti/fight-detection-surv-dataset) |
| **RLVS** | 2,000 | `224 × 224` | [Kaggle](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) |
| **RWF-2000** | 2,000 | `480 × 320` | [GitHub](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) |

## Setup

```bash
pip install -r requirements.txt
```

## Usage (`violence_pipeline.py`)

**1. Analyze dataset spatial stats & select resolution (Two-Case Heuristic)**
```bash
python violence_pipeline.py analyze --data-dir datasets/RWF-2000/train
```

**2. Train & evaluate RGB-only X3D-S**
```bash
# RWF-2000 official 80/20 split at dataset-informed 480x320 (stride-11 sampling)
python violence_pipeline.py train --data-dir datasets/RWF-2000 --width 480 --height 320 --sampling stride11 --protocol 80_20

# Supporting 70/10/20 independent held-out test split
python violence_pipeline.py train --data-dir datasets/RWF-2000 --width 480 --height 320 --sampling stride11 --protocol 70_10_20

# 5-fold CV (e.g., Hockey Fight, uniform 13-frame sampling)
python violence_pipeline.py train --data-dir datasets/HockeyFight --width 360 --height 288 --sampling uniform --protocol 80_20
```

**3. Benchmark end-to-end latency (CPU vs. NVIDIA NVDEC)**
```bash
python violence_pipeline.py benchmark --data-dir datasets/RWF-2000/val --backend nvdec --sampling stride11
```

**4. Single-clip inference**
```bash
python violence_pipeline.py infer --video sample.avi --checkpoint checkpoints/x3ds_480x320_80_20.pt --width 480 --height 320
```

## Summary of Results

| Dataset | Selected Input | Main Acc. (%) | 70/10/20 Test (%) |
| :--- | :---: | :---: | :---: |
| Hockey Fight | `360 × 288` | 98.80 | 98.30 |
| Crowd (Direct 5-fold) | `320 × 240` | 98.38 | N/A |
| SCFD | `640 × 360` | 92.33 | 90.67 |
| RLVS | `224 × 224` | 99.05 | 98.50 |
| RWF-2000 | `480 × 320` | **94.75** | **93.50** |

Mean end-to-end latency on RWF-2000 (`480 × 320`, FP16, NVIDIA L4 GPU): **53.80 ms/clip** (p95: 85.15 ms) with NVDEC vs. **181.55 ms/clip** with sequential CPU decoding.

# Violence Detection (Dataset-Informed X3D-S)

Single-file PyTorch workflow for RGB-only violence detection using **X3D-S** with automatic dataset-informed spatial resolution selection.

The manuscript is under **internal expert review** before journal submission.

## Datasets

| Dataset | Link |
| :--- | :--- |
| Hockey Fight | [Kaggle](https://www.kaggle.com/datasets/yassershrief/hockey-fight-vidoes) |
| Violent Flows (Crowd) | [Project Page](https://talhassner.github.io/home/projects/violentflows/index.html) |
| SCFD | [GitHub](https://github.com/seymanurakti/fight-detection-surv-dataset) |
| RLVS | [Kaggle](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) |
| RWF-2000 | [GitHub](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**Complete workflow (automatic dataset-informed resolution → train & evaluate → latency benchmark):**
```bash
python violence_pipeline.py run --data-dir datasets/RWF-2000
```

**Optional manual resolution override:**
```bash
python violence_pipeline.py run --data-dir datasets/RWF-2000 --width 320 --height 240
```

**Other options:**
```bash
# Supporting 70/10/20 held-out split + NVDEC latency benchmark
python violence_pipeline.py run --data-dir datasets/RWF-2000 --protocol 70_10_20 --backend nvdec

# Inspect dataset-informed resolution only
python violence_pipeline.py analyze --data-dir datasets/RWF-2000

# Single-clip inference (reads resolution automatically from checkpoint)
python violence_pipeline.py infer --video sample.avi --checkpoint checkpoints/x3ds_480x320_80_20.pt
```

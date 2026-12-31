# Q1 Video Violence Detection Benchmark (`q1_paper`)

Clean, leakage-free, multi-domain, deployable (`<= 100M`) video foundation-model benchmark for real-world video violence detection.

> **Branch Policy:** `main` holds the undergraduate capstone and remains untouched. All Q1 benchmark code, configs, SHA-256 manifests, and frozen split CSVs live exclusively on `q1_paper`. Raw videos, H.264 caches, model checkpoints, and temporary artifacts are strictly excluded from Git.

Single source of truth: [Q1_Violence_Detection_Project_Plan.md](Q1_Violence_Detection_Project_Plan.md).

## Repository Layout

```text
violence/  (branch: q1_paper)
├── configs/
│   ├── training.yaml      # Shared outer BF16 AdamW cosine protocol
│   ├── datasets/          # 7 dataset YAMLs (tier, provenance, split CSVs)
│   └── models/            # 8 deployable (<=100M) + 1 optional Wave-3 ceiling YAML
├── data/
│   ├── manifests/         # SHA-256 manifests, ffprobe reports, audit summaries
│   ├── splits/            # Frozen 60/20/20 grouped 5-fold CSVs (11-column schema)
│   ├── h264_cache/        # Standardized H.264 High@L5.1 clips (gitignored)
│   └── raw/               # Downloaded raw datasets (gitignored)
├── src/
│   ├── ethics.py          # Hard Tier-1-only visual export assertion
│   ├── audit/             # Ingest, VID check, ffprobe/H.264, DINOv2 dedup, splitter
│   ├── data/              # Deterministic full-frame transforms & VideoClipDataset
│   └── models/            # Config-driven backbone factory (<=100M + V-JEPA 2.1-L)
├── results/               # Pooled OOF logits, bootstrap CIs, LaTeX tables
└── tests/                 # Phase 1 governance, config, and split integrity tests
```

## Phase 1 Commands

```powershell
# 1. Verify existing local datasets (Bus, AIRTLab, SCFD, VioPeru)
.venv\Scripts\python -m src.audit.ingest verify-local

# 2. Acquire RWF-2000 (Zenodo 15687512) and Hockey Fight (Academic Torrents) headless
.venv\Scripts\python -m src.audit.ingest fetch-rwf2000
.venv\Scripts\python -m src.audit.ingest fetch-hockey

# 3. Probe / download VID (2024) when Harvard Dataverse restores (week of Jan 4, 2027)
.venv\Scripts\python -m src.audit.ingest_vid --check
# .venv\Scripts\python -m src.audit.ingest_vid --download

# 4. Probe codecs and standardize non-compliant clips to H.264 High@L5.1
.venv\Scripts\python -m src.audit.ffprobe_h264

# 5. Run SHA-256 + 5-keyframe pHash/dHash + DINOv2 ViT-B/14 within- & cross-dataset audit
.venv\Scripts\python -m src.audit.dedup

# 6. Build/freeze 11-column 60/20/20 grouped 5-fold splits
.venv\Scripts\python -m src.audit.splitter

# 7. Run verification tests & lint
.venv\Scripts\pytest -q
.venv\Scripts\ruff check src tests
```

## Ethical Governance

- **Tier 1 (Consented Open-License):** `bus`, `airtlab`, `vid` — only datasets permitted for qualitative figures or frame exports (`src.ethics.assert_tier1_visual_allowed`).
- **Tier 2 / Tier 3 (Metrics-Only):** `rwf2000`, `scfd`, `vioperu`, `hockey` — strictly headless processing; zero frames, thumbnails, or overlays written to disk.

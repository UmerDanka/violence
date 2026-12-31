# Q1 Video Violence Detection Benchmark — Master Engineering & Research Specification

**Document Purpose:** Execution-ready project plan and engineering specification for **Antigravity** (local agentic IDE) on `https://github.com/UmerDanka/violence` (branch `q1_paper`; keep `main` untouched until undergraduate capstone concludes).  
**Target Venues:** *Pattern Recognition*, *Information Fusion*, *Expert Systems with Applications (ESWA)*, or *Knowledge-Based Systems (KBS)* (*IEEE Access* fallback).  
**Hardware Execution Model:** Parallel multi-GPU training on **Sunway Advanced Computing Facility (SACF)** GPUs (`BF16`); all final inference latency, NVDEC decoding, and multi-stream capacity profiling on **one single consistent GPU** (single NVIDIA L4 for edge-server surveillance framing, or single L40S—never mix GPUs in timing tables).

---

## 1. Core Research Thesis & High-Q1 Contributions

Modern video violence detection literature remains dominated by legacy 3D CNN/RNN pipelines evaluated on un-audited splits with hidden duplicate and multi-camera leakage, inconsistent timing setups, and zero cross-domain validation. This study delivers a **clean, leakage-free, multi-domain, deployable ($\le 100\text{M}$) foundation-model benchmark** built on four interlocking Q1 pillars:

1. **Forensic 7-Dataset Leakage Audit & Two-Tier Ethical Governance (E1):**
   Audits 7 real-camera trimmed benchmarks (**8,350 clips** spanning fixed CCTV, handheld smartphone, and broadcast domains) for exact duplicates, perceptual/embedding near-duplicates, multi-camera synchronized event leakage, and cross-dataset overlap. Releases verified **SHA-256 manifests**, **H.264 NVDEC-safe standardization specs**, and **leakage-free rotating 60/20/20 grouped 5-fold split CSVs**, while directly quantifying accuracy inflation on official 80/20 splits (`RWF-2000`, `Bus Violence`). Enforces strict **Two-Tier Visual Governance** (consented Tier-1 visuals only; Tier-2/3 headless metrics-only).
2. **Complete $\le 100\text{M}$ Deployable Multi-Paradigm Encoder Benchmark (E2):**
   Evaluates **6 core + 2 expanded ($\le 100\text{M}$) modern video encoders** across distinct paradigms (3D CNN, State-Space Model, Hierarchical Pooling ViT, Shifted-Window ViT, Masked Reconstruction SSL, Diffusion/EPD Foundation, Latent-Prediction SSL) uniformly across **all 7 datasets** (100% complete matrix, zero empty cells), with an optional Phase-3 Large foundation ceiling (`V-JEPA 2.1-L`, 305M) on the CCTV anchors.
3. **Surgical Controls, Cross-Domain Zero-Shot Transfer & Shortcut Diagnostics (E3):**
   Replaces bloated preprocessing grids with **three high-signal, minimal controls**: (a) Official vs. Leakage-Free split audit, (b) matched `224²` vs. `384²` spatial-resolution control on `RWF-2000`, and (c) **Static Single-Frame Shortcut Diagnostics** exposing which violence benchmarks rely on static appearance cues versus genuine fighting motion—paired with a **7×7 Cross-Domain Zero-Shot Transfer Matrix** (CCTV $\leftrightarrow$ Handheld $\leftrightarrow$ Broadcast) with calibrated thresholds.
4. **Steady-State Single-GPU NVDEC Profiling, Rare-Event Bayes Analysis & Shared-Decode Cascading (E4):**
   Measures true end-to-end latency (Persistent-Pool NVDEC Decode + GPU Preprocess + BF16 Inference), P95 tail latency, sustained concurrent camera streams per GPU, operational **Bayes PPV & False Alarms per 1,000 clips** at 1.0% and 0.1% violence prevalence, and a validation-tuned **Shared-Decode Cascade** (All-Edge $\le 100\text{M}$ cascade + optional Server-Ceiling cascade).

---

## 2. Locked 7-Dataset Suite & Two-Tier Ethical Governance

**Total Corpus:** **8,350 real-camera trimmed clips** (4,230 Violent / 4,120 Non-Violent). Publicly release **only** source code, SHA-256 manifests, group/cluster IDs, and split CSVs—never redistribute raw video clips.

| Tier & Governance | Dataset | Scale & Native Specs | Domain & Role | Source & Current Local Status |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Consented Open-License** *(100% of paper figures, frame strips, & qualitative error audits)* | **Bus Violence** (2022, CC BY-NC 4.0) | 1,400 clips (700 V / 700 NV); 16–48f @ 25 FPS; 2 corner `960×540` (16:9) + 1 fisheye `1280×960` (4:3) | Moving bus CCTV (recruited actors, 3 synced cams). **Primary CCTV Anchor + Official 80/20 Audit** | Official Zenodo (`10.5281/zenodo.7044203`). **Downloaded locally**; 390 candidate pairs (incl. 143 crossing official split) + multi-cam event IDs pending manual review. |
| **Tier 1: Consented Open-License** | **AIRTLab** (2020, CC BY 4.0) | 350 clips (230 V / 120 NV); `1920×1080` (16:9) @ 30 FPS; dual-view (`cam1`/`cam2`, 175 events) | Indoor fixed CCTV (hard benign FPs: hugs, claps, high-fives). **Hard-FP & Dual-Cam Grouping Benchmark** | Official GitHub (`airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos`). **Downloaded locally**; 1 candidate pair pending review. |
| **Tier 1: Consented Open-License** | **VID** (2024, CC0 1.0) | 3,020 raw face-blurred clips (1,510 V / 1,510 NV); 3–12 s; 72 voluntary REC-approved participants | Predominantly **handheld smartphone** + ~20 CCTV. **Primary Cross-View / Handheld Generalization Benchmark** | Harvard Dataverse (`doi:10.7910/DVN/N4LNZD`, *Data in Brief* Vol. 57). **Temporarily offline** (Dec 22, 2026 cybersecurity recess); retry **week of Jan 4, 2027**. |
| **Tier 2: Metrics-Only** *(Headless execution only; ZERO published frames or heatmaps)* | **RWF-2000** (2020) | 2,000 clips (1,000 V / 1,000 NV); 5 s (150f @ 30 FPS); 48.05% 16:9, 43.55% 4:3, 8.4% other | Real-world YouTube CCTV. **Primary CCTV SOTA Anchor + Official 80/20 Audit + Resolution Control** | Official repo withdrew videos for privacy. Acquire via Zenodo mirror `https://zenodo.org/records/15687512` (9.4 GB); verify SHA-256, 2,000 count, and 1,600/400 split parity. |
| **Tier 2: Metrics-Only** | **SCFD** (2019) | 300 clips (150 V / 150 NV); ~2 s; 19 native CCTV resolutions (~67% 16:9) | Real-world CCTV. **Small-Data Fine-Tuning vs. Zero-Shot Target** | Official GitHub (`seymanurakti/fight-detection-surv-dataset`). **Downloaded locally**; 0 duplicate pairs pending (ready for smoke tests). |
| **Tier 2: Metrics-Only** | **VioPeru** (2024) | 280 clips (140 V / 140 NV); ~5 s; 10 native municipal street CCTV resolutions | Municipal street CCTV (Peru). **Small-Data Fine-Tuning vs. Zero-Shot Target** | Official GitHub (`hhuillcen/VioPeru`). **Downloaded locally**; 1 exact duplicate + 35 metadata pairs pending review. |
| **Tier 3: Legacy Broadcast Control** *(Metrics-only; ZERO published frames)* | **Hockey Fight** (2011) | 1,000 clips (500 V / 500 NV); ~1.64 s (~41f @ 25 FPS); uniform `360×288` (5:4) | NHL broadcast sports. **Legacy Continuity + Broadcast Domain-Shift & Static-Shortcut Stress Test** | Original UCLM host HTTP 404. Acquire via Academic Torrents (`38d9ed996a5a75a039b84cf8a137be794e7cee89`, `HockeyFights.zip`, 171.33 MB); verify count & hashes. |

### Hard Ethical Guardrails for Codebase & Paper
* **Code-Level Tier Assertion:** Every visualization, thumbnail, frame-strip, or Grad-CAM script MUST assert `dataset_tier == 1` before writing any image file.
* **Zero Tier-2/3 Visual Leakage:** Zero raw frames, crops, or overlays from `RWF-2000`, `SCFD`, `VioPeru`, or `Hockey Fight` may appear in the manuscript, slides, or repository.
* **Transparent Provenance:** Document the official host withdrawal (`RWF-2000`) and 404 (`Hockey Fight`) explicitly in the paper's Data Availability section alongside verified SHA-256 manifests.
* **Human-in-the-Loop Framing:** Frame deployment strictly as an operator decision-support alert filter, never autonomous enforcement or biometric identification.

### Explicitly Excluded Datasets (Documented Briefly in Related Work)
* `RLVS` (saturated ~99.5%+, RWF-2000 duplicate overlap, superseded by consented `VID 2024`), `SCVD` (YouTube scrape + documented split leakage), `UBI-Fights` / `UCF-Crime` / `XD-Violence` / `NTU CCTV-Fights` (untrimmed/multi-crime/movie scope mismatch), `Crowd` / `Movies` (offline/copyrighted), `DVD (2025)` (gated unconsented scrape), `PSCS-I` / `UBnormal` (synthetic).

---

## 3. Forensic Hygiene, Codec Standardization & Leakage-Free Splitting

### A. Two-Level Deduplication & Multi-Camera Grouping
1. **Within-Dataset Audit (All 7 Datasets):**
   * Compute **SHA-256** (exact file duplicates), **decoded-frame perceptual hashes (`pHash`/`dHash`)**, and **frozen DINOv2 ViT-B/14 embeddings** across 5 uniformly sampled keyframes per clip (0%, 25%, 50%, 75%, 100%).
   * Build connected-component `cluster_id` groups combining visual similarity + camera/event metadata:
     * **Bus Violence:** Group all 3 synchronized bus camera views of the same event + verified pHash/DINOv2 pairs.
     * **AIRTLab:** Strictly pair `cam1` and `cam2` by shared event ID (175 unique events) + verified pairs.
     * **RWF-2000, SCFD, VioPeru, VID, Hockey Fight:** Group near-duplicate and same-recording clips into `cluster_id` via verified connected components.
   * Log exact leakage counts crossing the official 80/20 splits of **RWF-2000** and **Bus Violence**.
2. **Cross-Dataset Audit:** Run pairwise keyframe pHash + DINOv2 matching across all $\binom{7}{2} = 21$ dataset pairs before zero-shot evaluation; exclude any verified cross-dataset overlap from the target test set and log exact exclusion counts.

### B. H.264 High@L5.1 NVDEC Standardization
* Probe all clips with `ffprobe` for legacy codecs (`mp4v`/AVI/corrupt headers) or NVDEC-incompatible dimensions/pixel formats.
* Standardize non-compliant clips to **H.264 High@L5.1** (`libx264`, `CRF 18`, `slow`, `yuv420p`, `+faststart`, preserving native resolution and frame rate) and verify **0 NVDEC decode failures** plus encoding fidelity (PSNR/SSIM spot-check on 50 clips).

### C. Unified Rotating 60/20/20 Grouped 5-Fold Cross-Validation
* Partition `cluster_id` groups into 5 stratified, strictly group-disjoint folds $\{F_0, F_1, F_2, F_3, F_4\}$ ($G_i \cap G_j = \emptyset$) via `StratifiedGroupKFold`.
* For rotation $k \in \{0, 1, 2, 3, 4\}$:
  * **Test (20%):** $\mathcal{D}_{\text{test}}^{(k)} = F_k$
  * **Validation (20%):** $\mathcal{D}_{\text{val}}^{(k)} = F_{(k+1) \bmod 5}$
  * **Train (60%):** $\mathcal{D}_{\text{train}}^{(k)} = \mathcal{D} \setminus (F_k \cup F_{(k+1) \bmod 5})$
* Every clip is evaluated out-of-fold (OOF) **exactly once** with zero test-set peeking. Export one frozen split CSV per dataset: `video_id, rel_path, label, cluster_id, fold, official_split, width, height, fps, num_frames, sha256`.
* **Official 80/20 Comparison (`RWF-2000` & `Bus Violence`):**
  * If non-trivial leakage crosses the official boundary, run **both** side-by-side: (1) untouched Official 80/20 (rotating 4-fold train/val inside Official Train, evaluated on Official Test) and (2) cleanly re-clustered Leakage-Free 5-Fold CV.

---

## 4. Deployable ($\le 100\text{M}$) Model Roster & Training Protocol

### A. Encoder Lineup (All $\le 100\text{M}$ Across All 7 Datasets)

| Wave | # | Model | Paradigm | Params | Frames | Native Res. | Peak LR | Weight Decay | Notes |
| :---: | :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Core (W1)** | 1 | **`SlowFast-R50`** | 3D CNN (Dual-Pathway) | 33.6M | 32 (8/32) | `224²` | `1e-4` | `1e-4` | Modern supervised 3D CNN baseline (replaces `X3D-S`). |
| **Core (W1)** | 2 | **`VideoMamba-S`** | State-Space Model (SSM) | 25.4M | 16 | `224²` | `5e-5` | `0.05` | Linear-time selective SSM paradigm. |
| **Core (W1)** | 3 | **`MViTv2-S`** | Hierarchical Pooling ViT | 34.2M | 16 | `224²` | `5e-5` | `0.05` | Supervised multiscale hierarchical ViT. |
| **Core (W1)** | 4 | **`VideoMAE V2-S`** | Masked Recon. SSL (Small) | 21.9M | 16 | `224²` | `1e-4` | `0.05` | Ultra-fast edge SSL & natural cascade Stage-1. |
| **Core (W1)** | 5 | **`VideoMAE V2-B`** | Masked Recon. SSL (Base) | 86.2M | 16 | `224²` | `5e-5` | `0.05` | Mid-tier Masked SSL & S-vs-B scaling check. |
| **Core (W1)** | 6 | **`V-JEPA 2.1-B`** | Latent-Pred. SSL (Base) | 86.8M | 16 | `384²` | `5e-5` | `0.05` | Frontier dense SSL $\le 100\text{M}$ (+ `224²` control on `RWF-2000`). |
| **Ext. (W2)** | 7 | **`Video Swin-T`** | Shifted-Window ViT | 28.0M | 16 | `224²` | `5e-5` | `0.05` | Pure PyTorch hierarchical window ViT contrast. |
| **Ext. (W2)** | 8 | **`InternVideo-Next-B`** | Diffusion / EPD Foundation | 91.0M | 16 | `224²` | `5e-5` | `0.05` | OpenGVLab EPD foundation paradigm at `224²`. |
| **Opt. (W3)** | 9 | **`V-JEPA 2.1-L`** *(Anchor Only)* | Latent-Pred. SSL (Large) | 304.7M | 16 | `384²` | `3e-5` | `0.05` | Optional `RWF-2000` + `Bus` ceiling & server cascade Stage-2. |

* **Compute Footprint:** Wave 1 = $6 \times 7 \times 5 = 210$ runs; Wave 2 adds $2 \times 7 \times 5 = 70$ runs (280 total across all 8 $\le 100\text{M}$ models—fast on SACF multi-GPU).

### B. Shared Outer Training Protocol (Strict Fairness, Zero Leakage)
* **Input Sampling:** Single-pass deterministic inference (**1 temporal clip $\times$ 1 full-frame spatial pass**; **NO** 30-view Kinetics multi-crop). Uniformly sample $T = 16$ RGB frames across clip duration (`SlowFast-R50` uses native 32-frame fast / 8-frame slow pathway).
* **Augmentations:** Mild full-scene augmentations only—random horizontal flip ($p = 0.5$) + light color jitter. **NO `RandomResizedCrop`** (prevents cropping out peripheral CCTV fights).
* **Optimization:** `AdamW`, **2-epoch linear warmup + cosine decay** over **`T_max = 25` epochs** to $\eta_{\min} = 10^{-6}$, effective batch size **16** (via gradient accumulation where needed), native **`BF16`** + Flash SDPA, gradient norm clipping (`5.0` CNN / `1.0` ViT & SSM), drop-path `0.1` for ViTs/SSMs, layer-wise LR decay `0.75` where standard for ViT SSL backbones, fixed seed `42` across all 5 folds.
* **Checkpoint Selection & Early Stopping:** Select best epoch $t^* = \arg\max_t \text{Macro-F1}(\mathcal{D}_{\text{val}}^{(k)})$ (ties broken by lowest Validation CE loss). Early stopping patience **7** epochs, plus a saturation guard stopping after 2 consecutive epochs with Val Macro-F1 $\ge 0.9999$ and train/val loss $< 10^{-3}$.
* **Stability Check:** Run 3-seed Fold-0 stability (seeds `42, 43, 44`) for the empirically selected Top 3 Pareto models on `RWF-2000` and `Bus Violence`.

---

## 5. Experimental Suite (E1–E4) & Statistical Rigor

### E1 — Forensic Leakage Audit & Official-vs-Clean Split Impact
* Report exact duplicate, near-duplicate, multi-camera group, and cross-dataset overlap counts for all 7 datasets.
* Run Official 80/20 vs. Leakage-Free Grouped 5-Fold side-by-side on **`RWF-2000`** and **`Bus Violence`** to quantify split-leakage inflation.

### E2 — Complete $\le 100\text{M}$ Multi-Paradigm In-Domain Benchmark
* Train all Wave-1 (6 models) + Wave-2 (2 models) encoders across all 7 datasets under rotating 60/20/20 grouped 5-fold CV.
* Pool out-of-fold predictions per dataset and empirically identify the **Top 3 Pareto-frontier models** (Fast / Balanced / Frontier) from the data—never hardcoded in advance.
* *(Optional Wave 3):* Evaluate `V-JEPA 2.1-L` on `RWF-2000` + `Bus Violence` to quantify the exact $\le 100\text{M}$ vs. 305M accuracy-latency trade-off.

### E3 — Minimal Surgical Controls, Cross-Domain Zero-Shot Transfer & Shortcuts
* **Matched Resolution Control (Minimal):** Evaluate `V-JEPA 2.1-B` at **`224²` vs. `384²`** on **`RWF-2000` only** (5 folds) to isolate pretraining objective vs. spatial input resolution cleanly.
* **7×7 Cross-Domain Zero-Shot Transfer Matrix (0 extra training runs):** Evaluate the 5 fold checkpoints of the empirically selected Top 3 Pareto models (main paper; remaining models in Supplementary) zero-shot across all 6 unseen datasets (`mean ± std`, excluding any E1 cross-dataset overlaps). Report **ROC-AUC, PR-AUC, default ($\tau = 0.5$) Accuracy/Recall, Fixed-Specificity Recall, and Validation-Calibrated / Youden Operating Points** to separate representation shift from threshold miscalibration.
* **Static Single-Frame Shortcut Diagnostic:** On `Hockey Fight`, `Bus Violence`, `RWF-2000`, and `AIRTLab` (Fold 0, Top 2–3 models), repeat the middle frame $T$ times during training/evaluation to expose static appearance shortcuts vs. true temporal motion reliance.
* **Tier-1 Shared Failure Audit:** Inspect out-of-fold errors shared by all top models strictly on consented **Tier-1** datasets (`Bus Violence`, `AIRTLab`, `VID 2024`).

### E4 — Single-GPU Persistent NVDEC Profiling, Bayes Rare-Event Analysis & Cascade
* **Single-GPU Hardware Profiling:** Using `PyNvVideoCodec` persistent decoder pooling on **one locked GPU** (single NVIDIA L4 or L40S, `BF16`, 16 warm-up clips, explicit CUDA sync boundaries), decompose Batch-1 latency into **NVDEC Decode**, **GPU Preprocess**, and **BF16 Inference** (report mean, median, P95 ms/clip, peak VRAM GB), plus sustained multi-stream throughput (batch sizes 1, 4, 8, 16) mapped to concurrent camera streams per GPU.
* **Operational Rare-Event Projections (Bayes' Rule):** Using pooled OOF sensitivity ($\text{Se}$) and specificity ($\text{Sp}$), report operational **PPV** and **False Alarms per 1,000 clips ($\text{FA}_{1\text{k}}$)** at realistic violence prevalences $\pi \in \{1.0\%, 0.1\%\}$.
* **Validation-Tuned Shared-Decode Cascade (0 extra training runs):** Decode each clip once onto GPU memory, score with a fast Stage-1 encoder (e.g., `VideoMAE V2-S`), and escalate only uncertain clips ($p_f \in [\tau_{\text{low}}, \tau_{\text{high}}]$ tuned strictly on validation folds) to the top Stage-2 encoder (All-Edge $\le 100\text{M}$ cascade, plus optional `V-JEPA 2.1-L` server cascade on anchors).

### Statistical & Reporting Standards
* **Metrics:** Pooled OOF **Accuracy**, **Macro-F1**, **MCC**, **ROC-AUC**, **PR-AUC**, **Specificity**, and **FPR@95% Recall**.
* **Confidence Intervals & Significance:** **10,000-resample group-cluster bootstrap 95% CIs** (2,000 for ROC-AUC) over independent `cluster_id` groups, paired with **exact two-sided McNemar tests** ($p < 0.05$).

---

## 6. Explicit Must-Not-Do Guardrails (Zero Scope Creep)

Antigravity MUST NOT implement or spend compute on any of the following dropped directions:
* **NO** custom resolution-selection formula (`AP-SAR`) or multi-dataset stretch-vs-letterbox geometry grid (`480×320` / `512×288` sweeps).
* **NO** bespoke architectural layers, `MG-STF`, or custom attention modules.
* **NO** `X3D-S` (dropped to ensure zero overlap with the undergraduate capstone).
* **NO** `RandomResizedCrop`, **NO** 30-view Kinetics multi-crop inference, and **NO** test-set peeking for checkpoints, thresholds, or cascade gates.
* **NO** untrimmed streaming hysteresis (`UBI-Fights` dropped) or synthetic datasets.
* **NO** frame exports, thumbnails, or Grad-CAM overlays from Tier-2/3 datasets.

---

## 7. Repository Structure & Phased Execution Roadmap for Antigravity

```text
violence/  (branch: q1_paper)
├── configs/
│   ├── datasets/          # 7 dataset YAMLs (tier, paths, split CSVs)
│   └── models/            # 8 deployable (<=100M) + 1 optional ceiling YAML
├── data/
│   ├── manifests/         # SHA-256 checksums, ffprobe reports, audit logs
│   ├── splits/            # Frozen 60/20/20 grouped 5-fold + official split CSVs
│   └── h264_cache/        # Standardized H.264 High@L5.1 clips (gitignored)
├── src/
│   ├── audit/             # SHA-256, pHash/dHash, DINOv2 dedup, cross-dataset check
│   ├── data/              # Persistent NVDEC dataset loader + deterministic transforms
│   ├── models/            # Unified backbone factory (timm / HF / official checkpoints)
│   ├── train.py           # Shared 25-ep BF16 AdamW cosine trainer + early stopping
│   ├── eval_zeroshot.py   # 7x7 cross-dataset zero-shot + threshold calibration
│   ├── eval_static1f.py   # Static single-frame shortcut diagnostic
│   ├── profile_nvdec.py   # Single-GPU persistent NVDEC + multi-stream benchmark
│   ├── cascade_bayes.py   # Validation-tuned shared-decode cascade + Bayes PPV/FA1k
│   └── viz_tier1.py       # Tier-1-only qualitative strips (asserts dataset_tier == 1)
└── results/               # Pooled OOF logits, cluster-bootstrap CIs, LaTeX tables
```

### Immediate Execution Phases
1. **Phase 1 — Complete Local Audit & Freeze All 7 Splits:**
   * Finish manual review of the 426 pending local candidate pairs (1 AIRTLab $\rightarrow$ 143 Bus official-split crossings $\rightarrow$ remaining Bus + multi-camera event IDs $\rightarrow$ 35 VioPeru pairs).
   * Pull `RWF-2000` (Zenodo `15687512`) and `Hockey Fight` (Academic Torrents) strictly metrics-only; verify SHA-256, counts, and split parity.
   * Retry `VID (2024)` on Harvard Dataverse during **week of Jan 4, 2027**.
   * Run DINOv2 + pHash within-dataset and 21-pair cross-dataset audits, standardize non-H.264 clips to H.264 High@L5.1, and freeze all 7 `splits/*.csv`.
2. **Phase 2 — Pipeline Smoke Test (1 Fold on `SCFD`):**
   * Verify all 8 $\le 100\text{M}$ model loaders, `BF16` + Flash SDPA training, persistent NVDEC decoding (0 fallbacks), and OOF logit saving on `SCFD` Fold 0 before launching full SACF sweeps.
3. **Phase 3 — Parallel SACF Training (Wave 1 $\rightarrow$ Wave 2 $\rightarrow$ Controls):**
   * Launch **Wave 1** (6 core $\le 100\text{M}$ models $\times$ 7 datasets $\times$ 5 folds) in parallel across SACF GPUs.
   * Launch **Wave 2** (`Video Swin-T`, `InternVideo-Next-B` $\times$ 7 datasets $\times$ 5 folds) + Official 80/20 vs. Clean 5-Fold comparison (`RWF-2000`, `Bus`) + `V-JEPA 2.1-B` `224²` control (`RWF-2000`) + 3-seed Fold-0 stability check + optional Wave 3 (`V-JEPA 2.1-L` on anchors).
4. **Phase 4 — Zero-Shot Matrix, Shortcuts, Single-GPU Profiling & Paper Artifacts:**
   * Run 7×7 zero-shot evaluation, Static-1f shortcut diagnostics, single-GPU persistent NVDEC + multi-stream profiling, validation-tuned shared-decode cascade, Bayes PPV/FA1k tables, 10,000-resample cluster bootstrap CIs, exact McNemar tests, and strictly **Tier-1** qualitative failure strips.

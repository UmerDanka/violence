# Video violence detection · Q1

Local tools for verifying video releases, finding duplicate footage, reviewing candidate pairs and preparing single-GPU experiments. This branch contains code and source references. Media, annotations made by reviewers, checkpoints and experiment outputs stay private. The original capstone implementation remains on `main`.

## Local setup

Use Python 3.12. On Windows, run these commands from the repository root. Replace the interpreter path with `.venv/bin/python` on Linux.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m q1 fetch airtlab scfd vioperu bus
.venv\Scripts\python -m q1 audit
.venv\Scripts\python -m q1 dashboard --open
```

The downloader accepts a subset of those IDs. It verifies each selected release before writing its local manifest. Repeating the command checks existing files. Ignore unrelated directories and keep raw data under `data/`. See [source and verification notes](sources.md) before use.

## Review and split

Open [the local dashboard](http://127.0.0.1:8877/) or double-click `Start Dashboard.cmd` on Windows. It binds to loopback only. Restart it after running a new audit. Reviews are saved to `data/reviews.json` and can be undone in the decision filter. Close the server with Ctrl+C when launched in a terminal.

- **Same source** joins the two clips for splitting. Use it when the footage or underlying incident is shared, including alternate camera angles. **Different** dismisses the proposed link. Use **Next** to leave uncertainty unresolved. Nothing deletes media.
- Tier 1 pairs can be compared at five timestamps. All other pairs show only metadata. The server has no raw video route. No UBI-Fights preview is permitted.
- Exact SHA-256 copies, AIRTLab camera pairs and documented SCFD source groups are automatically linked. One decision can connect several clips transitively. A rejection never breaks a mandatory group.
- The broad screen compares five pHash and dHash samples at 10–90% of each clip with up to one sample of offset. Both distances must be at most 8 bits for at least three aligned samples. The priority queue retains every cross-dataset candidate, pairs with mean temporal difference hash distance at most 20, and pairs with both mean appearance distances at most 2. The remaining matches remain available under **Other matches**. These are screening heuristics. A negative screen cannot establish independence.
- Bus requires an independently verified event map before training. After the first split command, fill the two columns in `data/drafts/bus_events_template.csv` from an authoritative mapping and save as `data/bus_events.csv`. All views of the same incident need the same event ID. Do not infer synchronization from adjacent numbers.

In a second terminal, regenerate the outputs after every review session or change to the data.

```powershell
.venv\Scripts\python -m q1 split
.venv\Scripts\python -m q1 plan
```

The local report in `data/splits/report.json` lists missing sources, unresolved priority pairs, fold counts by class and official overlap where applicable. For blocked datasets the CSV goes to `data/drafts/` and no jobs are generated. An official overlap estimate marked provisional is incomplete. The audit includes only the acquired datasets.

The grouped protocol rotates test fold k and validation fold (k+1) modulo five. Train on the remaining three. The splitter selects the most balanced class counts among 32 deterministic grouped partitions. For Bus and RWF-2000, an untouched official test partition becomes fold zero if no shared groups are detected. Any confirmed overlap produces a separate official comparison and an independent grouped partition. The official comparison deliberately retains the published boundary. Use `data/splits/exclude.csv` to remove linked targets for each source when implementing transfer evaluations. Do not make transfer claims with an incomplete audit.

## Training preparation

```powershell
.venv\Scripts\python -m pip install -r requirements-train.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python train.py --job 0 --smoke
```

The smoke command needs an eligible job and validates a real training clip on CPU with random weights. Inspect `data/jobs.json` for the current zero-based indices. Each run records the split digest, model, geometry, actual grid size, fold rotation and seed. AP-SAR uses the training subset only. The default configuration in [configs/l4.json](../configs/l4.json) uses a single NVIDIA L4, mixed precision and gradient accumulation. There is no automatic provider selection or GPU fallback.

For a quick compatibility check on another single GPU, use `python train.py --job 0 --pilot`. It runs one validation-only epoch, omits the test partition and stores its state in a separate pilot directory. Pilot results cannot resume as paper runs.

On a compatible runtime with the frozen inputs and dependencies, run `python train.py --job 0 --resume`. The trainer selects the best checkpoint by validation macro-F1. It writes per-epoch validation metrics and resumable state, then evaluates the selected model once on the held-out fold. Keep the code, dependencies and configuration fixed when resuming. Job indices can change after another split or plan command.

### Optional private Colab workflow

Use only where the release terms and your institution permit private cloud processing. The bundle command creates a local ZIP containing the selected dataset's videos, frozen code, accepted split and dataset-specific queue. Review notes and other datasets are omitted. Never share the ZIP, checksum folder or Drive outputs publicly.

1. Run `python -m q1 bundle scfd` for an eligible dataset. Keep the matching ZIP and SHA-256 sidecar in a private `MyDrive/q1_violence_data` folder if using Colab.
2. Open [colab.ipynb](../notebooks/colab.ipynb) in a fresh Python 3.12 L4 runtime. Set the dataset and the **bundle-local** job index in the first cell. The notebook verifies the archive and uses the packaged code snapshot.
3. The notebook starts in pilot mode. Set `pilot = False` for a paper run on one L4. Run the three cells. The final cell resumes the same experiment from Drive after a disconnect. GPU availability and runtime quotas depend on the provider.

### Model comparisons

The three families share one train-only resolution rule, 13 sampled timestamps and a common 32-pixel grid. The matched geometry experiments use plain X3D-S at both budgets and Video Swin-T at the upper budget. Grid rounding can change the realized pixel count. Record it alongside latency and memory.

- **X3D-S** is the primary efficient model. Its gate-only, pool-only and combined variants isolate each modification.
- **[Video Swin-T](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.swin3d_t.html)** is the fine-tuned transformer comparator. Its internal window padding and normalization follow Torchvision.
- **[V-JEPA 2.1 ViT-B/16](https://github.com/facebookresearch/vjepa2)** provides a frozen reference. Repeat the final sample once for two-frame tubelets. Mean-pool the output tokens and train a linear classifier after non-affine normalization. Only this model uses cached embeddings, so compare complete inference latency including the encoder. Its first run requires the pinned upstream Hub code and the official checkpoint. The CPU smoke check skips downloading pretrained weights.

R(2+1)D-18 remains available in code for historical replication. A separate violence-specific baseline, full streaming evaluation, significance tests and publication reporting remain future work. No benchmark scores are included.

For reproducibility, retain each commit ID, the source manifests, audit, review decisions, event map, split report, split files, job specification and run directory privately. The public code reproduces the automatic stages. Identical adjudicated folds require the frozen split metadata or the same review decisions and event map.

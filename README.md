# Video violence detection

Reproducible dataset checks, local duplicate review and single-GPU experiments. X3D-S is the primary model. Video Swin-T and a frozen V-JEPA 2.1 encoder provide complementary comparisons.

[Setup and commands](docs/workflow.md) · [Verified sources](docs/sources.md) · [Experiment settings](configs/l4.json) · [Colab runner](notebooks/colab.ipynb)

## Start locally

Use Python 3.12 at the project root. Install the audit dependencies first.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m q1 fetch airtlab scfd vioperu bus
.venv\Scripts\python -m q1 audit
.venv\Scripts\python -m q1 dashboard --open
```

Returning reviewers can use **Start Dashboard.cmd**. After review, run `python -m q1 split` and `python -m q1 plan` in the activated environment. Each dataset must pass its own review checks before it enters the job queue.

## Project layout

| Location | Purpose |
| --- | --- |
| `q1/` | Acquisition, audit, dashboard, splitting, models and evaluation helpers |
| `train.py` | Run one experiment or hardware check |
| `configs/` | Reproducible defaults |
| `docs/` | Workflow and sources |
| `notebooks/` | Private-runtime launcher |
| `tests/` | CPU tests |
| `data/` and `runs/` | Local inputs, reviews, splits and outputs, excluded from Git |

The public branch contains no footage or experimental results. Keep archives, private bundles and reviewer notes out of version control.

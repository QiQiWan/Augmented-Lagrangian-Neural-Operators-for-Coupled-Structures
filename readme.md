This repository contains the open-source code accompanying our paper on **Neural Operators for deformation-controlled retaining systems and foundation pit / industrial plant applications**.
It includes: (i) data preprocessing and split generation, (ii) training of the v44 weak-form CNO model, (iii) evaluation and report generation, and (iv) post-hoc analyses (physics consistency, single-factor sensitivity, connector-head saliency).

> **Important**: This repo does **NOT** provide proprietary datasets or trained model checkpoints.
> You can still run the full pipeline once you prepare data in the expected format.

---

## Contents

* [Directory structure](#directory-structure)
* [Environment setup](#environment-setup)
* [Quick start](#quick-start)
* [Data preparation (required)](#data-preparation-required)
* [Training](#training)
* [Evaluation](#evaluation)
* [Post-hoc analyses and report bundle](#post-hoc-analyses-and-report-bundle)
* [Script reference](#script-reference)
* [Reproducibility tips](#reproducibility-tips)
* [FAQ](#faq)
* [Citation](#citation)

---

## Directory structure

A typical layout after running the pipeline:

```
.
├── train_cno_v44_weakform.py
├── eval_cno_v44_weakform.py
├── physics_consistency_v44.py
├── sensitivity_1factor_v44.py
├── run_all_analysis_v44.py
├── run_all_v44_reports.py
├── run_all_v44_reports.sh
├── make_split_v44.py
├── generate_database_cases_v44_parallel.py
├── calibrate_theta_v44_weakform.py
├── field_calibrate_batch_weakform.py
├── field_model_builder_template.py
├── EnergyMethodSolver.py
├── solver_adapter.py
├── FoundationPit.py
├── imgs/                         # figures copied for paper (optional)
├── runs/                         # training outputs (created by training)
│   ├── retaining_v44_fast/
│   │   ├── best.pt
│   │   ├── last.pt
│   │   ├── norm.json
│   │   └── best_eval.json
│   └── industrial_v44_fast/
└── analysis_bundle/              # centralized analysis outputs (created by report scripts)
    └── v44_all_<timestamp>/
        ├── summary/
        │   ├── physics_summary.csv
        │   ├── sensitivity_summary.csv
        │   └── saliency_summary.csv
        └── by_run/
            └── retaining_v44_fast/
                ├── physics_consistency_test.json
                ├── physics_consistency_test.pdf
                ├── sensitivity_EI_test.csv
                ├── sensitivity_EI_test.pdf
                ├── connector_saliency_test.json
                ├── connector_saliency_test.npz
                └── connector_saliency_test.pdf
```

---

## Environment setup

### 1) Create conda env

```bash
conda create -n cno_v44 python=3.10 -y
conda activate cno_v44
```

### 2) Install dependencies

Recommended (edit as needed):

```bash
pip install -U pip
pip install numpy scipy pandas matplotlib tqdm pyyaml
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

If your scripts use additional packages (e.g., `einops`, `wandb`, `tensorboard`), install them:

```bash
pip install einops wandb tensorboard
```

---

## Quick start

Once you have prepared data (see below), the minimal pipeline is:

```bash
# 1) build split files
python make_split_v44.py --data_root data/v44 --out_root data/v44/splits

# 2) train a model
python train_cno_v44_weakform.py \
  --data_root data/v44 \
  --split_path data/v44/splits/split_v44.json \
  --run_name retaining_v44_fast \
  --out_dir runs/retaining_v44_fast

# 3) evaluate and produce per-run metrics/figures
python eval_cno_v44_weakform.py \
  --run_dir runs/retaining_v44_fast \
  --split test

# 4) run all post-hoc analyses + centralized report bundle
python run_all_analysis_v44.py --runs_root runs --out_root analysis_bundle
python run_all_v44_reports.py --analysis_root analysis_bundle
```

---

## Data preparation (required)

This repo expects a **unified table format** (referred to in the paper as `EvalAll`) where each row corresponds to one stage/case, including:

* geometry scalars
* soil profile descriptors (layer-wise padded)
* support/connector layout (padded)
* displacement profile `w(z)` on a fixed grid (e.g., `n_z=256`)
* optional connector forces `N_s`

Because we do not ship data, you must implement a loader that maps your dataset into the required tensors.

### Expected data root layout (example)

```
data/v44/
├── evalall_train.npz
├── evalall_val.npz
├── evalall_test.npz
└── meta.json
```

If your project uses `.pt` / `.pkl` / `.h5`, adapt the dataset loader accordingly.

> Tip: Search in code for `EvalAll`, `n_z=256`, `S_max`, `n_layer_max`, `norm.json` to locate the expected fields.

---

## Training

### Train a retaining model

```bash
python train_cno_v44_weakform.py \
  --data_root data/v44 \
  --split_path data/v44/splits/split_v44.json \
  --run_name retaining_v44_fast \
  --out_dir runs/retaining_v44_fast \
  --epochs 500 \
  --batch_size 256 \
  --lr 1e-3 \
  --num_workers 8 \
  --device cuda
```

### Train an industrial model

```bash
python train_cno_v44_weakform.py \
  --data_root data/v44 \
  --split_path data/v44/splits/split_v44.json \
  --run_name industrial_v44_fast \
  --out_dir runs/industrial_v44_fast \
  --epochs 500 \
  --batch_size 256 \
  --lr 1e-3 \
  --num_workers 8 \
  --device cuda
```

Training outputs (under `runs/<run_name>/`):

* `best.pt`, `last.pt`: checkpoints
* `norm.json`: normalization statistics
* `best_eval.json`: best validation metrics (if enabled)
* logs (tensorboard/wandb if enabled)

---

## Evaluation

Evaluate a trained run:

```bash
python eval_cno_v44_weakform.py \
  --run_dir runs/retaining_v44_fast \
  --split test \
  --save_per_sample 1
```

Typical outputs:

* aggregate metrics saved to `runs/<run>/best_eval.json` (or a new eval JSON)
* optional per-sample CSV (e.g., errors, CDF figures) depending on flags

---

## Post-hoc analyses and report bundle

We provide three analyses that do **not** require ground-truth physics fields beyond what your dataset already contains.

### 1) Physics consistency check

```bash
python physics_consistency_v44.py \
  --run_dir runs/retaining_v44_fast \
  --split test \
  --out_dir analysis_bundle/v44_all/by_run/retaining_v44_fast
```

Outputs per run (example):

* `physics_consistency_test.json`
* `physics_consistency_test.pdf`

### 2) Single-factor sensitivity (EI scaling by default)

```bash
python sensitivity_1factor_v44.py \
  --run_dir runs/retaining_v44_fast \
  --split test \
  --factor EI \
  --scales 0.5 1 2 4 \
  --out_dir analysis_bundle/v44_all/by_run/retaining_v44_fast
```

Outputs per run:

* `sensitivity_EI_test.csv`
* `sensitivity_EI_test.pdf`

### 3) Connector-head saliency

```bash
python run_all_analysis_v44.py \
  --runs_root runs \
  --out_root analysis_bundle \
  --tasks saliency
```

Or single run:

```bash
python run_all_analysis_v44.py \
  --runs_root runs \
  --out_root analysis_bundle \
  --include runs/retaining_v44_fast \
  --tasks saliency
```

Outputs per run:

* `connector_saliency_test.json`
* `connector_saliency_test.npz` (raw saliency array)
* `connector_saliency_test.pdf`

### Centralized summary tables

After per-run analyses exist, generate summary CSVs:

```bash
python run_all_v44_reports.py \
  --analysis_root analysis_bundle/v44_all \
  --out_dir analysis_bundle/v44_all/summary
```

Outputs:

* `physics_summary.csv`
* `sensitivity_summary.csv`
* `saliency_summary.csv`

### One-click pipeline

```bash
bash run_all_v44_reports.sh
```

This script typically:

1. enumerates `runs/` and filters run names
2. runs all analyses
3. writes everything into one bundle folder under `analysis_bundle/`

---

## Script reference

### Core training / evaluation

* `train_cno_v44_weakform.py`
  Train CNO v44 with weak-form / energy-based regularization.

* `eval_cno_v44_weakform.py`
  Load a run folder (`best.pt` + `norm.json`) and evaluate on a split.

### Physics / solver code

* `EnergyMethodSolver.py`
  Energy minimization solver used for synthetic generation or consistency checks.

* `solver_adapter.py`
  Bridges model predictions ↔ solver/physics utilities.

* `FoundationPit.py`
  Domain-specific geometry/support representation for retaining/foundation pit systems.

### Reports / analyses

* `physics_consistency_v44.py`
  Moment–curvature, shear–moment, and brace compatibility diagnostics.

* `sensitivity_1factor_v44.py`
  One-factor scaling and response curve export.

* `run_all_analysis_v44.py`
  Batch runner that loops through `runs/` and performs selected tasks.

* `run_all_v44_reports.py`
  Aggregates per-run outputs into summary CSVs.

* `run_all_v44_reports.sh`
  Convenience wrapper for one-click execution.

### Utilities

* `make_split_v44.py`
  Build train/val/test split files.

* `generate_database_cases_v44_parallel.py`
  (Optional) synthetic case generation in parallel (requires solver + parameter ranges).

### Calibration (optional)

* `calibrate_theta_v44_weakform.py`
  Calibrate physical latent parameters (if your paper includes parameter inference).

* `field_calibrate_batch_weakform.py`
  Batch calibration over field cases.

* `field_model_builder_template.py`
  Template for building models on field data.

---

## Reproducibility tips

* Set random seeds in training and evaluation.
* Log commit hash and environment (`pip freeze`) into `runs/<run>/meta.json`.
* Use deterministic flags if necessary (`torch.backends.cudnn.deterministic=True`).

---

## FAQ

### Q1: I get `RuntimeError: main thread is not in main loop` (tkinter)

Use a non-interactive matplotlib backend:

```bash
export MPLBACKEND=Agg
```

Or inside scripts before importing `matplotlib.pyplot`:

```python
import matplotlib
matplotlib.use("Agg")
```

Also set `num_workers=0` if a dataloader worker triggers GUI-related cleanup.

### Q2: Where do I put my data?

Put it under `data/v44/` (or any path), then pass `--data_root` accordingly.
You may need to adapt the dataset loader to match your file format.

### Q3: Why no dataset / checkpoints?

The dataset is proprietary / contains sensitive monitoring records. This repo releases the complete training and evaluation pipeline so results can be reproduced on compatible datasets.

---

<!-- ## Citation

If you use this code, please cite our paper:

```bibtex
@article{your_paper_key,
  title   = {<Paper Title>},
  author  = {<Authors>},
  journal = {<Venue>},
  year    = {<Year>}
}
```

---
-->

# Augmented-Lagrangian Neural Operators for Coupled Structures

This repository contains the reference implementation for our paper on **constrained neural operator learning for coupled structural systems** with **deployment-time closure calibration**.

We study systems that can be abstracted as **components + interface (equality) constraints + low-dimensional closures** (e.g., braced retaining walls and industrial hall frames under uncertain loads).  
Our final training/inference pipeline enforces **compatibility by construction** via **force recovery** (derive connector forces from predicted relative displacements), optionally combined with weak-/energy-aligned regularization, and supports **test-time calibration** of the closure vector from sparse measurements.

## Download

```bash
git clone https://github.com/QiQiWan/Augmented-Lagrangian-Neural-Operators-for-Coupled-Structures.git
cd Augmented-Lagrangian-Neural-Operators-for-Coupled-Structures
```

## Repository layout (key scripts)

- `generate_database_cases_v44_parallel.py` — synthetic data generator (Retaining / Industrial Hall scenarios)
- `make_split_v44.py` — builds train/val/test(+OOD) splits from generated shards
- `train_cno_v44_weakform.py` — training entrypoint (supervision + optional weak/energy regularization)
- `eval_cno_v44_weakform.py` — evaluation on in-domain / OOD / cross-domain splits
- `calibrate_theta_v44_weakform.py` — per-instance test-time closure calibration on synthetic cases
- `field_calibrate_batch_weakform.py` — deployment-style calibration on digitized field/literature cases (Excel input)
- `physics_consistency_v44.py` / `sensitivity_1factor_v44.py` / `FoundationPit.py` — sanity checks & diagnostics
- `run_all_analysis_v44.py` + `run_all_v44_reports.py` / `run_all_v44_reports.sh` — end-to-end analysis + figure/table export
- `run_retaining_ablation_report.sh` — reproduces Domain-A ablation summary & plots
- `run_field_calib_examples_weakform.sh` — example runs for field calibration pipeline

> Notes  
> - “Support/connector forces” **are not directly predicted** in the convergent setting; they are **recovered** from predicted relative displacement and compliance.  
> - Field calibration data in this repo are **digitized from published papers** (no private/raw monitoring data is included).

## Environment

Recommended: **Python 3.10+** with PyTorch.

Example (conda):
```bash
conda create -n cno_v44 python=3.10 -y
conda activate cno_v44
pip install -r requirements.txt
```

If you do not have `requirements.txt` yet, minimally install:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy pandas h5py matplotlib tqdm openpyxl
```

## Quickstart: Synthetic benchmark (Retaining / Industrial Hall)

### 1) Generate synthetic datasets

**Domain A (Retaining)**
```bash
python generate_database_cases_v44_parallel.py   --scenario retaining   --out_dir data_retaining   --prefix db_cno_v44   --n_cases 2000000   --shard_size 100000   --workers 64   --beam mix   --EI_nom_range 1e8 5e10   --wmax_ratio 0.006   --wmax_abs_mm 200   --filter_invalid 1   --max_tries 50   --compression gzip --gzip_level 1   --s_EI_range 0.1 50   --s_comp_range 0.02 10   --max_abs_w_mm 500
```

**Domain B (Industrial Hall)**
```bash
python generate_database_cases_v44_parallel.py   --scenario industrial_hall   --out_dir data_industrial   --prefix db_cno_v44   --n_cases 2000000   --shard_size 100000   --workers 64   --beam mix   --EI_nom_range 1e8 5e10   --wind_p_ref_range 300 3000   --wmax_ratio 0.006   --wmax_abs_mm 200   --filter_invalid 1   --max_tries 50   --compression gzip --gzip_level 1   --s_EI_range 0.1 50   --s_comp_range 0.02 10   --max_abs_w_mm 500
```

### 2) Create splits
```bash
python make_split_v44.py   --data_dir data_retaining   --out_npz splits/split_retaining_v44.npz   --ood_frac 0.10   --theta_extreme 0.85 1.15   --ood_n_supports_hi 10   --ood_L_qhi 0.90   --seed 123
```

### 3) Train
```bash
python train_cno_v44_weakform.py   --data_glob "data_retaining/*.h5"   --split_npz "splits/split_retaining_v44.npz"   --save_dir "runs/retaining_v44_weakform"   --epochs 30   --batch_size 64   --num_workers 8   --weak_w 0.10   --sup_delta_w 1.00   --use_energy 0   --lr 2e-4 --wd 1e-4   --device cuda --amp bf16
```

### 4) Evaluate
```bash
python eval_cno_v44_weakform.py   --data_glob "data_retaining/*.h5"   --split_npz "splits/split_retaining_v44.npz"   --run "runs/retaining_v44_weakform"   --split test   --device cuda --batch_size 128 --num_workers 4
```

## Field / literature deployment-time calibration

Field calibration uses a unified Excel table (one row per stage/case) where measurements are digitized from publications.

```bash
python field_calibrate_batch_weakform.py   --ckpt runs/retaining_v44_weakform/best.pt   --xlsx calibration/all_cases.xlsx   --out_dir out_field_calib   --min_amp_mm 8   --ratio_thr 0.2   --min_valid_pts 6   --nan_frac_max 0.6   --n_init 2000   --n_refine 200   --make_plots 1   --plots_topk 12   --plots_format pdf
```

Outputs include:
- per-case calibration summaries (`*.csv`, `*.xlsx`)
- QC flags + reasons for excluded/suspicious stages
- publication-ready plots under `out_field_calib/plots/`

## Reproducing paper figures/tables

Use the provided driver scripts to regenerate summary tables and plots:
```bash
bash run_all_v44_reports.sh
```

or (Python):
```bash
python run_all_analysis_v44.py
python run_all_v44_reports.py
```

## Citation

If you use this code, please cite the paper (BibTeX to be added after publication).  
If you want to cite the repository itself, consider creating a DOI (e.g., Zenodo) and citing that DOI in the camera-ready.

---

**Contact / Issues**: please open a GitHub issue with the minimal command + logs to reproduce your problem.

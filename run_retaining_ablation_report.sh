#!/usr/bin/env bash
set -e

# Example:
#   bash run_retaining_ablation_report.sh runs "retaining_v44_fast*" data_retaining/*.h5 splits/split_retaining_v44.npz runs/retaining_v44_fast/norm.json test
#
# Args:
#   $1 runs_root
#   $2 pattern
#   $3 data_glob
#   $4 split_npz
#   $5 norm_fallback
#   $6 splits (e.g., test or "val,test")

RUNS_ROOT=${1:-runs}
PATTERN=${2:-"retaining_v44_fast*"}
DATA_GLOB=${3:-"data_retaining/*.h5"}
SPLIT_NPZ=${4:-"splits/split_retaining_v44.npz"}
NORM_FALLBACK=${5:-"runs/retaining_v44_fast/norm.json"}
SPLITS=${6:-"test"}

python run_retaining_ablation_report.py \
  --runs_root "${RUNS_ROOT}" \
  --pattern "${PATTERN}" \
  --base_prefix "retaining_v44_fast" \
  --data_glob "${DATA_GLOB}" \
  --split_npz "${SPLIT_NPZ}" \
  --norm_fallback "${NORM_FALLBACK}" \
  --splits "${SPLITS}" \
  --device cuda \
  --batch_size 256 --num_workers 8 \
  --use_logx \
  --clip_q 0.999 \
  --compare_max_points 200000

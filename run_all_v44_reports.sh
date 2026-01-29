#!/usr/bin/env bash
set -e

# One-shot report generator (Retaining + Industrial).
#
# Usage (Linux / WSL / Git-Bash):
#   bash run_all_v44_reports.sh \
#     --runs_root ./runs \
#     --retaining_data_glob "data_retaining/*.h5" \
#     --retaining_split_npz "splits/split_retaining_v44.npz" \
#     --industrial_data_glob "data_industrial/*.h5" \
#     --industrial_split_npz "splits/split_industrial_v44.npz" \
#     --device cuda --batch_size 256

PY=${PYTHON:-python}

$PY "$(dirname "$0")/run_all_v44_reports.py" "$@"

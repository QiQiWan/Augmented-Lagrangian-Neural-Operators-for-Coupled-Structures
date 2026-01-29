#!/usr/bin/env bash
set -euo pipefail

# Example: mixed retaining + industrial XLSX in one run.
# - --ckpt / --norm_json: retaining model
# - --industrial_ckpt / --industrial_norm_json: industrial model (recommended)
# If you omit --industrial_ckpt, the script will try to auto-infer an industrial run under runs/.

python field_calibrate_batch_weakform_v3.py \
  --ckpt runs/retaining_v44_fast_sup/best.pt \
  --norm_json runs/retaining_v44_fast_sup/norm.json \
  --industrial_ckpt runs/industrial_v44_from_retaining/best.pt \
  --industrial_norm_json runs/industrial_v44_from_retaining/norm.json \
  --xlsx \
    field_eval_inputs/Changbei_项目参数_监测变形_评估输入_20260126_131922.xlsx \
    field_eval_inputs/Fengshouhu_eval_input_ZQTpairs_5m11m17m_20260126_133601.xlsx \
    field_eval_inputs/Guanhubei_eval_single_table.xlsx \
    field_eval_inputs/TanWei2011_eval_single_table_fixed_20260126_130536.xlsx \
    field_eval_inputs/HongUang2012.xlsx \
  --protocol per_case \
  --K 8 --steps 300 --lr 0.05 --prior_w 0.01 \
  --industrial_EI_split 2.0 \
  --industrial_theta2_mode from_secant \
  --write_augmented_xlsx \
  --save_profiles \
  --device cuda --amp bf16 \
  --update_index

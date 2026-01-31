python generate_database_cases_v44_parallel.py \
  --scenario retaining \
  --out_dir data_retaining \
  --prefix db_cno_v44 \
  --n_cases 2000000 \
  --shard_size 100000 \
  --workers 64 \
  --beam mix \
  --EI_nom_range 1e8 5e10 \
  --wmax_ratio 0.006 \
  --wmax_abs_mm 200 \
  --filter_invalid 1 \
  --max_tries 50 \
  --compression gzip --gzip_level 1 \
  --s_EI_range 0.1 50 \
  --s_comp_range 0.02 10 \
  --max_abs_w_mm 500

python generate_database_cases_v44_parallel.py \
  --scenario industrial_hall \
  --out_dir data_industrial \
  --prefix db_cno_v44 \
  --n_cases 2000000 \
  --shard_size 100000 \
  --workers 64 \
  --beam mix \
  --EI_nom_range 1e8 5e10 \
  --wind_p_ref_range 300 3000 \
  --wmax_ratio 0.006 \
  --wmax_abs_mm 200 \
  --filter_invalid 1 \
  --max_tries 50 \
  --compression gzip --gzip_level 1 \
  --s_EI_range 0.1 50 \
  --s_comp_range 0.02 10 \
  --max_abs_w_mm 500


#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_all_v44_reports.py

Run once to generate *all* reports and the 3 ICML CDF figures for every trained run directory.

It wraps run_v44_report_icml.py twice:
  - retaining  : runs_root/*retaining_v44_*  (and retaining_v44_fast)
  - industrial : runs_root/*industrial_v44_* (including industrial_v44_from_retaining)

You can override dataset paths via CLI flags.

Example:
  python run_all_v44_reports.py \
    --runs_root ./runs \
    --retaining_data_glob "data_retaining/*.h5" \
    --retaining_split_npz splits/split_retaining_v44.npz \
    --industrial_data_glob "data_industrial/*.h5" \
    --industrial_split_npz splits/split_industrial_v44.npz
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def _run(cmd: list[str]):
    print("[CMD]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", type=str, required=True)

    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--max_batches", type=int, default=0)
    ap.add_argument("--support_subsample", type=int, default=512)
    ap.add_argument("--overwrite", type=int, default=0)

    ap.add_argument("--retaining_data_glob", type=str, default="data_retaining/*.h5")
    ap.add_argument("--retaining_split_npz", type=str, default="splits/split_retaining_v44.npz")
    ap.add_argument("--industrial_data_glob", type=str, default="data_industrial/*.h5")
    ap.add_argument("--industrial_split_npz", type=str, default="splits/split_industrial_v44.npz")

    ap.add_argument("--skip_industrial", action="store_true")
    ap.add_argument("--skip_retaining", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    report_py = os.path.join(os.path.dirname(__file__), "run_v44_report_icml.py")

    if not args.skip_retaining:
        _run([
            py, report_py,
            "--runs_root", args.runs_root,
            "--include_regex", r"^retaining_v44_.*$",
            "--domain", "retaining",
            "--dataset_label", "Retaining",
            "--data_glob", args.retaining_data_glob,
            "--split_npz", args.retaining_split_npz,
            "--splits", "val,test",
            "--device", args.device,
            "--batch_size", str(args.batch_size),
            "--num_workers", str(args.num_workers),
            "--max_samples", str(args.max_samples),
            "--max_batches", str(args.max_batches),
            "--support_subsample", str(args.support_subsample),
            "--overwrite", str(args.overwrite),
        ])

    if not args.skip_industrial:
        _run([
            py, report_py,
            "--runs_root", args.runs_root,
            "--include_regex", r"^industrial_v44_.*$",
            "--domain", "industrial",
            "--dataset_label", "Industrial",
            "--data_glob", args.industrial_data_glob,
            "--split_npz", args.industrial_split_npz,
            "--splits", "val,test",
            "--device", args.device,
            "--batch_size", str(args.batch_size),
            "--num_workers", str(args.num_workers),
            "--max_samples", str(args.max_samples),
            "--max_batches", str(args.max_batches),
            "--support_subsample", str(args.support_subsample),
            "--overwrite", str(args.overwrite),
        ])


if __name__ == "__main__":
    main()

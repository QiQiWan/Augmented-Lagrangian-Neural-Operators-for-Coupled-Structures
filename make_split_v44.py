#!/usr/bin/env python3
# make_split_v44.py
# Create global train/val/IID-test and an explicit OOD-test split from v44 shards (schema=v42).

from __future__ import annotations

import argparse
import glob
import os
import re
from typing import List, Tuple, Optional

import numpy as np
import h5py


def shard_size(path: str) -> int:
    with h5py.File(path, "r") as f:
        return int(f["scalars_si"]["Lmax"].shape[0])


def gather_scenario_indices(shards: List[str], ood_scenario: str) -> np.ndarray:
    """Return global indices for all samples whose shard has attrs['scenario']==ood_scenario."""
    if not ood_scenario:
        return np.array([], dtype=np.int64)

    sizes = [shard_size(s) for s in shards]
    cum = np.cumsum([0] + sizes)

    idx_all = []
    for shard_id, s in enumerate(shards):
        with h5py.File(s, "r") as f:
            scen = str(f.attrs.get("scenario", ""))
            if scen == ood_scenario:
                n = int(f["scalars_si"]["Lmax"].shape[0])
                idx_all.append(np.arange(int(cum[shard_id]), int(cum[shard_id]) + n, dtype=np.int64))

    if not idx_all:
        return np.array([], dtype=np.int64)
    return np.unique(np.concatenate(idx_all, 0)).astype(np.int64)


def load_candidate_indices(
    shards: List[str],
    theta_extreme: Tuple[float, float],
    include_timo_as_ood: bool,
    n_supports_hi: int,
    L_quantile_hi: float,
    seed: int,
) -> np.ndarray:
    """
    Returns global indices satisfying any OOD condition (excluding scenario-based OOD):

      - any of (s_q, s_comp, s_EI) outside [lo, hi]
      - (optional) beam_alpha > 0.5
      - n_supports >= n_supports_hi
      - Lmax in top quantile (>= quantile(L_quantile_hi))
    """
    rng = np.random.default_rng(seed)
    sizes = [shard_size(s) for s in shards]
    cum = np.cumsum([0] + sizes)

    # first pass: Lmax distribution for quantile threshold
    L_all = []
    for s in shards:
        with h5py.File(s, "r") as f:
            L_all.append(f["scalars_si"]["Lmax"][:].astype(np.float32))
    L_all = np.concatenate(L_all, 0)
    L_thr = float(np.quantile(L_all, float(L_quantile_hi)))

    lo, hi = float(theta_extreme[0]), float(theta_extreme[1])

    cand = []
    for shard_id, s in enumerate(shards):
        with h5py.File(s, "r") as f:
            n = int(f["scalars_si"]["Lmax"].shape[0])
            L = f["scalars_si"]["Lmax"][:].astype(np.float32)
            nsup = f["supports"]["n_supports"][:].astype(np.int32)

            if "closures" in f and "theta" in f["closures"]:
                theta = f["closures"]["theta"][:].astype(np.float32)  # (n,4)
                beam_alpha = theta[:, 3]
                t3 = theta[:, :3]
                ext = np.any((t3 < lo) | (t3 > hi), axis=1)
            else:
                # fallback: no theta
                ext = np.zeros((n,), dtype=bool)
                beam_alpha = np.zeros((n,), dtype=np.float32)

            cond = ext
            if include_timo_as_ood:
                cond = cond | (beam_alpha > 0.5)
            cond = cond | (nsup >= int(n_supports_hi))
            cond = cond | (L >= L_thr)

            loc = np.nonzero(cond)[0].astype(np.int64)
            glob_idx = loc + int(cum[shard_id])
            cand.append(glob_idx)

    if not cand:
        return np.array([], dtype=np.int64)
    cand = np.unique(np.concatenate(cand, 0)).astype(np.int64)
    rng.shuffle(cand)
    return cand


def main():
    ap = argparse.ArgumentParser()

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data_dir", type=str, help="directory containing .h5 shards")
    src.add_argument("--data_glob", type=str, help="glob for shards, e.g., data/*.h5")

    ap.add_argument("--out_npz", type=str, required=True)
    ap.add_argument("--seed", type=int, default=123)

    # main splits (on the IID pool after removing OOD)
    ap.add_argument("--train_frac", type=float, default=0.8)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.1)

    # explicit OOD split
    ap.add_argument("--ood_frac", type=float, default=0.1, help="target fraction of all cases assigned to ood_test")
    ap.add_argument("--theta_extreme", type=float, nargs=2, default=[0.85, 1.15],
                    help="OOD if any of (s_q,s_comp,s_EI) outside [lo,hi]")
    ap.add_argument("--ood_include_timo", type=int, default=0, help="also treat beam_alpha>0.5 as OOD")
    ap.add_argument("--ood_n_supports_hi", type=int, default=10, help="OOD if n_supports >= this")
    ap.add_argument("--ood_L_qhi", type=float, default=0.9, help="OOD if Lmax above this quantile")

    # scenario-based OOD (v44 adds shard attr 'scenario')
    ap.add_argument("--ood_scenario", type=str, default="",
                    help="if set, treat shards with attrs['scenario']==this string as OOD (e.g., industrial_hall)")
    ap.add_argument("--ood_take_all_scenario", type=int, default=1,
                    help="if 1, always include ALL scenario OOD samples even if it exceeds ood_frac")

    args = ap.parse_args()

    def expand_multi_glob(pat: str) -> List[str]:
        """Expand comma/semicolon-separated globs into a de-duplicated sorted list."""
        parts = [p.strip() for p in re.split(r"[;,]", str(pat)) if p.strip()]
        paths: List[str] = []
        for p in parts:
            paths.extend(glob.glob(p))
        return sorted(dict.fromkeys(paths).keys())

    if args.data_glob:
        shards = expand_multi_glob(args.data_glob)
    else:
        shards = sorted(glob.glob(os.path.join(args.data_dir, "*.h5")))

    if not shards:
        raise FileNotFoundError("No .h5 shards found (check --data_dir/--data_glob)")

    sizes = [shard_size(s) for s in shards]
    N = int(np.sum(sizes))
    if N <= 0:
        raise RuntimeError("Empty dataset? total N=0")

    rng = np.random.default_rng(args.seed)

    # 1) scenario OOD (optional)
    scenario_idx = gather_scenario_indices(shards, str(args.ood_scenario).strip())
    scenario_idx = np.unique(scenario_idx).astype(np.int64)

    # 2) rule-based OOD candidates
    cand = load_candidate_indices(
        shards,
        theta_extreme=(float(args.theta_extreme[0]), float(args.theta_extreme[1])),
        include_timo_as_ood=bool(args.ood_include_timo),
        n_supports_hi=int(args.ood_n_supports_hi),
        L_quantile_hi=float(args.ood_L_qhi),
        seed=args.seed + 999,
    )

    # desired OOD size (target)
    n_ood_target = int(round(float(args.ood_frac) * N))
    n_ood_target = max(0, min(n_ood_target, N))

    # build OOD set
    ood_idx = []
    if scenario_idx.size > 0 and int(args.ood_take_all_scenario) == 1:
        ood_idx.append(scenario_idx)

    # add remaining from candidates (excluding scenario indices)
    if cand.size > 0:
        if scenario_idx.size > 0:
            cand = cand[~np.isin(cand, scenario_idx)]
        need = max(0, n_ood_target - (scenario_idx.size if (scenario_idx.size>0 and int(args.ood_take_all_scenario)==1) else 0))
        if need > 0:
            ood_idx.append(np.sort(cand[:need]))

    if ood_idx:
        ood_idx = np.unique(np.concatenate(ood_idx, 0)).astype(np.int64)
    else:
        ood_idx = np.array([], dtype=np.int64)

    # if we are NOT forced to take all scenario cases, enforce exact target size
    if int(args.ood_take_all_scenario) == 0 and ood_idx.size > n_ood_target:
        rng.shuffle(ood_idx)
        ood_idx = np.sort(ood_idx[:n_ood_target])

    # IID pool
    mask = np.ones((N,), dtype=bool)
    mask[ood_idx] = False
    pool = np.nonzero(mask)[0].astype(np.int64)
    rng.shuffle(pool)

    # IID splits
    n_pool = int(pool.shape[0])
    if n_pool < 3:
        raise RuntimeError(f"Too few IID samples after removing OOD: n_pool={n_pool}. Reduce --ood_frac or change OOD rules.")

    n_train = int(round(float(args.train_frac) * n_pool))
    n_val = int(round(float(args.val_frac) * n_pool))
    n_test = n_pool - n_train - n_val

    # safety
    n_train = max(1, min(n_train, n_pool - 2))
    n_val = max(1, min(n_val, n_pool - n_train - 1))
    n_test = n_pool - n_train - n_val

    train_idx = np.sort(pool[:n_train])
    val_idx = np.sort(pool[n_train:n_train + n_val])
    test_idx = np.sort(pool[n_train + n_val:])

    np.savez(
        args.out_npz,
        train_global=train_idx,
        val_global=val_idx,
        test_global=test_idx,
        ood_test_global=np.sort(ood_idx),
        shard_files=np.array(shards, dtype=str),
        shard_sizes=np.array(sizes, dtype=np.int64),
        N=np.int64(N),
        meta=np.array([
            f"seed={args.seed}",
            f"ood_frac_target={args.ood_frac}",
            f"ood_scenario={args.ood_scenario}",
            f"ood_take_all_scenario={args.ood_take_all_scenario}",
            f"theta_extreme={args.theta_extreme}",
            f"ood_include_timo={args.ood_include_timo}",
            f"ood_n_supports_hi={args.ood_n_supports_hi}",
            f"ood_L_qhi={args.ood_L_qhi}",
        ], dtype=object),
    )

    print(f"Wrote {args.out_npz}")
    print(f"N={N}")
    print(f"IID pool={n_pool}  train={len(train_idx)} val={len(val_idx)} test_iid={len(test_idx)}")
    print(f"OOD test={len(ood_idx)} (scenario={len(scenario_idx)}; target={n_ood_target})")


if __name__ == "__main__":
    main()
